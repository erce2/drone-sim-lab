"""S5：把微调好的 SmolVLA 接回 Isaac Lab 做闭环评估。

这是整条路线真正的验收：模型自己看画面、自己出指令、自己飞。

数据流
------
Isaac Lab 相机 (128x128)
  → 训练时同一套 preprocessor（缩放/归一化/tokenize，统计量来自 checkpoint）
  → SmolVLA.predict_action_chunk()  →  50 步动作块
  → postprocessor 反归一化  →  4 维速度指令 [fwd, lat, up, yaw]
  → 环境内环 PID  →  推力/力矩

用法：
  :: 冒烟（1 env，跑 100 步，看形状和速度指令是否合理）
  call ... -u eval_vla_isaac.py --checkpoint <pretrained_model 目录> --envs 1 --steps 100 --smoke
  :: 正式评估
  call ... -u eval_vla_isaac.py --checkpoint <...> --envs 8 --episodes 100
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True, help="checkpoints/020000/pretrained_model")
parser.add_argument("--envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=1200, help="总控制步数上限")
parser.add_argument("--episodes", type=int, default=0, help="要评估多少回合（0=不限，跑到 steps 为止）")
parser.add_argument("--exec_steps", type=int, default=10, help="一个 chunk 用几个动作后重查")
parser.add_argument("--hold_steps", type=int, default=5, help="每个 chunk 动作保持几个环境步（数据 10Hz / 控制 50Hz -> 5）")
parser.add_argument("--latency", type=float, default=0.0, help="VLA 查询延迟（秒），评估敏感性用")
parser.add_argument("--chunk_offset", type=int, default=0, help="从 chunk 的第几拍开始执行（补偿动作-观测差一步）")
parser.add_argument("--yaw_max", type=float, default=None, help="覆盖 cfg.yaw_rate_max（0=冻结偏航，诊断用）")
parser.add_argument("--smoke", action="store_true", help="只跑少量步数打印诊断")
parser.add_argument("--out", type=str, default="C:/work/drone_lab/out")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "Isaac-DroneGateVLAVision-Direct-v0"
IMAGE_KEY = "observation.images.camera1"


def build_policy(ckpt: str, device: str):
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline

    policy = SmolVLAPolicy.from_pretrained(ckpt).to(device).eval()
    pre = PolicyProcessorPipeline.from_pretrained(
        ckpt, config_filename="policy_preprocessor.json", local_files_only=True
    )
    post = PolicyProcessorPipeline.from_pretrained(
        ckpt, config_filename="policy_postprocessor.json", local_files_only=True
    )
    print(f"[E] policy loaded: trainable-dtype={next(policy.parameters()).dtype}")
    print(f"[E] pre steps : {[type(s).__name__ for s in pre.steps]}")
    print(f"[E] post steps: {[type(s).__name__ for s in post.steps]}")
    return policy, pre, post


def main() -> None:
    os.makedirs(args_cli.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, pre, post = build_policy(args_cli.checkpoint, device)

    cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=args_cli.envs)
    cfg.seed = 7
    cfg.enable_camera = True
    cfg.enable_gate_viz = True
    cfg.cam_width = 128
    cfg.cam_height = 128
    cfg.cam_update_period = 0.0
    cfg.latency_fixed_steps = 0
    if args_cli.yaw_max is not None:
        cfg.yaw_rate_max = args_cli.yaw_max
        print(f"[E] yaw_rate_max override -> {cfg.yaw_rate_max}")

    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    print(f"[E] env: {u.num_envs} envs, action={env.action_space.shape}, obs={u.cfg.observation_space}")
    print(f"[E] chunk_offset={args_cli.chunk_offset} exec_steps={args_cli.exec_steps} hold_steps={args_cli.hold_steps}")

    obs, _ = env.reset()
    # 关键修复：reset 之后相机管线不刷新，缓冲区还停在上一个回合（实测连 3 次 reset
    # 读到的图像逐像素相同）。必须强制渲染 3 次（实测 1 次不够），否则每个回合的
    # 第一次 VLA 查询用的都是上一回合坠机前的画面，而状态是新的起始状态。
    for _ in range(3):
        u.sim.render()
    try:
        _r0 = (u._robot.data.root_pos_w[0] - u._gate_pos_w[0, u._target_idx[0]]).detach().cpu().numpy()
        _init_rel = [float(_r0[1]), float(_r0[2])]
    except Exception:  # noqa: BLE001
        _init_rel = [0.0, 0.0]
    chunk = None
    chunk_i = 0
    hold = 0
    n_done = 0
    stats = {"success": 0, "crash": 0, "miss": 0, "timeout": 0}
    ep_len: list[int] = []
    _hs: list[str] = []
    _miss_geo: list[list[float]] = []
    _epi: list[list[float]] = []          # [reason, init_y, init_z, fin_y, fin_z, target, g0y,g0z,g1y,g1z,g2y,g2z]
    _init_rel = [0.0, 0.0]
    _ep_start = 0
    step = 0
    act_min = torch.full((4,), 9.0, device=u.device)
    act_max = torch.full((4,), -9.0, device=u.device)

    while step < args_cli.steps:
        # ---- 到 chunk 边界才查询 VLA ----
        if chunk is None or chunk_i >= min(args_cli.chunk_offset + args_cli.exec_steps, chunk.shape[1]):
            rgb = u._cam.data.output["rgb"]  # (N,H,W,3) uint8
            try:
                _hs.append(hashlib.md5(rgb[0].detach().cpu().numpy().tobytes()).hexdigest()[:10])
            except Exception:  # noqa: BLE001
                pass
            st = obs["policy"] if isinstance(obs, dict) else obs  # (N,12)
            tasks = u.get_instructions()

            # 按官方 eval 的路径：先 preprocess_observation（numpy→tensor、规范 key），再走 policy preprocessor
            from lerobot.envs.utils import preprocess_observation

            # 管线对输入格式敏感，这里把几种可能的组织方式都试一遍，用第一个成功的
            st0 = st[0].detach().float().cpu()
            img0 = rgb[0].detach().cpu().float().permute(2, 0, 1) / 255.0  # (3,H,W) float[0,1]，管线要 CHW
            task0 = tasks[0] if isinstance(tasks, (list, tuple)) else tasks
            candidates = {
                "flat+task": {
                    "observation.state": st0,
                    "observation.images.camera1": img0,
                    "task": task0,
                },
                "flat+comp": {
                    "observation.state": st0,
                    "observation.images.camera1": img0,
                    "complementary_data": {"task": task0},
                },
                "nested": {
                    "observation": {"observation.state": st0, "observation.images.camera1": img0},
                    "complementary_data": {"task": task0},
                },
            }
            batch = None
            errs = {}
            for fmt, payload in candidates.items():
                try:
                    batch = pre(payload)
                    print(f"[E] preprocessor 接受的格式: {fmt}")
                    break
                except Exception as e:  # noqa: BLE001
                    errs[fmt] = f"{type(e).__name__}: {str(e)[:100]}"
            if batch is None:
                for k, v in errs.items():
                    print(f"[E]   {k}: {v}")
                raise RuntimeError("三种输入格式都被拒绝，见上")
            with torch.inference_mode():
                actions_n = policy.predict_action_chunk(batch)  # (N, chunk, 4)
            # 反归一化
            try:
                out = post({"action": actions_n})
                actions_phys = out["action"] if isinstance(out, dict) else out
            except Exception:
                actions_phys = actions_n
            chunk = actions_phys.clamp(-1.0, 1.0).to(u.device)
            chunk_i = args_cli.chunk_offset
            if args_cli.smoke and step == 0:
                print(f"[E] chunk shape={tuple(chunk.shape)}  "
                      f"mean={chunk.mean(dim=(0,1)).cpu().numpy().round(3).tolist()}  "
                      f"std={chunk.std(dim=(0,1)).cpu().numpy().round(3).tolist()}")

        act = chunk[:, chunk_i, :]
        act_min = torch.minimum(act_min, act.min(dim=0).values)
        act_max = torch.maximum(act_max, act.max(dim=0).values)
        # 关键：数据是 10Hz 采的（每 5 个控制步一帧），所以每个动作要"保持" 5 个环境步，
        # 而不是每个控制步换一个——否则等于把 5 秒的指令在 1 秒内播完，直接失控。
        hold += 1
        if hold >= args_cli.hold_steps:
            hold = 0
            chunk_i += 1

        # 记录 step 之前相对目标门的位置（done 后环境已重置，读不到穿越瞬间的位置）
        try:
            _rel_prev = (u._robot.data.root_pos_w - u._gate_pos_w[u._arange, u._target_idx]).detach().cpu().numpy()
            _gates_prev = u._gate_pos_w[0].detach().cpu().numpy()      # (3,3)
            _tgt_prev = int(u._target_idx[0])
        except Exception:  # noqa: BLE001
            _rel_prev = None
            _gates_prev = None
            _tgt_prev = -1
        obs, rew, term, trunc, extras = env.step(act)
        done = term | trunc
        step += 1
        if bool(done.any()):
            reasons = u._term_reason[done].cpu().numpy()
            n_done += int(done.sum())
            if _rel_prev is not None:
                for j, idx in enumerate(np.nonzero(done.cpu().numpy())[0]):
                    if int(reasons[j]) in (1, 2, 3):
                        _miss_geo.append([int(reasons[j]), float(_rel_prev[idx, 1]),
                                          float(_rel_prev[idx, 2]), float(_rel_prev[idx, 0])])
            ep_len.append(step - _ep_start)
            _ep_start = step
            stats["success"] += int((reasons == 3).sum())
            stats["crash"] += int((reasons == 1).sum())
            stats["miss"] += int((reasons == 2).sum())
            stats["timeout"] += int((reasons == 4).sum())
            # 有 env 重置后，它的 chunk 作废
            chunk = None
            for _ in range(3):
                u.sim.render()  # 同上：reset 后必须强制渲染，否则第一帧是陈旧画面
            if _rel_prev is not None and _gates_prev is not None and len(_rel_prev) == 1:
                _epi.append([float(reasons[0]), _init_rel[0], _init_rel[1],
                             float(_rel_prev[0, 1]), float(_rel_prev[0, 2]), float(_tgt_prev),
                             float(_gates_prev[0, 1]), float(_gates_prev[0, 2]),
                             float(_gates_prev[1, 1]), float(_gates_prev[1, 2]),
                             float(_gates_prev[2, 1]), float(_gates_prev[2, 2])])
            if args_cli.episodes and n_done >= args_cli.episodes:
                break
        if args_cli.smoke and step % 20 == 0:
            v = u._robot.data.root_lin_vel_w.mean(dim=0).cpu().numpy().round(2).tolist()
            print(f"[E] step={step} mean_v_world={v} done={n_done}")

    print("\n[E] ================= 结果 =================")
    print(f"[E] episodes finished : {n_done}")
    if ep_len:
        print(f"[E] episode length: mean={sum(ep_len)/len(ep_len):.1f} min={min(ep_len)} max={max(ep_len)}")
    if _hs:
        dup = sum(1 for i in range(1, len(_hs)) if _hs[i] == _hs[i - 1])
        print(f"[E] 查询帧哈希: n={len(_hs)} 相邻重复={dup}（>0 说明仍有陈旧帧）")
    if _miss_geo:
        M = np.array(_miss_geo)
        for code, name in [(3, "success"), (2, "miss/擦框"), (1, "crash")]:
            sel = M[M[:, 0] == code]
            if len(sel) == 0:
                continue
            ay, az = np.abs(sel[:, 1]), np.abs(sel[:, 2])
            print(f"[E] {name} n={len(sel)} 相对门中心: "
                  f"y(横向) mean={sel[:, 1].mean():+.3f} |y|={ay.mean():.3f} p95={np.percentile(ay, 95):.3f} | "
                  f"z(垂直) mean={sel[:, 2].mean():+.3f} |z|={az.mean():.3f} p95={np.percentile(az, 95):.3f} | "
                  f"x(前后) mean={sel[:, 3].mean():+.3f}")
        # 穿门得分：1 - max(|dy|/半宽, |dz|/半高)，越接近中心越接近 1
        ss = M[M[:, 0] == 3]
        if len(ss):
            gs = 1.0 - np.maximum(np.abs(ss[:, 1]) / 0.45, np.abs(ss[:, 2]) / 0.35)
            print(f"[E] 穿门得分 mean={gs.mean():.3f} p50={np.percentile(gs, 50):.3f} "
                  f"（专家基准 0.89，偏移 0.048/0.019）")
            print(f"[E] 成功回合横向偏移: <0.1m={np.mean(np.abs(ss[:, 1]) < 0.1) * 100:.0f}%  "
                  f"<0.2m={np.mean(np.abs(ss[:, 1]) < 0.2) * 100:.0f}%  "
                  f"<0.45m={np.mean(np.abs(ss[:, 1]) < 0.45) * 100:.0f}%")
    if n_done:
        for k, v in stats.items():
            print(f"[E]   {k:8s}: {v:4d}  ({v/n_done*100:5.1f}%)")
    print(f"[E] 动作范围(裁剪后): min={act_min.cpu().numpy().round(2).tolist()} "
          f"max={act_max.cpu().numpy().round(2).tolist()}")

    if _epi:
        E = np.array(_epi)
        print(f"[E] 逐回合计: n={len(E)}")
        for code, nm in [(3, "success"), (2, "miss"), (1, "crash")]:
            S = E[E[:, 0] == code]
            if len(S) == 0:
                continue
            init_err = np.hypot(S[:, 1], S[:, 2])
            fin_err = np.hypot(S[:, 3], S[:, 4])
            print(f"[E]   {nm:7s} n={len(S):3d}  起点|偏移|={init_err.mean():.2f}m -> 终点|偏移|={fin_err.mean():.2f}m  "
                  f"({'收敛' if fin_err.mean() < init_err.mean() else '发散'})")
        # 落点归属：离目标门 vs 离其它门
        wrong, right = 0, 0
        for row in E:
            if row[0] != 2:
                continue
            fy, fz = row[3], row[4]
            ty, tz = row[5], row[6]
            d = []
            for gi in range(3):
                gy, gz = row[6 + 2 * gi], row[7 + 2 * gi]
                d.append(float(np.hypot(fy - (gy - ty), fz - (gz - tz))))
            if int(np.argmin(d)) == int(row[5]):
                right += 1
            else:
                wrong += 1
        print(f"[E] 擦框落点归属: 最近的是目标门 {right} 次, 是其它门 {wrong} 次 "
              f"({100*wrong/max(right+wrong,1):.0f}% 疑似飞错门)")
        np.save(os.path.join(args_cli.out, "epi_log.npy"), E)

    with open(os.path.join(args_cli.out, "eval_vla.json"), "w", encoding="utf-8") as f:
        json.dump({"episodes": n_done, **stats, "latency": args_cli.latency}, f, indent=2)

    env.close()
    print("[E] DONE")


if __name__ == "__main__":
    main()
    simulation_app.close()