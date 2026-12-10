"""S3 第一步：用训练好的专家采"语言条件"演示数据。

关键设计（决定了数据能不能用）
------------------------------
专家是在 **15 维观测**（含目标门坐标）下训练的，但 VLA 只能拿到 **12 维**
（去掉目标门坐标）—— 否则语言指令就变成装饰品了。

所以采集时：
  * 环境用专家模式（15 维）+ 开相机
  * 存下来的 state 只取 [0:9]（速度/角速度/重力）+ [12:15]（目标颜色 one-hot）
  * 目标门坐标（index 9:12）**故意丢弃**
  * 图像从相机直接读（cfg.return_image_in_obs=False，不污染 obs 结构）

同时做两件事保证数据可追溯：
  * 每条 episode 记录：任务指令、目标颜色、回合长度、回报、是否成功
  * 只保存**成功**回合（失败回合单独计数，默认丢弃）

存储格式
--------
每条 episode 一个 `.npz`（压缩）：images (T,H,W,3) uint8 / states (T,12) f32 / actions (T,4) f32
外加一个 `manifest.jsonl`，每行一条 episode 的元信息。
按 10 Hz 抽帧（每 5 个控制步存 1 帧），一集 8 秒约 80 帧，128px 下每集约 0.5~1 MB。

用法（在 C:\\work\\drone_lab 下）：
  :: 小样验证（先跑这个）
  call C:\\IsaacLab\\_isaac_sim\\python.bat -u collect_demos.py --checkpoint <ckpt> --num_envs 16 --target_episodes 20 --out out/demos_pilot

  :: 正式采集
  call C:\\IsaacLab\\_isaac_sim\\python.bat -u collect_demos.py --checkpoint <ckpt> --num_envs 32 --target_episodes 3000 --out out/demos_v1
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--target_episodes", type=int, default=20, help="收集多少个成功回合后停止")
parser.add_argument("--out", type=str, default="C:/work/drone_lab/out/demos_pilot")
parser.add_argument("--res", type=int, default=128)
parser.add_argument("--frame_stride", type=int, default=5, help="每 N 个控制步存 1 帧（5 -> 10Hz）")
parser.add_argument("--max_steps", type=int, default=200000, help="安全上限，防止无限跑")
parser.add_argument("--keep_failures", action="store_true", help="失败回合也保存")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402  -- 自动注册我们的任务
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

TASK = "Isaac-DroneGateVLA-Direct-v0"

# 12 维 VLA state 的切片：0:9 是速度/角速度/重力，12:15 是颜色 one-hot，9:12 是目标门坐标（丢弃）
STATE_IDX = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 13, 14])


def unpack_step(out):
    if len(out) == 5:
        obs, rew, terminated, truncated, extras = out
        return obs, rew, terminated | truncated, extras
    obs, rew, dones, extras = out
    return obs, rew, dones, extras


def main() -> None:
    os.makedirs(args_cli.out, exist_ok=True)
    ep_dir = os.path.join(args_cli.out, "episodes")
    os.makedirs(ep_dir, exist_ok=True)
    man_path = os.path.join(args_cli.out, "manifest.jsonl")
    # 断点续采：manifest 保留，已有条数即已采回合数（ep_XXXXXX.npz 编号连续）
    n_resume = 0
    if os.path.exists(man_path):
        with open(man_path, "r", encoding="utf-8") as fh:
            n_resume = sum(1 for line in fh if line.strip())
        if n_resume:
            print(f"[COLLECT] 断点续采：已有 {n_resume} 条，从 ep_{n_resume:06d} 继续")

    # ---------- 环境：专家模式 + 相机 ----------
    env_cfg = parse_env_cfg(TASK, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.seed = 2027
    env_cfg.enable_camera = True
    env_cfg.enable_gate_viz = True
    env_cfg.cam_width = args_cli.res
    env_cfg.cam_height = args_cli.res
    env_cfg.cam_update_period = 0.0
    env_cfg.return_image_in_obs = False
    env_cfg.latency_fixed_steps = 0  # 采数据时不要延迟，专家动作最干净

    raw_env = gym.make(TASK, cfg=env_cfg)
    u = raw_env.unwrapped
    env = RslRlVecEnvWrapper(raw_env)
    n_env = u.num_envs

    # ---------- 策略 ----------
    from rsl_rl.runners import OnPolicyRunner

    agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args_cli.device
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=agent_cfg.device)

    obs, _ = env.reset()
    print(f"[COLLECT] num_envs={n_env} res={args_cli.res} stride={args_cli.frame_stride} "
          f"target_episodes={args_cli.target_episodes}")

    # ---------- 每 env 的缓冲区 ----------
    buf_img = [[] for _ in range(n_env)]
    buf_st = [[] for _ in range(n_env)]
    buf_ac = [[] for _ in range(n_env)]
    ret = np.zeros(n_env, dtype=np.float64)
    ep_id = np.zeros(n_env, dtype=np.int64)

    n_saved = 0
    n_fail = 0
    step = 0
    t0 = time.time()
    f_man = open(man_path, "a", encoding="utf-8")

    while step < args_cli.max_steps and n_saved < args_cli.target_episodes:
        with torch.inference_mode():
            actions = policy(obs)
        # 必须在本步之前读指令：env.step() 在回合结束时会自动重置，之后
        # u.get_instructions() 返回的已经是"下一回合"的指令。
        # 2026-12-10 的 bug：在 done 分支里才读 → 65.7% 的样本指令与 one-hot 矛盾。
        cur_instr = u.get_instructions()
        out = env.step(actions)
        obs, rew, done, extras = unpack_step(out)
        step += 1
        ret += rew.detach().cpu().numpy()

        # ---- 抽帧存缓冲（每 stride 步一帧）----
        if step % args_cli.frame_stride == 0:
            rgb = u._cam.data.output.get("rgb")
            imgs = rgb.cpu().numpy() if rgb is not None else None
            # obs 可能是 dict / TensorDict / 裸张量，统一取出 "policy" 那一支
            try:
                st = obs["policy"]
            except (KeyError, TypeError, IndexError):
                st = obs
            states = st[:, STATE_IDX].detach().cpu().numpy()
            # 动作标签 = 环境的"语义动作"（裁剪到 [-1,1] 的策略输出）。
            #  * velocity 模式：这就是 4 维速度指令 [fwd, lat, up, yaw]（物理量程在 cfg.v_max_*）
            #  * thrust  模式：等于环境内部 clamp 后的推力/力矩
            # 不要用 u._actions：速度模式下它是内环算出来的推力/力矩，不是 VLA 该学的东西。
            acts = actions.clamp(-1.0, 1.0).detach().cpu().numpy()
            # 偏航锁死时第 4 维是无效通道：把标签置 0，免得 VLA 去学一个没用的恒定指令
            # （注意：真正的"动作-观测差一步"修正在 npz2lerobot.py 里做，见那里的 shift 说明）
            if float(getattr(u.cfg, "yaw_rate_max", 1.0)) == 0.0:
                acts = acts.copy()
                acts[:, 3] = 0.0
            for i in range(n_env):
                if not bool(done[i]):
                    buf_img[i].append(imgs[i].astype(np.uint8) if imgs is not None else None)
                    buf_st[i].append(states[i].astype(np.float32))
                    buf_ac[i].append(acts[i].astype(np.float32))

        # ---- 回合结束：按成功/失败处理 ----
        if bool(done.any()):
            reasons = u._term_reason.clone().cpu().numpy()
            instrs = cur_instr
            colors = [u.cfg.color_names[int(np.argmax(b[-1][9:12]))] if b else "?"
                      for b in buf_st]
            for i in np.nonzero(done.cpu().numpy())[0]:
                success = int(reasons[i]) == 3
                keep = success or args_cli.keep_failures
                if keep and len(buf_st[i]) >= 2:
                    idx = int(ep_id[i])
                    ep_id[i] += 1
                    path = os.path.join(ep_dir, f"ep_{n_saved:06d}.npz")
                    np.savez_compressed(
                        path,
                        images=np.stack(buf_img[i]),
                        states=np.stack(buf_st[i]),
                        actions=np.stack(buf_ac[i]),
                    )
                    meta = {
                        "file": os.path.basename(path),
                        "episode": n_saved,
                        "instruction": instrs[i],
                        "target_color": colors[i],
                        "success": bool(success),
                        "frames": int(len(buf_st[i])),
                        "return": round(float(ret[i]), 3),
                        "env_index": int(i),
                    }
                    f_man.write(json.dumps(meta, ensure_ascii=False) + "\n")
                    f_man.flush()
                    n_saved += 1
                elif not success:
                    n_fail += 1
                buf_img[i].clear()
                buf_st[i].clear()
                buf_ac[i].clear()
                ret[i] = 0.0

        if step % 200 == 0:
            el = time.time() - t0
            print(f"[COLLECT] step={step} saved={n_saved} failed={n_fail} "
                  f"elapsed={el/60:.1f}min rate={n_saved/max(el,1e-9)*60:.1f} ep/min", flush=True)

    f_man.close()
    el = time.time() - t0

    # ---------- 汇总 ----------
    files = [f for f in os.listdir(ep_dir) if f.endswith(".npz")]
    total_mb = sum(os.path.getsize(os.path.join(ep_dir, f)) for f in files) / 1024**2
    print("\n[COLLECT] ================= 汇总 =================")
    print(f"[COLLECT] 成功保存 : {n_saved} episodes")
    print(f"[COLLECT] 丢弃失败 : {n_fail} episodes")
    print(f"[COLLECT] 墙钟      : {el/60:.1f} min  ({n_saved/max(el,1e-9)*60:.1f} ep/min)")
    print(f"[COLLECT] 磁盘占用  : {total_mb:.1f} MB  （{total_mb/max(n_saved,1):.2f} MB/episode）")
    print(f"[COLLECT] 输出目录  : {args_cli.out}")
    print(f"[COLLECT] manifest  : {man_path}")

    # 抽一条自检
    if files:
        z = np.load(os.path.join(ep_dir, files[0]))
        print("\n[COLLECT] 首条数据自检:")
        print(f"  images  {z['images'].shape} {z['images'].dtype}  min={z['images'].min()} max={z['images'].max()}")
        print(f"  states  {z['states'].shape} {z['states'].dtype}")
        print(f"  actions {z['actions'].shape} {z['actions'].dtype}  "
              f"range=[{z['actions'].min():.2f}, {z['actions'].max():.2f}]")
        print(f"  T 一致性: images={z['images'].shape[0]} states={z['states'].shape[0]} "
              f"actions={z['actions'].shape[0]} -> "
              f"{'OK' if z['images'].shape[0] == z['states'].shape[0] == z['actions'].shape[0] else 'FAIL'}")
        with open(man_path, "r", encoding="utf-8") as fh:
            print("  首条 meta:", fh.readline().strip())

    # 不要调 simulation_app.close()：在 Windows + 相机渲染下它会卡在渲染器关闭
    # （日志被 "advanceCurrentFrame: backbuffers are not initialized" 刷屏）。
    # 数据已全部落盘，这里直接硬退出。
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()