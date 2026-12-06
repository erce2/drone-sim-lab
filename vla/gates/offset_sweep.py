"""能力量程扫描：强制设定初始横向偏移 dy，测成功率随 dy 的变化。

做法：每回合 reset 后，把无人机挪到 gate_y + dy（只改 y，不改 x，避免干扰过门判定）。
判据：若成功率在 dy≈0.5 处骤降，说明"能力量程"是剩余瓶颈；
      若各 dy 都差不多，说明是别的问题（随机性/个别回合）。
"""
from __future__ import annotations

import argparse

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--episodes", type=int, default=8, help="每个偏移跑几个回合")
parser.add_argument("--out", type=str, default="C:/work/drone_lab/out")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "Isaac-DroneGateVLAVision-Direct-v0"
OFFSETS = [0.0, 0.3, 0.6, 0.9, 1.2, 1.5]
REASON = {1: "crash", 2: "miss", 3: "success", 4: "timeout"}


def main():
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline

    pol = SmolVLAPolicy.from_pretrained(args_cli.ckpt).to("cuda").eval()
    pre = PolicyProcessorPipeline.from_pretrained(args_cli.ckpt, config_filename="policy_preprocessor.json", local_files_only=True)
    post = PolicyProcessorPipeline.from_pretrained(args_cli.ckpt, config_filename="policy_postprocessor.json", local_files_only=True)

    cfg = parse_env_cfg(TASK, device="cuda", num_envs=1)
    cfg.seed = 33
    cfg.enable_camera = True
    cfg.enable_gate_viz = True
    cfg.cam_width = 128
    cfg.cam_height = 128
    cfg.cam_update_period = 0.0
    cfg.latency_fixed_steps = 0
    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped

    rows = []
    for dy in OFFSETS:
        res = {1: 0, 2: 0, 3: 0, 4: 0}
        devs = []
        for ep in range(args_cli.episodes):
            obs, _ = env.reset()
            # 强制设定初始横向偏移
            try:
                st = u._robot.data.root_state_w.clone()
                gate_y = float(u._gate_pos_w[0, u._target_idx[0], 1].item())
                st[0, 1] = gate_y + dy
                u._robot.write_root_pose_to_sim(st[:, :7])
                u._robot.write_root_velocity_to_sim(st[:, 7:])
                u.sim.render()
                u.sim.render()
                u.sim.render()
                devs.append(float((u._robot.data.root_pos_w[0, 1] - u._gate_pos_w[0, u._target_idx[0], 1]).item()))
            except Exception as e:  # noqa: BLE001
                print(f"[O] 设定偏移失败: {type(e).__name__}: {str(e)[:80]}")

            chunk, ci, step, reason = None, 0, 0, 4
            while step < 60:
                if chunk is None or ci >= 5:
                    rgb = u._cam.data.output["rgb"]
                    stt = obs["policy"][0].detach().float().cpu()
                    img0 = rgb[0].detach().cpu().float().permute(2, 0, 1) / 255.0
                    b = pre({"observation.state": stt, "observation.images.camera1": img0,
                             "task": u.get_instructions()[0]})
                    with torch.inference_mode():
                        c = pol.predict_action_chunk(b)
                    chunk = post({"action": c})["action"].clamp(-1.0, 1.0).to(u.device)
                    ci = 0
                act = chunk[:, ci, :]
                ci += 1
                obs, rew, term, trunc, extras = env.step(act)
                step += 1
                if bool((term | trunc)[0]):
                    reason = int(u._term_reason[0])
                    break
            res[reason] = res.get(reason, 0) + 1
        n = sum(res.values())
        rows.append((dy, res.get(3, 0), n, res))
        print(f"[O] 初始 dy={dy:+.1f} m -> 成功 {res.get(3,0)}/{n}  "
              f"(crash {res.get(1,0)}, miss {res.get(2,0)}, timeout {res.get(4,0)})  "
              f"实测偏移均值={np.mean(devs) if devs else float('nan'):+.2f}")

    print("\n[O] ===== 汇总：成功率 vs 初始横向偏移 =====")
    for dy, ok, n, res in rows:
        bar = "#" * int(40 * ok / max(n, 1))
        print(f"[O] dy={dy:+.1f}  {ok}/{n} = {100*ok/max(n,1):5.0f}%  {bar}")
    print("[O] DONE")


if __name__ == "__main__":
    main()
    simulation_app.close()