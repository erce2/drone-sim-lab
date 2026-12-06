"""内环横向/滚转通道稳定性矩阵。

对每种指令模式：
  - hover 是否稳
  - 纯前飞是否稳
  - 横向 +0.05 / -0.05 / +0.2 / -0.2 是否发散
  - 垂直拉满是否稳
"""
from __future__ import annotations

import argparse
import math

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "Isaac-DroneGateVLAVision-Direct-v0"
STEPS = 25

PATTERNS = [
    ("hover  [0,0,0]", [0.0, 0.0, 0.0]),
    ("+up    [0,0,0.36]", [0.0, 0.0, 0.36]),
    ("fwd    [1,0,0.36]", [1.0, 0.0, 0.36]),
    ("fwd+lat+0.05", [1.0, 0.05, 0.36]),
    ("fwd+lat-0.05", [1.0, -0.05, 0.36]),
    ("fwd+lat+0.20", [1.0, 0.20, 0.36]),
    ("fwd+lat-0.20", [1.0, -0.20, 0.36]),
    ("fwd+up0.9", [1.0, 0.0, 0.9]),
    ("fwd+lat+.05+up.9", [1.0, 0.05, 0.9]),
]


def rpy(q):
    w, x, y, z = [float(v) for v in q]
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return math.degrees(roll), math.degrees(pitch)


def main():
    cfg = parse_env_cfg(TASK, device="cuda", num_envs=1)
    cfg.seed = 7
    cfg.enable_camera = False
    cfg.enable_gate_viz = True
    cfg.latency_fixed_steps = 0
    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped

    print(f"[X] yaw_rate_max={u.cfg.yaw_rate_max}")
    print("[X] pattern                | maxRoll | endRoll | maxPitch | max|vy| | end pos            | 结果")
    for name, a in PATTERNS:
        obs, _ = env.reset()
        mr = 0.0
        mp = 0.0
        mvy = 0.0
        er = 0.0
        res = "ok"
        pos = None
        for step in range(STEPS):
            act = torch.tensor([[a[0], a[1], a[2], 0.0]], device=u.device, dtype=torch.float32)
            obs, rew, term, trunc, extras = env.step(act)
            q = u._robot.data.root_quat_w[0].cpu().numpy()
            r, p = rpy(q)
            vy = float(u._robot.data.root_lin_vel_w[0, 1].cpu())
            mr = max(mr, abs(r))
            mp = max(mp, abs(p))
            mvy = max(mvy, abs(vy))
            er = r
            pos = u._robot.data.root_pos_w[0].cpu().numpy()
            if bool((term | trunc)[0]):
                res = f"终止@{step} r={int(u._term_reason[0])}"
                break
        print(f"[X] {name:22s} | {mr:7.1f} | {er:7.1f} | {mp:8.1f} | {mvy:6.2f} | "
              f"{np.round(pos, 2).tolist()} | {res}")

    env.close()
    print("[X] DONE")


if __name__ == "__main__":
    main()
    simulation_app.close()