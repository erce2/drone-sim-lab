"""符号一致性检查：给已知力矩，比较「真实姿态」和「控制器反解的姿态」。

若 roll_cur 与 roll_true 反号 -> 滚转环是正反馈（这就是 bug）。
同时检查 pitch，作为对照。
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


def true_rp(q):
    w, x, y, z = [float(v) for v in q]
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return math.degrees(roll), math.degrees(pitch)


def ctrl_rp(pg):
    pitch_cur = -math.asin(max(-1.0, min(1.0, float(pg[0]))))
    roll_cur = math.asin(max(-1.0, min(1.0, float(pg[1]) / max(0.5, math.cos(pitch_cur)))))
    return math.degrees(roll_cur), math.degrees(pitch_cur)


def run(axis, moment, steps=6):
    cfg = parse_env_cfg(TASK, device="cuda", num_envs=1)
    cfg.seed = 7
    cfg.enable_camera = False
    cfg.enable_gate_viz = True
    cfg.latency_fixed_steps = 0
    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    weight = float(u._robot_weight)
    orig = u._velocity_to_thrust_moment

    def inject(a):
        u._thrust[:, 0, 2] = weight
        u._thrust[:, 0, 0] = 0.0
        u._thrust[:, 0, 1] = 0.0
        u._moment[:, 0, :] = 0.0
        u._moment[:, 0, axis] = moment

    u._velocity_to_thrust_moment = inject
    obs, _ = env.reset()
    print(f"[K] 注入 m_{'xyz'[axis]} = {moment:+.4f} N.m   正号应产生正的对应角速度")
    print("[K] step | w_xyz (rad/s)              | 真实 rp (deg)     | 控制器反解 rp (deg)")
    for s in range(steps):
        env.step(torch.zeros((1, 4), device=u.device))
        wb = u._robot.data.root_ang_vel_b[0].cpu().numpy()
        tr, tp = true_rp(u._robot.data.root_quat_w[0].cpu().numpy())
        cr, cp = ctrl_rp(u._robot.data.projected_gravity_b[0].cpu().numpy())
        print(f"[K] {s:4d} | [{wb[0]:+.2f},{wb[1]:+.2f},{wb[2]:+.2f}] | "
              f"true=({tr:+7.2f},{tp:+7.2f}) | ctrl=({cr:+7.2f},{cp:+7.2f})")
    u._velocity_to_thrust_moment = orig
    env.close()


def main():
    run(0, +3e-3, steps=5)   # roll
    print()
    run(1, +3e-3, steps=5)   # pitch
    print("[K] DONE")


if __name__ == "__main__":
    main()
    simulation_app.close()