"""内环设计：先测转动惯量，再按阻尼比算增益，最后用恒定指令矩阵验收。

原理
----
滚转环：m_x = kp_att * e_roll - kd_att * w_x，作用在惯量 I_xx 上 -> 二阶系统
    omega_n = sqrt(kp_att / I_xx)
    zeta    = kd_att / (2 * sqrt(kp_att * I_xx))
所以只要测得 I_xx，就能按想要的 (omega_n, zeta) 直接算出 (kp_att, kd_att)，
不用盲扫。

I_xx 的测法：临时接管内环，给恒定力矩 m（推力=重力保持悬停），
测角加速度 alpha，则 I_xx = m / alpha。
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
DT_STEP = 0.1  # 10Hz 控制步

PATTERNS = [
    ("fwd      ", [1.0, 0.0, 0.36], None),
    ("lat+0.2  ", [1.0, 0.2, 0.36], 0.2 * 0.8),
    ("lat-0.2  ", [1.0, -0.2, 0.36], -0.2 * 0.8),
    ("lat+0.05 ", [1.0, 0.05, 0.36], 0.05 * 0.8),
    ("up0.9    ", [1.0, 0.0, 0.9], None),
    ("hover    ", [0.0, 0.0, 0.0], None),
]


def roll_pitch(q):
    w, x, y, z = [float(v) for v in q]
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return math.degrees(roll), math.degrees(pitch)


def measure_inertia(u, env, moments=(1e-3, 2e-3, 5e-3)):
    """固定力矩 -> 角加速度 -> 惯量。"""
    orig = u._velocity_to_thrust_moment
    weight = float(u._robot_weight)
    out = []
    for m in moments:
        def inject(a, _m=m, _w=weight):
            u._thrust[:, 0, 2] = _w
            u._thrust[:, 0, 0] = 0.0
            u._thrust[:, 0, 1] = 0.0
            u._moment[:, 0, 0] = _m
            u._moment[:, 0, 1] = 0.0
            u._moment[:, 0, 2] = 0.0
        u._velocity_to_thrust_moment = inject
        obs, _ = env.reset()
        w0 = float(u._robot.data.root_ang_vel_b[0, 0].item())
        env.step(torch.zeros((1, 4), device=u.device))
        w1 = float(u._robot.data.root_ang_vel_b[0, 0].item())
        alpha = (w1 - w0) / DT_STEP
        I = m / alpha if abs(alpha) > 1e-6 else float("nan")
        out.append((m, alpha, I))
        print(f"[I] m={m:.4f} N.m  alpha_x={alpha:+.2f} rad/s^2  -> I_xx={I:.6f} kg.m^2")
    u._velocity_to_thrust_moment = orig
    Ivals = [x[2] for x in out if np.isfinite(x[2]) and x[2] > 0]
    return float(np.median(Ivals)) if Ivals else float("nan")


def validate(u, env, kp, kd, verbose=False):
    """跑恒定指令矩阵，返回 (是否全过, 诊断串)。"""
    u.cfg.kp_att = kp
    u.cfg.kd_att = kd
    ok = True
    worst_roll = 0.0
    notes = []
    for name, a, vy_des in PATTERNS:
        obs, _ = env.reset()
        mr = 0.0
        res = "ok"
        vy_end = None
        for step in range(STEPS):
            act = torch.tensor([[a[0], a[1], a[2], 0.0]], device=u.device, dtype=torch.float32)
            obs, rew, term, trunc, extras = env.step(act)
            r, p = roll_pitch(u._robot.data.root_quat_w[0].cpu().numpy())
            mr = max(mr, abs(r))
            vy_end = float(u._robot.data.root_lin_vel_w[0, 1].cpu())
            if bool((term | trunc)[0]):
                res = f"终止@{step}"
                break
        worst_roll = max(worst_roll, mr)
        bad = res != "ok" or mr > 10.0
        if vy_des is not None and vy_end is not None:
            e = abs(vy_end - vy_des) / max(abs(vy_des), 0.05)
            if e > 0.2:
                bad = True
            notes.append(f"{name}:roll={mr:.1f},err={e*100:.0f}%")
        else:
            notes.append(f"{name}:roll={mr:.1f},{res}")
        if bad:
            ok = False
    return ok, worst_roll, "; ".join(notes)


def main():
    cfg = parse_env_cfg(TASK, device="cuda", num_envs=1)
    cfg.seed = 7
    cfg.enable_camera = False
    cfg.enable_gate_viz = True
    cfg.latency_fixed_steps = 0
    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped

    print(f"[I] mass={float(u._robot_mass):.4f} kg  weight={float(u._robot_weight):.2f} N")
    print(f"[I] 当前: kp_att={cfg.kp_att} kd_att={cfg.kd_att}  (zeta 取决于 I_xx)")
    I = measure_inertia(u, env)
    print(f"[I] 测得 I_xx ≈ {I:.6f} kg.m^2")

    kp0, kd0 = 0.004, 0.0003
    if np.isfinite(I) and I > 0:
        wn0 = math.sqrt(kp0 / I)
        zeta0 = kd0 / (2 * math.sqrt(kp0 * I))
        print(f"[I] 现状对应: omega_n={wn0:.2f} rad/s (周期 {2*math.pi/wn0:.1f} s)  zeta={zeta0:.3f}")

    print("\n[S] ===== 按 (omega_n, zeta) 目标算出的候选 =====")
    cands = []
    for wn in (3.0, 5.0, 8.0):
        for zeta in (0.7, 1.0):
            if np.isfinite(I) and I > 0:
                kp = I * wn * wn
                kd = 2 * zeta * math.sqrt(kp * I)
                cands.append((round(kp, 6), round(kd, 6), f"wn={wn},zeta={zeta}"))
    cands.append((0.004, 0.0003, "现状"))
    for kp, kd, tag in cands:
        print(f"[S]   {tag:16s} kp={kp:.6f} kd={kd:.6f}")

    print("\n[S] ===== 恒定指令矩阵验收 =====")
    best = None
    for kp, kd, tag in cands:
        ok, worst, notes = validate(u, env, kp, kd)
        print(f"[S] {tag:16s} kp={kp:.6f} kd={kd:.6f} | worse_roll={worst:6.1f} | "
              f"{'PASS' if ok else 'FAIL'}")
        print(f"[S]     {notes}")
        if ok and best is None:
            best = (kp, kd, tag)
    print(f"\n[S] 第一个通过的配置: {best}")
    env.close()
    print("[S] DONE")


if __name__ == "__main__":
    main()
    simulation_app.close()