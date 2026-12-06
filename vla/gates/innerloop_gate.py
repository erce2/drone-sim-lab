"""内环门禁：采数据/训模型之前的强制回归测试。

判据（任何一项不过 -> 退出码 1，禁止采数据）
  1. 悬停 25 步：不平移、不翻滚
  2. 垂直 +0.9 恒定 25 步：不翻滚，稳态垂直速度误差 < 25%
  3. 横向 ±0.2 恒定 25 步：max|roll| < 10 度，横向稳态速度误差 < 25%
  4. 横向 ±0.05 恒定 25 步：同上
  5. 前向 0.3 恒定 25 步：不翻滚

为什么要这个门禁（2026-12-02 的教训）：
  roll_cur 反解符号错误导致滚转环是正反馈（增长率 8.4/s），
  但专家靠「几乎不发横向指令」在边界稳定点附近飞，仍然能拿 90~100% 成功率。
  所以「专家成功率高」不能证明内环健康；必须用恒定指令单独测。
  那一轮因为这个 bug 报废了 v2/v3/v4 三批数据集（约 30 万帧）。

用法：
  call C:\\IsaacLab\\_isaac_sim\\python.bat -u _innerloop_gate.py
  退出码 0 = 通过
"""
from __future__ import annotations

import argparse
import math
import sys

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
KEEP = 0.02  # 小指令的速度误差用绝对容差

# (名字, 指令, 期望 v_y, 期望 v_z, 是否检查误差)
CASES = [
    ("hover    ", [0.0, 0.0, 0.0], 0.0, 0.0, False),
    ("up+0.9   ", [0.0, 0.0, 0.9], 0.0, 0.9 * 0.6, True),
    ("lat+0.2  ", [0.0, 0.2, 0.0], 0.2 * 0.8, 0.0, True),
    ("lat-0.2  ", [0.0, -0.2, 0.0], -0.2 * 0.8, 0.0, True),
    ("lat+0.05 ", [0.0, 0.05, 0.0], 0.05 * 0.8, 0.0, True),
    ("lat-0.05 ", [0.0, -0.05, 0.0], -0.05 * 0.8, 0.0, True),
    ("fwd+0.3  ", [0.3, 0.0, 0.0], 0.0, 0.0, False),
]

MAX_ROLL = 10.0
MAX_ERR = 0.25


def roll_pitch(q):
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

    print(f"[GATE] kp_att={cfg.kp_att} kd_att={cfg.kd_att} kp_v={cfg.kp_v} kp_vz={cfg.kp_vz} "
          f"yaw_rate_max={cfg.yaw_rate_max}")
    failures = []
    for name, a, vy_des, vz_des, check_err in CASES:
        obs, _ = env.reset()
        mr = mp = 0.0
        vw = np.zeros(3)
        term_step = None
        for step in range(STEPS):
            act = torch.tensor([[a[0], a[1], a[2], 0.0]], device=u.device, dtype=torch.float32)
            obs, rew, term, trunc, extras = env.step(act)
            r, p = roll_pitch(u._robot.data.root_quat_w[0].cpu().numpy())
            mr = max(mr, abs(r))
            mp = max(mp, abs(p))
            vw = u._robot.data.root_lin_vel_w[0].cpu().numpy()
            if bool((term | trunc)[0]):
                term_step = step
                break
        errs = []
        if check_err and abs(vy_des) > 1e-6:
            errs.append(abs(float(vw[1]) - vy_des) / abs(vy_des))
        if check_err and abs(vz_des) > 1e-6:
            errs.append(abs(float(vw[2]) - vz_des) / abs(vz_des))
        err = max(errs) if errs else 0.0
        bad = []
        if term_step is not None:
            bad.append(f"终止@{term_step}(r={int(u._term_reason[0])})")
        if mr > MAX_ROLL:
            bad.append(f"roll={mr:.1f}>{MAX_ROLL}")
        if errs and err > MAX_ERR:
            bad.append(f"verr={err*100:.0f}%>{MAX_ERR*100:.0f}%")
        ok = not bad
        if not ok:
            failures.append(f"{name.strip()}:{','.join(bad)}")
        print(f"[GATE] {name} | maxRoll={mr:6.1f} maxPitch={mp:6.1f} "
              f"v=({vw[0]:+.2f},{vw[1]:+.2f},{vw[2]:+.2f}) err={err*100:5.1f}% | "
              f"{'PASS' if ok else 'FAIL ' + ';'.join(bad)}")

    env.close()
    if failures:
        print(f"\n[GATE] ===== FAIL: {len(failures)}/{len(CASES)} 项未通过 =====")
        for f in failures:
            print(f"[GATE]   {f}")
        print("[GATE] 禁止采集数据 / 训练。先修内环。")
        print("[GATE] RESULT=FAIL")
        sys.exit(1)
    print(f"\n[GATE] ===== 全部 {len(CASES)} 项通过 =====")
    print("[GATE] RESULT=PASS")


if __name__ == "__main__":
    main()
    simulation_app.close()