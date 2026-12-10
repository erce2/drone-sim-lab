"""ClassServo upper bound: colour cue + proportional controller, NO learned policy.

The cue audit just showed the detector is good for ALL three colours in the
cue2 model's own closed loop (median 3.9 / 4.5 / 8.1 px, validity ~85%), yet the
model only benefits on red.  So the detector is not the bottleneck -- the
model's USE of it is.

That raises the obvious question: how far could the cue path get on its own?
This flies with nothing but the cue and a P law:

    bearing = atan((64 - u)/f)      elev = atan((64 - v)/f)
    a_lat   = clip(k * bearing)     a_up = clip(k * elev)     a_fwd = 1

No VLA, no training, no privileged state.  If this reaches 70-90% the cue path is
viable and the whole gap is the learned model; if it also stalls near 45% then
the cue itself is insufficient and only re-collection / better sensing helps.

ASCII only.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--gains_deg", type=str, default="40,20",
                    help="comma list of 'pixel error that saturates the command' in degrees")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--seed0", type=int, default=7000)
parser.add_argument("--out", type=str, default="C:/work/drone_lab/out/servo")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "Isaac-DroneGateVLAVision-Direct-v0"
REFS = np.array([[0.395, 0.303, 0.302], [0.293, 0.414, 0.293], [0.317, 0.333, 0.351]],
                dtype=np.float32)
F_PX = 73.4
GAINS = [float(g) for g in args_cli.gains_deg.split(",")]


def cue(img, colour):
    x = img.astype(np.float32) + 1e-3
    s = x.sum(2)
    r, g, b = x[:, :, 0], x[:, :, 1], x[:, :, 2]
    if colour == 0:
        m = (r > 1.35 * g) & (r > 1.35 * b) & (s > 90.0)
    elif colour == 1:
        m = (g > 1.35 * r) & (g > 1.35 * b) & (s > 90.0)
    else:
        ch = x / s[..., None]
        d = np.linalg.norm(ch - REFS[colour][None, None, :], axis=2)
        m = (d < 0.006) & (s > 40.0)
    if int(m.sum()) < 6:
        return None
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean()), float(m.sum())


def cross_off(T, g):
    x = T[:, 0] - g[0]
    for i in range(1, len(x)):
        if x[i - 1] < 0.0 <= x[i]:
            t = -x[i - 1] / max(x[i] - x[i - 1], 1e-12)
            y = T[i - 1, 1] + t * (T[i, 1] - T[i - 1, 1]) - g[1]
            z = T[i - 1, 2] + t * (T[i, 2] - T[i - 1, 2]) - g[2]
            return float(np.hypot(y, z))
    return None


def main() -> None:
    cfg = parse_env_cfg(TASK, device="cuda", num_envs=1)
    cfg.seed = 7
    cfg.enable_camera = True
    cfg.enable_gate_viz = True
    cfg.cam_width = 128
    cfg.cam_height = 128
    cfg.cam_update_period = 0.0
    cfg.latency_fixed_steps = 0
    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    max_steps = int(getattr(u, "max_episode_length", 0) or 80) + 2
    os.makedirs(args_cli.out, exist_ok=True)
    print(f"[S] ClassServo  gains(deg)={GAINS}  episodes={args_cli.episodes}", flush=True)

    rows = []
    for kdeg in GAINS:
        k = np.radians(kdeg)          # per-pixel-free: command = angle / kdeg
        ok = 0
        for ep in range(args_cli.episodes):
            torch.manual_seed(args_cli.seed0 + ep)
            obs, _ = env.reset()
            for _ in range(3):
                u.sim.render()
            gates = u._gate_pos_w[0].detach().cpu().numpy().copy()
            env_tgt = int(u._target_idx[0])
            step, reason = 0, 4
            traj = []
            while step < max_steps:
                rgb = u._cam.data.output["rgb"]
                img = rgb[0].detach().cpu().numpy()
                if img.ndim != 3:
                    if step == 0 and ep == 0:
                        print(f"[S] WARN rgb shape={tuple(rgb.shape)} img shape={img.shape}", flush=True)
                    img = np.zeros((128, 128, 3), dtype=np.uint8)
                c = cue(img, env_tgt)
                if c is None:
                    a_lat = a_up = 0.0
                else:
                    bearing = np.arctan((64.0 - c[0]) / F_PX)
                    elev = np.arctan((64.0 - c[1]) / F_PX)
                    a_lat = float(np.clip(bearing / k, -1.0, 1.0))
                    a_up = float(np.clip(elev / k, -1.0, 1.0))
                act = torch.tensor([[1.0, a_lat, a_up, 0.0]], dtype=torch.float32, device=u.device)
                traj.append(u._robot.data.root_pos_w[0].detach().cpu().numpy().copy())
                obs, rew, term, trunc, extras = env.step(act)
                step += 1
                if bool((term | trunc)[0]):
                    reason = int(u._term_reason[0])
                    break
            T = np.asarray(traj, dtype=np.float64)
            G = np.asarray(gates, dtype=np.float64)
            t = env_tgt
            offs = [cross_off(T, G[g]) for g in range(3)]
            if offs[t] is None and reason in (2, 3):
                offs[t] = float(np.hypot(T[-1, 1] - G[t, 1], T[-1, 2] - G[t, 2]))
            v = [o if o is not None else 9e9 for o in offs]
            attended = int(np.argmin(v)) if min(v) < 9e8 else -1
            ok += int(reason == 3)
            rows.append({"kdeg": kdeg, "ep": ep, "reason": reason, "step": step,
                         "env_tgt": env_tgt, "attended": attended})
            if (ep + 1) % 20 == 0:
                print(f"[S] k={kdeg:.0f}deg  {ep+1:3d} eps  succ={ok/(ep+1)*100:5.1f}%", flush=True)
            with open(os.path.join(args_cli.out, "episodes.jsonl"), "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")

    print("\n[S] =============== summary ===============")
    for kdeg in GAINS:
        S = [r for r in rows if r["kdeg"] == kdeg]
        n = len(S)
        o = sum(1 for r in S if r["reason"] == 3)
        a = sum(1 for r in S if r["attended"] == r["env_tgt"])
        print(f"[S] k={kdeg:5.1f}deg  n={n:3d}  succ={o/n*100:5.1f}%  sel={a/n*100:5.1f}%")
    for kdeg in GAINS:
        S = [r for r in rows if r["kdeg"] == kdeg]
        for g in range(3):
            G = [r for r in S if r["env_tgt"] == g]
            if G:
                print(f"[S]   k={kdeg:.0f} gate{g}: succ={np.mean([r['reason']==3 for r in G])*100:5.1f}%  n={len(G)}")
    env.close()
    print("[S] DONE")


if __name__ == "__main__":
    main()
    simulation_app.close()