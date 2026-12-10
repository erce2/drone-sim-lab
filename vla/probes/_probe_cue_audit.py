"""Is the colour cue itself bad in the closed loop, or does the model ignore it?

Offline (on the BASE model's frames) the cue lands within ~5-7 px for all three
colours.  But in closed loop the cue only helped the RED gate (+47pp) and hurt
blue.  Two candidate explanations:

  (a) the DETECTOR fails in the cue2 model's own states (they differ from the
      base model's), or
  (b) the detector is fine but the model doesn't use it for blue/green.

This runs the cue2 model closed loop and, at every query, compares the cue's
centroid with the ground-truth projection of the instructed gate, logging the
error and validity PER COLOUR.  No training, ~22 min for 100 episodes.

ASCII only.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--exec_steps", type=int, default=5)
parser.add_argument("--seed0", type=int, default=7000)
parser.add_argument("--out", type=str, default="C:/work/drone_lab/out/cueaudit")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "Isaac-DroneGateVLAVision-Direct-v0"
COLORS = ["red", "green", "blue"]
REFS = np.array([[0.395, 0.303, 0.302], [0.293, 0.414, 0.293], [0.317, 0.333, 0.351]],
                dtype=np.float32)
F_PX = 73.4


def qrot_b(vw, q):
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    return R.T @ vw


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
    return float(xs.mean()), float(ys.mean())


def main() -> None:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline

    pol = SmolVLAPolicy.from_pretrained(args_cli.ckpt).to("cuda").eval()
    pre = PolicyProcessorPipeline.from_pretrained(
        args_cli.ckpt, config_filename="policy_preprocessor.json", local_files_only=True)
    post = PolicyProcessorPipeline.from_pretrained(
        args_cli.ckpt, config_filename="policy_postprocessor.json", local_files_only=True)
    print("[A] policy loaded", flush=True)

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

    rec = []          # (colour, valid, err_px)
    ok = 0
    for ep in range(args_cli.episodes):
        torch.manual_seed(args_cli.seed0 + ep)
        obs, _ = env.reset()
        for _ in range(3):
            u.sim.render()
        env_tgt = int(u._target_idx[0])
        text = u.get_instructions()[0]
        chunk, ci, step, qi, reason = None, 0, 0, 0, 4
        while step < max_steps:
            if chunk is None or ci >= args_cli.exec_steps:
                rgb = u._cam.data.output["rgb"]
                img = rgb[0].detach().cpu().numpy()
                pos = u._robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
                q = u._robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
                G = u._gate_pos_w[0].detach().cpu().numpy().astype(np.float64)
                rel = qrot_b(G[env_tgt] - pos, q)
                c = cue(img, env_tgt)
                if rel[0] > 0.5 and abs(np.degrees(np.arctan2(rel[1], rel[0]))) < 45:
                    bu = np.degrees(np.arctan2(rel[1], rel[0]))
                    be = np.degrees(np.arctan2(rel[2], np.hypot(rel[0], rel[1])))
                    ut = np.clip(64.0 - F_PX * np.tan(np.radians(bu)), 0, 127)
                    vt = np.clip(64.0 - F_PX * np.tan(np.radians(be)), 0, 127)
                    if c is None:
                        rec.append((env_tgt, 0, np.nan, float(rel[0])))
                    else:
                        rec.append((env_tgt, 1, float(np.hypot(c[0] - ut, c[1] - vt)), float(rel[0])))
                st = obs["policy"][0].detach().float().cpu()
                if c is not None:
                    c4 = np.array([c[0] / 128.0, c[1] / 128.0, 0.05, 1.0], dtype=np.float32)
                else:
                    c4 = np.zeros(4, dtype=np.float32)
                st16 = torch.cat([st, torch.from_numpy(c4)]).unsqueeze(0)
                img0 = rgb[0].detach().cpu().float().permute(2, 0, 1) / 255.0
                b = pre({"observation.state": st16[0],
                         "observation.images.camera1": img0,
                         "task": text})
                with torch.inference_mode():
                    torch.manual_seed(args_cli.seed0 + ep * 1000 + qi)
                    c2 = pol.predict_action_chunk(b)
                chunk = post({"action": c2})["action"].clamp(-1.0, 1.0).to(u.device)
                ci = 0
                qi += 1
            act = chunk[:, ci, :]
            ci += 1
            obs, rew, term, trunc, extras = env.step(act)
            step += 1
            if bool((term | trunc)[0]):
                reason = int(u._term_reason[0])
                break
        ok += int(reason == 3)
        if (ep + 1) % 20 == 0:
            print(f"[A] {ep+1:3d} eps  succ={ok/(ep+1)*100:5.1f}%", flush=True)

    R = rec
    print(f"\n[A] queries logged={len(R)}  episodes={args_cli.episodes}")
    for c in range(3):
        S = [r for r in R if r[0] == c]
        if not S:
            continue
        valid = [r for r in S if r[1] == 1]
        errs = np.array([r[2] for r in valid]) if valid else np.array([np.nan])
        print(f"[A]   {COLORS[c]:5s} n={len(S):4d}  valid={len(valid)/len(S)*100:5.1f}%  "
              f"median err={np.nanmedian(errs):6.1f}px  "
              f"within20px={np.nanmean(errs < 20)*100 if valid else 0:5.1f}%")
    # split by range
    print("\n[A] median cue error by gate distance")
    for c in range(3):
        S = [r for r in R if r[0] == c and r[1] == 1]
        for lo, hi in ((0.5, 1.5), (1.5, 2.5), (2.5, 4.0)):
            E = [r[2] for r in S if lo <= r[3] < hi]
            if len(E) > 10:
                print(f"[A]   {COLORS[c]:5s} d in [{lo},{hi}) n={len(E):4d}  "
                      f"median={np.median(E):5.1f}px")
    print("[A] DONE")


if __name__ == "__main__":
    main()
    simulation_app.close()