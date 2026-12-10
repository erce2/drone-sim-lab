"""v7 专家飞行录像：多场景，每条 mp4 同时给第三人称（追尾）和第一人称（FPV）。

每个场景输出三样东西：
  v7_s{seed}.mp4        左：追尾相机 / 右：机载 FPV，标注指令、目标色、偏移、速度指令
  v7_s{seed}_sheet.png  接触表：FPV 一行 + 追尾一行，取 t=0/25/50/75/100%
  meta.json             全部场景的指令、目标色、三扇门坐标、起点、步数、结果

用法（服务器 C:\\work\\drone_lab 下）：
  call python.bat -u make_video_expert_v7.py --checkpoint <model_500.pt> --enable_cameras

ASCII only（服务器控制台 GBK）。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--seeds", type=str, default="9001,9002,9003,9004,9005,9006,9007,9008,9009")
parser.add_argument("--out", type=str, default="C:/work/drone_lab/out/videos_v7")
parser.add_argument("--fps", type=int, default=10)
parser.add_argument("--max_steps", type=int, default=80)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

TASK = "Isaac-DroneGateVLA-Direct-v0"
TP_W, TP_H = 480, 360
FPV_S = 360
BAR = 64


def unpack_step(out):
    if len(out) == 5:
        obs, rew, terminated, truncated, extras = out
        return obs, rew, terminated | truncated, extras
    obs, rew, dones, extras = out
    return obs, rew, dones, extras


def compose(tp_rgb, fpv_rgb, line1, line2):
    tp = cv2.resize(cv2.cvtColor(tp_rgb, cv2.COLOR_RGB2BGR), (TP_W, TP_H), interpolation=cv2.INTER_AREA)
    fpv = cv2.resize(cv2.cvtColor(fpv_rgb, cv2.COLOR_RGB2BGR), (FPV_S, FPV_S),
                     interpolation=cv2.INTER_NEAREST)
    body = np.hstack([tp, fpv])
    top = np.zeros((BAR, body.shape[1], 3), np.uint8)
    cv2.putText(top, line1, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(top, line2, (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (185, 185, 185), 1, cv2.LINE_AA)
    out = np.vstack([top, body])
    cv2.putText(out, "3rd person (chase)", (12, BAR + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, "FPV 128x128 (policy input)", (TP_W + 12, BAR + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def sheet(frames_tp, frames_fpv, tag):
    n = len(frames_fpv)
    idx = [min(max(i, 0), n - 1) for i in [0, n // 4, n // 2, (3 * n) // 4, n - 1]]
    cell = 200
    rows = []
    for src, label in ((frames_fpv, "FPV"), (frames_tp, "CHASE")):
        row = []
        for i in idx:
            img = cv2.resize(src[i], (cell, cell), interpolation=cv2.INTER_AREA)
            cv2.putText(img, f"{label} t={i*0.1:.1f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (0, 255, 255), 1, cv2.LINE_AA)
            row.append(img)
        rows.append(np.hstack(row))
    canvas = np.vstack(rows)
    cv2.putText(canvas, tag, (8, canvas.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main():
    os.makedirs(args_cli.out, exist_ok=True)
    seeds = [int(s) for s in args_cli.seeds.split(",") if s.strip()]

    cfg = parse_env_cfg(TASK, device="cuda", num_envs=1)
    cfg.seed = 11
    cfg.enable_camera = True
    cfg.enable_gate_viz = True
    cfg.cam_width, cfg.cam_height = 128, 128
    cfg.cam_update_period = 0.0
    cfg.latency_fixed_steps = 0
    cfg.enable_tp_cam = True
    cfg.tp_cam_width, cfg.tp_cam_height = TP_W, TP_H
    raw_env = gym.make(TASK, cfg=cfg)
    u = raw_env.unwrapped
    env = RslRlVecEnvWrapper(raw_env)

    from rsl_rl.runners import OnPolicyRunner

    agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args_cli.device
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=agent_cfg.device)
    print(f"[V] expert loaded: {args_cli.checkpoint}", flush=True)

    fwd_s, lat_s, up_s = cfg.v_max_forward, cfg.v_max_lateral, cfg.v_max_vertical
    W, H = TP_W + FPV_S, BAR + TP_H
    meta_all = []

    for seed in seeds:
        torch.manual_seed(seed)
        obs, _ = env.reset()
        for _ in range(5):
            u.sim.render()

        color = u.get_target_colors()[0]
        instr = u.get_instructions()[0]
        gates = u._gate_pos_w[0].detach().cpu().numpy().copy()
        tgt = int(u._target_idx[0])
        start = u._robot.data.root_pos_w[0].detach().cpu().numpy().copy()

        frames_tp, frames_fpv, labels = [], [], []
        step, reason = 0, None
        while step < args_cli.max_steps:
            with torch.inference_mode():
                a = policy(obs)
            fpv = u._cam.data.output["rgb"][0].detach().cpu().numpy().copy()
            try:
                u._tp_cam.update(1.0 / args_cli.fps, force_recompute=True)
            except TypeError:
                try:
                    u._tp_cam.update(1.0 / args_cli.fps)
                except Exception:  # noqa: BLE001
                    pass
            tp = u._tp_cam.data.output["rgb"][0].detach().cpu().numpy().copy()

            rel = (u._robot.data.root_pos_w[0] - u._gate_pos_w[0, u._target_idx[0]]).cpu().numpy()
            av = a[0].detach().cpu().numpy()
            labels.append((
                f'EXPERT  "{instr}"   target={color.upper()}   '
                f'x_plane={gates[0,0]:.2f}m   t={step*0.1:.1f}s',
                f"offset to target: x={rel[0]:+.2f} y={rel[1]:+.2f} z={rel[2]:+.2f} m   "
                f"cmd fwd={av[0]*fwd_s:+.2f} lat={av[1]*lat_s:+.2f} up={av[2]*up_s:+.2f} m/s",
            ))
            frames_fpv.append(fpv)
            frames_tp.append(tp)

            obs, rew, done, extras = unpack_step(env.step(a))
            step += 1
            if bool(done[0]):
                reason = int(u._term_reason[0])
                break

        mp4 = os.path.join(args_cli.out, f"v7_s{seed}.mp4")
        vw = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*"mp4v"), args_cli.fps, (W, H))
        for k in range(len(frames_fpv)):
            vw.write(compose(frames_tp[k], frames_fpv[k], labels[k][0], labels[k][1]))
        vw.release()

        ok = reason == 3
        tag = f"seed={seed}  {instr}  result={'PASS' if ok else 'reason=%s' % reason}"
        cv2.imwrite(os.path.join(args_cli.out, f"v7_s{seed}_sheet.png"),
                    sheet(frames_tp, frames_fpv, tag))

        meta_all.append({
            "seed": seed, "instruction": instr, "target_color": color,
            "target_index": tgt, "gates": gates.round(3).tolist(),
            "start": start.round(3).tolist(), "steps": step,
            "reason": reason, "success": bool(ok),
            "mp4": os.path.basename(mp4), "sheet": f"v7_s{seed}_sheet.png",
        })
        print(f"[V] seed={seed} {color:5s} steps={step:2d} "
              f"{'PASS' if ok else 'FAIL(reason=%s)' % reason}  -> {os.path.basename(mp4)}",
              flush=True)

    with open(os.path.join(args_cli.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_all, f, ensure_ascii=False, indent=1)
    n_ok = sum(1 for m in meta_all if m["success"])
    print(f"[V] DONE  scenes={len(meta_all)}  pass={n_ok}")
    os._exit(0)


if __name__ == "__main__":
    main()