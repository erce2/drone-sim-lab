"""录「成功 + 失败」对照视频：第三人称追尾 + 机载 FPV，叠加偏移与指令。

用法：
  call python.bat -u make_video_case.py --ckpt <pretrained_model> --max_episodes 14 --enable_cameras
输出：out/videos/case_success.mp4 / case_fail.mp4（各自一条），另有一条合并版 case_both.mp4
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", type=str, required=True)
parser.add_argument("--max_episodes", type=int, default=14)
parser.add_argument("--out", type=str, default="C:/work/drone_lab/out/videos")
parser.add_argument("--fps", type=int, default=10)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "Isaac-DroneGateVLAVision-Direct-v0"
TP_W, TP_H = 480, 360
FPV_S = 360
BAR = 64
REASON = {1: "CRASH", 2: "MISS", 3: "SUCCESS", 4: "TIMEOUT"}


def card(text, sub, w, h, colour=(255, 255, 255)):
    img = np.zeros((h, w, 3), np.uint8)
    cv2.putText(img, text, (int(w * 0.05), int(h * 0.40)), cv2.FONT_HERSHEY_SIMPLEX, 0.95, colour, 2, cv2.LINE_AA)
    cv2.putText(img, sub, (int(w * 0.05), int(h * 0.55)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 180, 180), 1, cv2.LINE_AA)
    return img


def frame(tp, fpv, l1, l2, l3):
    tp = cv2.cvtColor(tp, cv2.COLOR_RGB2BGR)
    if tp.shape[1] != TP_W or tp.shape[0] != TP_H:
        tp = cv2.resize(tp, (TP_W, TP_H), interpolation=cv2.INTER_AREA)
    fpv = cv2.cvtColor(fpv, cv2.COLOR_RGB2BGR)
    fpv = cv2.resize(fpv, (FPV_S, FPV_S), interpolation=cv2.INTER_NEAREST)
    body = np.hstack([tp, fpv])
    top = np.zeros((BAR, body.shape[1], 3), np.uint8)
    cv2.putText(top, l1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(top, l2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
    out = np.vstack([top, body])
    cv2.putText(out, "3rd person", (12, BAR + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, "FPV 128x128", (TP_W + 12, BAR + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, l3, (12, BAR + TP_H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    os.makedirs(args_cli.out, exist_ok=True)
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline

    pol = SmolVLAPolicy.from_pretrained(args_cli.ckpt).to("cuda").eval()
    pre = PolicyProcessorPipeline.from_pretrained(args_cli.ckpt, config_filename="policy_preprocessor.json", local_files_only=True)
    post = PolicyProcessorPipeline.from_pretrained(args_cli.ckpt, config_filename="policy_postprocessor.json", local_files_only=True)

    cfg = parse_env_cfg(TASK, device="cuda", num_envs=1)
    cfg.seed = 11
    cfg.enable_camera = True
    cfg.enable_gate_viz = True
    cfg.cam_width = 128
    cfg.cam_height = 128
    cfg.cam_update_period = 0.0
    cfg.latency_fixed_steps = 0
    cfg.enable_tp_cam = True
    cfg.tp_cam_width = TP_W
    cfg.tp_cam_height = TP_H
    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped

    fwd_s, lat_s, up_s = cfg.v_max_forward, cfg.v_max_lateral, cfg.v_max_vertical
    gets = {"SUCCESS": None, "MISS": None}
    tried = 0
    while tried < args_cli.max_episodes and (gets["SUCCESS"] is None or gets["MISS"] is None):
        tried += 1
        obs, _ = env.reset()
        for _ in range(5):
            u.sim.render()
        color = u.get_target_colors()[0]
        instr = u.get_instructions()[0]
        g0 = (u._robot.data.root_pos_w[0] - u._gate_pos_w[0, u._target_idx[0]]).cpu().numpy()
        print(f"[C] ep{tried}: '{instr}' 起点偏移 y={g0[1]:+.2f} z={g0[2]:+.2f}")

        frames, chunk, ci, step, reason = [], None, 0, 0, None
        last_rel = np.zeros(3)
        while step < 60:
            if chunk is None or ci >= 5:
                rgb = u._cam.data.output["rgb"]
                st = obs["policy"][0].detach().float().cpu()
                img0 = rgb[0].detach().cpu().float().permute(2, 0, 1) / 255.0
                b = pre({"observation.state": st, "observation.images.camera1": img0,
                         "task": u.get_instructions()[0]})
                with torch.inference_mode():
                    c = pol.predict_action_chunk(b)
                chunk = post({"action": c})["action"].clamp(-1.0, 1.0).to(u.device)
                ci = 0
            act = chunk[:, ci, :]
            ci += 1

            fpv = u._cam.data.output["rgb"][0].detach().cpu().numpy()
            try:
                u._tp_cam.update(1.0 / args_cli.fps, force_recompute=True)
            except TypeError:
                try:
                    u._tp_cam.update(1.0 / args_cli.fps)
                except Exception:  # noqa: BLE001
                    pass
            tp = u._tp_cam.data.output["rgb"][0].detach().cpu().numpy()
            a = act[0].cpu().numpy()
            rel = (u._robot.data.root_pos_w[0] - u._gate_pos_w[0, u._target_idx[0]]).cpu().numpy()
            l1 = f"{u.get_instructions()[0]}    t={step*0.1:.1f}s   speed=. (fwd {a[0]*fwd_s:+.2f} m/s)"
            l2 = (f"offset  x={rel[0]:+.2f}  y={rel[1]:+.2f}  z={rel[2]:+.2f}   |  "
                  f"cmd lat={a[1]*lat_s:+.2f}  up={a[2]*up_s:+.2f} m/s")
            l3 = f"target gate colour = {color.upper()}    step {step}"
            last_rel = rel.copy()
            frames.append(frame(tp, fpv, l1, l2, l3))

            obs, rew, term, trunc, extras = env.step(act)
            step += 1
            if bool((term | trunc)[0]):
                reason = int(u._term_reason[0])
                break

        nm = REASON.get(reason, "?")
        # 注意：done 之后环境已重置，必须用最后一帧捕获到的偏移
        print(f"[C]   -> {nm}  steps={step}  过门偏移 y={last_rel[1]:+.2f} z={last_rel[2]:+.2f}")
        if nm in gets and gets[nm] is None:
            gets[nm] = (instr, color, frames, reason, float(last_rel[1]), float(last_rel[2]))

    W, H = TP_W + FPV_S, BAR + TP_H
    outs = []
    for nm, key in [("SUCCESS", "SUCCESS"), ("MISS", "MISS")]:
        g = gets[key]
        if g is None:
            print(f"[C] 没录到 {nm}")
            continue
        instr, color, frames, reason, fy, fz = g
        path = os.path.join(args_cli.out, f"case_{key.lower()}.mp4")
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), args_cli.fps, (W, H))
        col = (120, 255, 120) if key == "SUCCESS" else (120, 120, 255)
        head = card(f"{nm}   -   VLA (SmolVLA, vision only)",
                    f'instruction: "{instr}"   target colour = {color.upper()}   '
                    f'final offset y={fy:+.2f} z={fz:+.2f} m  (gate half-width 0.45 m)', W, H, col)
        for _ in range(int(args_cli.fps * 2.0)):
            vw.write(head)
        for fr in frames:
            vw.write(fr)
        for _ in range(int(args_cli.fps * 1.5)):
            vw.write(head)
        vw.release()
        outs.append(path)
        print(f"[C] 写入 {path} ({len(frames)} 帧)")

    if len(outs) == 2:
        path = os.path.join(args_cli.out, "case_both.mp4")
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), args_cli.fps, (W, H))
        for p in outs:
            c = cv2.VideoCapture(p)
            while True:
                ok, fr = c.read()
                if not ok:
                    break
                vw.write(fr)
            c.release()
        vw.release()
        print(f"[C] 合并写入 {path}")
    env.close()
    print("[C] DONE")


if __name__ == "__main__":
    main()
    simulation_app.close()