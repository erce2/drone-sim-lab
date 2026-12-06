"""录制成果视频：第三人称 + 无人机 FPV 双视角，按目标颜色各录一条成功回合。

布局：左 = 仿真第三人称（480x360），右 = 机载 FPV（128x128 放大到 360x360）
输出：out/videos/v5_demo.mp4（10 fps，真实速度回放）

第三人称相机由环境在 _setup_scene 里创建（cfg.enable_tp_cam=True），
注册到 scene.sensors 才会被正确初始化 —— 在脚本里直接 new 一个 Camera 会崩。

用法：
  call python.bat -u make_video.py --checkpoint <pretrained_model> --enable_cameras
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--max_attempts", type=int, default=16)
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


def make_frame(tp_rgb, fpv_rgb, line1, line2):
    tp = cv2.cvtColor(tp_rgb, cv2.COLOR_RGB2BGR)
    if tp.shape[1] != TP_W or tp.shape[0] != TP_H:
        tp = cv2.resize(tp, (TP_W, TP_H), interpolation=cv2.INTER_AREA)
    fpv = cv2.cvtColor(fpv_rgb, cv2.COLOR_RGB2BGR)
    fpv = cv2.resize(fpv, (FPV_S, FPV_S), interpolation=cv2.INTER_NEAREST)

    body = np.hstack([tp, fpv])
    top = np.zeros((BAR, body.shape[1], 3), np.uint8)
    cv2.putText(top, line1, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(top, line2, (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    out = np.vstack([top, body])
    cv2.putText(out, "3rd person", (12, BAR + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, "drone FPV 128x128", (TP_W + 12, BAR + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def title_card(text, sub, w, h):
    img = np.zeros((h, w, 3), np.uint8)
    cv2.putText(img, text, (int(w * 0.05), int(h * 0.44)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, sub, (int(w * 0.05), int(h * 0.58)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (170, 170, 170), 1, cv2.LINE_AA)
    return img


def main():
    os.makedirs(args_cli.out, exist_ok=True)

    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline

    pol = SmolVLAPolicy.from_pretrained(args_cli.checkpoint).to("cuda").eval()
    pre = PolicyProcessorPipeline.from_pretrained(args_cli.checkpoint, config_filename="policy_preprocessor.json", local_files_only=True)
    post = PolicyProcessorPipeline.from_pretrained(args_cli.checkpoint, config_filename="policy_postprocessor.json", local_files_only=True)
    print(f"[V] policy loaded: {args_cli.checkpoint}")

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
    if not hasattr(u, "_tp_cam"):
        print("[V] 第三人称相机没有创建成功，退出")
        env.close()
        return

    obs, _ = env.reset()
    for _ in range(5):
        u.sim.render()
    probe = u._tp_cam.data.output["rgb"][0].detach().cpu().numpy().astype(np.float32)
    sat = probe.max(2) - probe.min(2)
    ys, xs = np.nonzero(sat > 70)
    if len(xs) > 50:
        print(f"[V] 第三人称画面自检: 高饱和像素 {len(xs)} 个, 中心≈({xs.mean():.0f},{ys.mean():.0f}), "
              f"x[{xs.min()},{xs.max()}] y[{ys.min()},{ys.max()}] 画幅 {TP_W}x{TP_H}")
    else:
        print(f"[V] 第三人称画面自检: 高饱和像素只有 {len(xs)} 个 —— 相机可能没对准")

    clips = {}
    attempts = 0
    while attempts < args_cli.max_attempts and len(clips) < 3:
        attempts += 1
        obs, _ = env.reset()
        for _ in range(5):
            u.sim.render()
        color = u.get_target_colors()[0]
        instr = u.get_instructions()[0]
        gate = u._gate_pos_w[0, u._target_idx[0]].cpu().numpy()
        print(f"[V] 尝试 {attempts}: '{instr}' 目标门={color} 位置={np.round(gate, 2).tolist()}")

        frames = []
        chunk = None
        ci = 0
        step = 0
        reason = None
        while step < 45:
            if chunk is None or ci >= 5:
                rgb = u._cam.data.output["rgb"]
                st = obs["policy"][0].detach().float().cpu()
                img0 = rgb[0].detach().cpu().float().permute(2, 0, 1) / 255.0
                batch = pre({"observation.state": st, "observation.images.camera1": img0,
                             "task": u.get_instructions()[0]})
                with torch.inference_mode():
                    c = pol.predict_action_chunk(batch)
                chunk = post({"action": c})["action"].clamp(-1.0, 1.0).to(u.device)
                ci = 0
            act = chunk[:, ci, :]
            ci += 1

            fpv = u._cam.data.output["rgb"][0].detach().cpu().numpy()
            # 第三人称相机不会自己刷新，必须显式 update（否则拿到冻结帧）
            try:
                u._tp_cam.update(1.0 / args_cli.fps, force_recompute=True)
            except TypeError:
                try:
                    u._tp_cam.update(1.0 / args_cli.fps)
                except Exception:  # noqa: BLE001
                    pass
            tp = u._tp_cam.data.output["rgb"][0].detach().cpu().numpy()
            rel = (u._robot.data.root_pos_w[0] - u._gate_pos_w[0, u._target_idx[0]]).cpu().numpy()
            line1 = f"{u.get_instructions()[0]}    t = {step * 0.1:.1f} s"
            line2 = (f"offset to gate: x={rel[0]:+.2f}  y={rel[1]:+.2f}  z={rel[2]:+.2f} m"
                     f"        step {step}")
            frames.append(make_frame(tp, fpv, line1, line2))

            obs, rew, term, trunc, extras = env.step(act)
            step += 1
            if bool((term | trunc)[0]):
                reason = int(u._term_reason[0])
                break

        ok = reason == 3
        print(f"[V]   结果: {'成功' if ok else ('擦框' if reason == 2 else '坠机/其它')} "
              f"reason={reason} steps={step}")
        if ok and color not in clips:
            clips[color] = (instr, frames)
            print(f"[V]   -> 收录 {color} 片段（{len(frames)} 帧）")

    if not clips:
        print("[V] 没有录到成功片段")
        env.close()
        return

    W, H = TP_W + FPV_S, BAR + TP_H
    path = os.path.join(args_cli.out, "v5_demo.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), args_cli.fps, (W, H))
    if not vw.isOpened():
        raise RuntimeError("VideoWriter 打不开（opencv 编码器不可用）")

    order = [c for c in ["red", "green", "blue"] if c in clips]
    head = title_card("SmolVLA 0.45B  -  language-conditioned drone flight  -  closed loop in Isaac Sim",
                      "left: third-person view      right: on-board FPV 128x128      10 Hz control", W, H)
    for _ in range(int(args_cli.fps * 1.8)):
        vw.write(head)

    for color in order:
        instr, frames = clips[color]
        card = title_card(f'instruction: "{instr}"',
                          f"target gate colour = {color.upper()}    clip length {len(frames) * 0.1:.1f} s", W, H)
        for _ in range(int(args_cli.fps * 1.2)):
            vw.write(card)
        for fr in frames:
            vw.write(fr)
        # 内建自检：该片段第三人称是否真的在动
        if len(frames) > 2:
            a = frames[0][BAR:, 0:TP_W].astype(np.int16)
            b = frames[-1][BAR:, 0:TP_W].astype(np.int16)
            d_tp = float(np.abs(a - b).mean())
            d_fpv = float(np.abs(frames[0][BAR:, TP_W:].astype(np.int16)
                                 - frames[-1][BAR:, TP_W:].astype(np.int16)).mean())
            print(f"[V] 片段 {color} 自检: 第三人称首尾差={d_tp:.2f}  FPV首尾差={d_fpv:.2f} "
                  f"({'第三人称正常' if d_tp > 1.0 else '第三人称仍是死帧!'})")
        card2 = title_card("SUCCESS  -  passed through the requested gate",
                           f"{len(frames)} control steps  ({len(frames) * 0.1:.1f} s)", W, H)
        for _ in range(int(args_cli.fps * 1.0)):
            vw.write(card2)

    if len(order) >= 3:
        tail = title_card("one policy, three different instructions",
                          "the colour comes from the instruction text, not from a separate model per gate", W, H)
        for _ in range(int(args_cli.fps * 1.6)):
            vw.write(tail)
    vw.release()
    print(f"[V] 视频写入 {path}   片段={order}")
    env.close()
    print("[V] DONE")


if __name__ == "__main__":
    main()
    simulation_app.close()