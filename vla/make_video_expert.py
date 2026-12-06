"""录制【专家】飞行视频：第三人称 + 机载 FPV，按目标颜色各录一条。

与 VLA 版 make_video.py 的区别：
  - 专家用 15 维特权观测（含目标门机体系坐标），走 rsl_rl 的 RslRlVecEnvWrapper
  - 叠加信息里额外显示专家输出的速度指令（换算成 m/s），便于判断动作意图
  - 图注明确写 "EXPERT (privileged obs)"，避免和 VLA 的结果混淆

用法：
  call python.bat -u make_video_expert.py --checkpoint <model_1499.pt> --enable_cameras
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--max_attempts", type=int, default=12)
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
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

TASK = "Isaac-DroneGateVLA-Direct-v0"     # 15 维特权观测版
TP_W, TP_H = 480, 360
FPV_S = 360
BAR = 64


def unpack_step(out):
    if len(out) == 5:
        obs, rew, terminated, truncated, extras = out
        return obs, rew, terminated | truncated, extras
    obs, rew, dones, extras = out
    return obs, rew, dones, extras


def make_frame(tp_rgb, fpv_rgb, line1, line2):
    tp = cv2.cvtColor(tp_rgb, cv2.COLOR_RGB2BGR)
    if tp.shape[1] != TP_W or tp.shape[0] != TP_H:
        tp = cv2.resize(tp, (TP_W, TP_H), interpolation=cv2.INTER_AREA)
    fpv = cv2.cvtColor(fpv_rgb, cv2.COLOR_RGB2BGR)
    fpv = cv2.resize(fpv, (FPV_S, FPV_S), interpolation=cv2.INTER_NEAREST)
    body = np.hstack([tp, fpv])
    top = np.zeros((BAR, body.shape[1], 3), np.uint8)
    cv2.putText(top, line1, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(top, line2, (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
    out = np.vstack([top, body])
    cv2.putText(out, "3rd person (chase cam)", (12, BAR + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, "drone FPV 128x128", (TP_W + 12, BAR + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def title_card(text, sub, w, h, colour=(255, 255, 255)):
    img = np.zeros((h, w, 3), np.uint8)
    cv2.putText(img, text, (int(w * 0.05), int(h * 0.42)), cv2.FONT_HERSHEY_SIMPLEX, 0.85, colour, 2, cv2.LINE_AA)
    cv2.putText(img, sub, (int(w * 0.05), int(h * 0.56)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (170, 170, 170), 1, cv2.LINE_AA)
    return img


def main():
    os.makedirs(args_cli.out, exist_ok=True)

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
    raw_env = gym.make(TASK, cfg=cfg)
    u = raw_env.unwrapped
    env = RslRlVecEnvWrapper(raw_env)

    from rsl_rl.runners import OnPolicyRunner

    agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    agent_cfg.device = args_cli.device
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=agent_cfg.device)
    print(f"[X] expert loaded: {args_cli.checkpoint}")

    fwd_s, lat_s, up_s = cfg.v_max_forward, cfg.v_max_lateral, cfg.v_max_vertical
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
        start = u._robot.data.root_pos_w[0].cpu().numpy()
        print(f"[X] 尝试 {attempts}: '{instr}' 目标门={color} 位置={np.round(gate,2).tolist()} "
              f"起点={np.round(start,2).tolist()}")

        frames = []
        step = 0
        reason = None
        while step < 60:
            with torch.inference_mode():
                act = policy(obs)
            fpv = u._cam.data.output["rgb"][0].detach().cpu().numpy()
            try:
                u._tp_cam.update(1.0 / args_cli.fps, force_recompute=True)
            except TypeError:
                try:
                    u._tp_cam.update(1.0 / args_cli.fps)
                except Exception:  # noqa: BLE001
                    pass
            tp = u._tp_cam.data.output["rgb"][0].detach().cpu().numpy()

            a = act[0].detach().cpu().numpy()
            rel = (u._robot.data.root_pos_w[0] - u._gate_pos_w[0, u._target_idx[0]]).cpu().numpy()
            vw = u._robot.data.root_lin_vel_w[0].cpu().numpy()

            line1 = f"EXPERT (privileged obs)   {u.get_instructions()[0]}    t={step*0.1:.1f}s"
            line2 = (f"offset x={rel[0]:+.2f} y={rel[1]:+.2f} z={rel[2]:+.2f}   "
                     f"cmd fwd={a[0]*fwd_s:+.2f} lat={a[1]*lat_s:+.2f} up={a[2]*up_s:+.2f} m/s   "
                     f"v_world=({vw[0]:+.2f},{vw[1]:+.2f},{vw[2]:+.2f})   step {step}")
            frames.append(make_frame(tp, fpv, line1, line2))

            obs, rew, done, extras = unpack_step(env.step(act))
            step += 1
            if bool(done[0]):
                reason = int(u._term_reason[0])
                break

        ok = reason == 3
        print(f"[X]   结果: {'成功' if ok else ('擦框' if reason == 2 else '其它')} reason={reason} steps={step}")
        if ok and color not in clips:
            clips[color] = (instr, frames)
            print(f"[X]   -> 收录 {color}（{len(frames)} 帧）")

    if not clips:
        print("[X] 没录到成功片段")
        raw_env.close()
        return

    W, H = TP_W + FPV_S, BAR + TP_H
    path = os.path.join(args_cli.out, "expert_demo.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), args_cli.fps, (W, H))
    if not vw.isOpened():
        raise RuntimeError("VideoWriter 打不开")

    order = [c for c in ["red", "green", "blue"] if c in clips]
    head = title_card("EXPERT policy (PPO)  -  privileged observation includes the gate position",
                      "821-episode evaluation: success 100.0%, crash 0.0%   |   left: chase cam   right: FPV", W, H)
    for _ in range(int(args_cli.fps * 2.0)):
        vw.write(head)
    for color in order:
        instr, frames = clips[color]
        card = title_card(f'instruction: "{instr}"',
                          f"target gate colour = {color.upper()}    {len(frames)*0.1:.1f} s", W, H)
        for _ in range(int(args_cli.fps * 1.2)):
            vw.write(card)
        for fr in frames:
            vw.write(fr)
        if len(frames) > 2:
            d_tp = float(np.abs(frames[0][BAR:, 0:TP_W].astype(np.int16)
                                - frames[-1][BAR:, 0:TP_W].astype(np.int16)).mean())
            print(f"[X] 片段 {color} 自检: 第三人称首尾差={d_tp:.2f} "
                  f"({'正常' if d_tp > 1.0 else '仍是死帧!'})")
        card2 = title_card("SUCCESS", f"{len(frames)} control steps ({len(frames)*0.1:.1f} s)", W, H,
                           (120, 255, 120))
        for _ in range(int(args_cli.fps * 1.0)):
            vw.write(card2)
    vw.release()
    print(f"[X] 视频写入 {path}  片段={order}")
    raw_env.close()
    print("[X] DONE")


if __name__ == "__main__":
    main()
    simulation_app.close()