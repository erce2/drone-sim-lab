"""E1' + E1: closed-loop gate attribution + instruction-channel ablation.

Why this script exists
----------------------
Earlier counterfactual evidence ("the policy ignores colour") rests on n=30 and
on a crude attribution (final position's y/z distance to each gate, ignoring x).
This script fixes both:

  * every episode logs the three gate positions and the FULL trajectory, so the
    gate the drone actually flew at is measured by interpolating the trajectory
    onto each gate's x plane (no fixed window, no per-step quantisation);
  * arms are run in ONE process with the simulator reseeded before every
    episode, so all arms replay the identical gate layout and identical
    flow-matching noise -> paired comparison, McNemar-able.

Arms
----
  base   : nothing changed (text and one-hot as recorded)
  both   : text AND one-hot swapped to another colour
  text   : only the text swapped
  onehot : only the one-hot swapped (text still names the real target)
  zero   : one-hot zeroed (colour absent from state, text untouched)

Read-out
--------
  P_color = P(attended gate == requested gate)      closed-loop selection
  P_geom  = P(reason==3 | attended == requested)    can it fly through once aimed
  confusion matrix requested x attended

ASCII only (server console is GBK).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--arms", type=str, default="base,both,text,onehot,zero")
parser.add_argument("--episodes", type=int, default=200, help="episodes per arm")
parser.add_argument("--exec_steps", type=int, default=5, help="actions used per chunk before re-query")
parser.add_argument("--seed0", type=int, default=7000, help="episode seed = seed0 + ep")
parser.add_argument("--out", type=str, default="C:/work/drone_lab/out/ablate")
parser.add_argument("--dump_frames", type=int, default=1, help="1 = save base-arm query frames for the offline probe")
parser.add_argument("--max_steps", type=int, default=0, help="safety cap per episode (0 = env max_episode_length+2)")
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
ONOHET = slice(9, 12)
ARMS = [a.strip() for a in args_cli.arms.split(",") if a.strip()]


def crossing_offsets(T: np.ndarray, gates: np.ndarray, tgt: int, rel_prev, terminal: bool):
    """Lateral/vertical offset at each gate plane, in metres.

    Interpolates the recorded trajectory onto x == gate_x.  The terminal step is
    special: the crossing happens *inside* the last (unrecorded) step, so for the
    target gate we fall back to the pre-step relative position that the env itself
    used to decide pass/miss.
    """
    outs = []
    for g in range(gates.shape[0]):
        x = T[:, 0] - gates[g, 0]
        off = None
        for i in range(1, len(x)):
            if x[i - 1] < 0.0 <= x[i]:
                t = -x[i - 1] / max(x[i] - x[i - 1], 1e-9)
                y = T[i - 1, 1] + t * (T[i, 1] - T[i - 1, 1]) - gates[g, 1]
                z = T[i - 1, 2] + t * (T[i, 2] - T[i - 1, 2]) - gates[g, 2]
                off = float(np.hypot(y, z))
                break
        if off is None and g == tgt and terminal and rel_prev is not None:
            off = float(np.hypot(rel_prev[1], rel_prev[2]))
        outs.append(off)
    return outs


def main() -> None:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline

    pol = SmolVLAPolicy.from_pretrained(args_cli.ckpt).to("cuda").eval()
    pre = PolicyProcessorPipeline.from_pretrained(
        args_cli.ckpt, config_filename="policy_preprocessor.json", local_files_only=True
    )
    post = PolicyProcessorPipeline.from_pretrained(
        args_cli.ckpt, config_filename="policy_postprocessor.json", local_files_only=True
    )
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
    dt = float(u.cfg.sim.dt) * float(u.cfg.decimation)
    ep_max = int(getattr(u, "max_episode_length", 0) or 0)
    max_steps = args_cli.max_steps or (ep_max + 2 or 200)
    hw, hh = float(u.cfg.gate_half_width), float(u.cfg.gate_half_height)
    print(f"[A] env step dt={dt:.3f}s  max_episode_length={ep_max}  max_steps={max_steps}  "
          f"gate half w/h={hw}/{hh}  arms={ARMS}", flush=True)

    os.makedirs(args_cli.out, exist_ok=True)
    rows = []
    frames, fmeta = [], []

    for arm in ARMS:
        n_ok = n_req = n_geom = 0
        for ep in range(args_cli.episodes):
            torch.manual_seed(args_cli.seed0 + ep)      # identical gate layout for every arm
            obs, _ = env.reset()
            for _ in range(3):
                u.sim.render()

            gates = u._gate_pos_w[0].detach().cpu().numpy().copy()
            env_tgt = int(u._target_idx[0])
            req = env_tgt if arm in ("base", "zero") else (env_tgt + 1) % 3
            instr = u.get_instructions()[0]
            text = instr.replace(COLORS[env_tgt], COLORS[req]) if arm in ("text", "both") else instr

            chunk, ci, step, qi, reason = None, 0, 0, 0, 4
            traj, acts = [], []
            rel_prev = None
            while step < max_steps:
                if chunk is None or ci >= args_cli.exec_steps:
                    rgb = u._cam.data.output["rgb"]
                    st = obs["policy"][0].detach().float().cpu().clone()
                    if arm in ("onehot", "both"):
                        st[ONOHET] = 0.0
                        st[9 + req] = 1.0
                    elif arm == "zero":
                        st[ONOHET] = 0.0
                    img0 = rgb[0].detach().cpu().float().permute(2, 0, 1) / 255.0
                    b = pre({"observation.state": st,
                             "observation.images.camera1": img0,
                             "task": text})
                    with torch.inference_mode():
                        torch.manual_seed(args_cli.seed0 + ep * 1000 + qi)
                        c = pol.predict_action_chunk(b)
                    chunk = post({"action": c})["action"].clamp(-1.0, 1.0).to(u.device)
                    ci = 0
                    qi += 1
                    if arm == "base" and args_cli.dump_frames:
                        frames.append(rgb[0].detach().cpu().numpy().astype(np.uint8))
                        fmeta.append({
                            "ep": ep, "qi": qi - 1, "tgt": req, "step": step,
                            "pos": u._robot.data.root_pos_w[0].detach().cpu().numpy().round(4).tolist(),
                            "quat": u._robot.data.root_quat_w[0].detach().cpu().numpy().round(5).tolist(),
                            "gates": gates.round(4).tolist(),
                            "state": st.numpy().round(4).tolist(),
                        })
                act = chunk[:, ci, :]
                ci += 1
                traj.append(u._robot.data.root_pos_w[0].detach().cpu().numpy().copy())
                acts.append(act[0].detach().cpu().numpy().copy())
                rel_prev = (u._robot.data.root_pos_w[0] - u._gate_pos_w[0, env_tgt]).detach().cpu().numpy().copy()
                obs, rew, term, trunc, extras = env.step(act)
                step += 1
                if bool((term | trunc)[0]):
                    reason = int(u._term_reason[0])
                    break

            T = np.asarray(traj, dtype=np.float64)
            offs = crossing_offsets(T, gates, env_tgt, rel_prev, reason in (2, 3))
            d_end = [float(np.linalg.norm(T[-1] - gates[g])) for g in range(3)]
            # Live attribution (the authoritative one is recomputed offline from
            # traj / d_end / offs): a success by definition went through the target;
            # otherwise use the gate the final position is closest to in 3D.
            if reason == 3:
                attended = env_tgt
            elif min(d_end) <= 1.5:
                attended = int(np.argmin(d_end))
            else:
                attended = -1
            n_ok += int(reason == 3)
            n_req += int(attended == req)
            n_geom += int(reason == 3 and attended == req)
            A = np.asarray(acts, dtype=np.float32)
            rows.append({
                "arm": arm, "ep": ep, "reason": reason, "step": step,
                "env_tgt": env_tgt, "req": req, "attended": attended,
                "gates": gates.round(4).tolist(),
                "offs": [round(o, 3) if o is not None else None for o in offs],
                "d_end": [round(d, 3) for d in d_end],
                "traj": T.round(3).tolist(),
                "start": T[0].round(4).tolist(), "end": T[-1].round(4).tolist(),
                "act_abs_mean": A.mean(axis=0).round(3).tolist(),
            })
            if (ep + 1) % 20 == 0:
                k = ep + 1
                print(f"[A] {arm:6s} {k:3d} eps  succ={n_ok/k*100:5.1f}%  "
                      f"P_color={n_req/k*100:5.1f}%", flush=True)

        if args_cli.episodes:
            n = args_cli.episodes
            print(f"[A] ===== {arm} done: n={n} succ={n_ok} ({n_ok/n*100:.1f}%) "
                  f"P_color={n_req/n*100:.1f}% P_geom={n_geom/max(n_req,1)*100:.1f}% (n_req={n_req})",
                  flush=True)
        with open(os.path.join(args_cli.out, "episodes.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    # ---------------- summary ----------------
    print("\n[A] ================= summary =================", flush=True)
    for arm in ARMS:
        S = [r for r in rows if r["arm"] == arm]
        if not S:
            continue
        n = len(S)
        succ = sum(1 for r in S if r["reason"] == 3)
        att = sum(1 for r in S if r["attended"] >= 0)
        req = sum(1 for r in S if r["attended"] == r["req"])
        envt = sum(1 for r in S if r["attended"] == r["env_tgt"])
        geom = sum(1 for r in S if r["reason"] == 3 and r["attended"] == r["req"])
        crash = sum(1 for r in S if r["reason"] == 1)
        to = sum(1 for r in S if r["reason"] == 4)
        aam = np.mean([r["act_abs_mean"] for r in S], axis=0)
        print(f"[A] {arm:6s} n={n:3d} succ={succ/n*100:5.1f}% "
              f"P_color={req/n*100:5.1f}% follow_env={envt/n*100:5.1f}% "
              f"P_geom={geom/max(req,1)*100:5.1f}% unatt={(n-att)/n*100:4.1f}% "
              f"crash={crash/n*100:4.1f}% timeout={to/n*100:4.1f}% "
              f"|a|={np.round(aam,2).tolist()}", flush=True)

    print("\n[A] confusion: requested -> attended (rows=req color, cols=gate)", flush=True)
    for arm in ARMS:
        S = {r["ep"]: r for r in rows if r["arm"] == arm}
        if not S:
            continue
        M = np.zeros((3, 3), dtype=int)
        U = 0
        for r in S.values():
            if r["attended"] >= 0:
                M[r["req"], r["attended"]] += 1
            else:
                U += 1
        print(f"[A] -- {arm} --  unattributed={U}", flush=True)
        for i in range(3):
            print(f"[A]   req={COLORS[i]:5s} " + " ".join(f"{M[i, j]:4d}" for j in range(3)), flush=True)

    if frames:
        np.save(os.path.join(args_cli.out, "frames.npy"), np.stack(frames))
        with open(os.path.join(args_cli.out, "frames_meta.json"), "w", encoding="utf-8") as f:
            json.dump(fmeta, f)
        print(f"[A] saved frames: {len(frames)} -> {args_cli.out}/frames.npy", flush=True)

    env.close()
    print("[A] DONE", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()