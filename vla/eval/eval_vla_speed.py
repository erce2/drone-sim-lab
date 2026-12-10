"""Does flying slower fix the misses?  (cheapest untried lever)

Mechanism under test: the misses at the target plane are ~0.5 m and the failure
profile shows |dy| *growing* to 0.76 before partially recovering.  At 1.2 m/s the
drone covers the last 3 m in ~2.5 s, i.e. it gets very few chances to null the
offset.  The lateral/vertical authority (0.8 / 0.6 m/s) is set by separate cfg
fields, so scaling ONLY the forward cap gives strictly more correction authority
per metre travelled -- no retraining, no new data, fully deployable.

The env reads cfg.v_max_* on every inner-loop call, so the caps can be changed
between arms at runtime; the gate layouts stay identical because each episode is
re-seeded, which keeps the comparison paired.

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
parser.add_argument("--speeds", type=str, default="1.2,0.8,0.6",
                    help="comma list of forward speed caps [m/s]")
parser.add_argument("--up_scale", type=float, default=1.0, help="scale on the vertical cap")
parser.add_argument("--episodes", type=int, default=200, help="episodes per speed")
parser.add_argument("--exec_steps", type=int, default=5)
parser.add_argument("--seed0", type=int, default=7000)
parser.add_argument("--out", type=str, default="C:/work/drone_lab/out/speed")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401,E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

TASK = "Isaac-DroneGateVLAVision-Direct-v0"
SPEEDS = [float(s) for s in args_cli.speeds.split(",") if s.strip()]


def crossing_offsets(T, gates, tgt, rel_prev, terminal):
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
        args_cli.ckpt, config_filename="policy_preprocessor.json", local_files_only=True)
    post = PolicyProcessorPipeline.from_pretrained(
        args_cli.ckpt, config_filename="policy_postprocessor.json", local_files_only=True)
    print("[V] policy loaded", flush=True)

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
    base_fwd = float(u.cfg.v_max_forward)
    base_up = float(u.cfg.v_max_vertical)
    print(f"[V] nominal caps: fwd={base_fwd} up={base_up}  max_steps={max_steps}  speeds={SPEEDS}",
          flush=True)

    os.makedirs(args_cli.out, exist_ok=True)
    rows = []

    for sp in SPEEDS:
        u.cfg.v_max_forward = sp
        u.cfg.v_max_vertical = base_up * args_cli.up_scale
        ok = 0
        to = 0
        for ep in range(args_cli.episodes):
            torch.manual_seed(args_cli.seed0 + ep)
            obs, _ = env.reset()
            for _ in range(3):
                u.sim.render()
            gates = u._gate_pos_w[0].detach().cpu().numpy().copy()
            env_tgt = int(u._target_idx[0])
            text = u.get_instructions()[0]
            chunk, ci, step, qi, reason = None, 0, 0, 0, 4
            traj, rel_prev = [], None
            while step < max_steps:
                if chunk is None or ci >= args_cli.exec_steps:
                    rgb = u._cam.data.output["rgb"]
                    st = obs["policy"][0].detach().float().cpu().clone()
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
                act = chunk[:, ci, :4]   # aux models predict 6 dims; the env takes the first 4
                ci += 1
                traj.append(u._robot.data.root_pos_w[0].detach().cpu().numpy().copy())
                rel_prev = (u._robot.data.root_pos_w[0] - u._gate_pos_w[0, env_tgt]
                            ).detach().cpu().numpy().copy()
                obs, rew, term, trunc, extras = env.step(act)
                step += 1
                if bool((term | trunc)[0]):
                    reason = int(u._term_reason[0])
                    break
            T = np.asarray(traj, dtype=np.float64)
            offs = crossing_offsets(T, gates, env_tgt, rel_prev, reason in (2, 3))
            v = [o if o is not None else 9e9 for o in offs]
            attended = int(np.argmin(v)) if min(v) < 9e8 else -1
            ok += int(reason == 3)
            to += int(reason == 4)
            rows.append({"speed": sp, "ep": ep, "reason": reason, "step": step,
                         "env_tgt": env_tgt, "attended": attended,
                         "gates": gates.round(4).tolist(),
                         "end": T[-1].round(4).tolist()})
            if (ep + 1) % 20 == 0:
                print(f"[V] fwd={sp:.1f} {ep+1:3d} eps  succ={ok/(ep+1)*100:5.1f}%  "
                      f"timeout={to/(ep+1)*100:4.1f}%", flush=True)
            with open(os.path.join(args_cli.out, "episodes.jsonl"), "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")

    print("\n[V] =============== summary ===============", flush=True)
    for sp in SPEEDS:
        S = [r for r in rows if r["speed"] == sp]
        n = len(S)
        o = sum(1 for r in S if r["reason"] == 3)
        a = sum(1 for r in S if r["attended"] == r["env_tgt"])
        st = np.mean([r["step"] for r in S])
        to = sum(1 for r in S if r["reason"] == 4)
        print(f"[V] fwd={sp:.1f} n={n:3d} succ={o/n*100:5.1f}%  sel={a/n*100:5.1f}%  "
              f"steps={st:4.1f}  timeout={to/n*100:4.1f}%", flush=True)

    u.cfg.v_max_forward = base_fwd
    u.cfg.v_max_vertical = base_up
    env.close()
    print("[V] DONE", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()