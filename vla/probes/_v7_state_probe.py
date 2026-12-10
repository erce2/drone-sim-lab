"""Is the STATE input reaching the policy at all?

The instruction lives in two places: the 3-dim one-hot inside `observation.state`
(slots 9:12) and the text.  A probe on 300 frames showed that swapping the
one-hot leaves the action unchanged to 4 decimals.  Two explanations:

  (a) the model learned to ignore it (optimisation), or
  (b) the state never reaches the action expert (wiring).

This separates them: perturb one state block at a time and measure the action
change.  If *every* block is inert, the state path is broken, not undertrained.

Blocks: 0:3 linear velocity, 3:6 angular velocity, 6:9 projected gravity,
        9:12 target-colour one-hot.

Usage:
  call python.bat -u _v7_state_probe.py --ckpt <...> --dir C:/work/drone_lab/out/v7eval --n 200
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--dir", default="C:/work/drone_lab/out/v7eval")
ap.add_argument("--n", type=int, default=200)
args = ap.parse_args()

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402
from lerobot.processor import PolicyProcessorPipeline  # noqa: E402

COLORS = ["red", "green", "blue"]


def main():
    pol = SmolVLAPolicy.from_pretrained(args.ckpt).to("cuda").eval()
    pre = PolicyProcessorPipeline.from_pretrained(
        args.ckpt, config_filename="policy_preprocessor.json", local_files_only=True)
    post = PolicyProcessorPipeline.from_pretrained(
        args.ckpt, config_filename="policy_postprocessor.json", local_files_only=True)

    I = np.load(args.dir + "/frames.npy")
    M = json.load(open(args.dir + "/frames_meta.json", encoding="utf-8"))
    sel = np.linspace(0, len(I) - 1, min(args.n, len(I))).astype(int)

    def act(st, img, task):
        b = pre({"observation.state": torch.tensor(st, dtype=torch.float32),
                 "observation.images.camera1": torch.from_numpy(img).float().permute(2, 0, 1) / 255.0,
                 "task": task})
        with torch.inference_mode():
            torch.manual_seed(424242)
            c = pol.predict_action_chunk(b)
        return post({"action": c})["action"].clamp(-1, 1)[0, 0].cpu().numpy()

    deltas = {k: [] for k in ("linvel", "angvel", "gravity", "onehot", "text")}
    for k in sel:
        m = M[int(k)]
        st = np.array(m["state"], dtype=np.float32)
        img = I[k]
        tgt = int(m["tgt"])
        task = f"Fly through the {COLORS[tgt]} gate."
        base = act(st, img, task)

        s = st.copy(); s[0:3] *= 3.0
        deltas["linvel"].append(np.abs(act(s, img, task) - base).max())
        s = st.copy(); s[3:6] += 2.0
        deltas["angvel"].append(np.abs(act(s, img, task) - base).max())
        s = st.copy(); s[6:9] = -s[6:9]
        deltas["gravity"].append(np.abs(act(s, img, task) - base).max())
        s = st.copy(); s[9:12] = 0.0; s[9 + (tgt + 1) % 3] = 1.0
        deltas["onehot"].append(np.abs(act(s, img, task) - base).max())
        other = (tgt + 1) % 3
        deltas["text"].append(
            np.abs(act(st, img, f"Fly through the {COLORS[other]} gate.") - base).max())

    print(f"[SP] ckpt={args.ckpt}")
    print(f"[SP] frames={len(sel)}   mean max|delta action| per perturbation")
    for k, v in deltas.items():
        v = np.array(v)
        print(f"[SP]   {k:8s} mean={v.mean():.4f}  p50={np.median(v):.4f}  "
              f"p90={np.percentile(v, 90):.4f}  frac>0.05={np.mean(v > 0.05)*100:5.1f}%")
    print("\n[SP] if all blocks are <0.01 the state never reaches the action head;")
    print("[SP] if onehot/text are <0.01 while linvel/gravity move, the instruction")
    print("[SP] channel specifically is inert (optimisation), not the whole state path.")


if __name__ == "__main__":
    main()