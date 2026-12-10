"""Which sub-step of GATE SELECTION actually fails?

Selection decomposes into
  (1) read the instructed colour from text + one-hot
  (2) find the gate of that colour in the image
  (3) turn its position into a lateral/vertical command

This measures (3) directly and, by swapping the instruction, separates (1) from
(2)/(3).  For every saved policy frame we run the policy and ask: which of the
three gates does the commanded (a_lat, a_up) vector point at?

  arm TRUE   : the real instruction
  arm DECOY  : instruction AND one-hot both swapped to another colour

Read-out
  P(point at target | TRUE)  -- if low, the action ignores the instruction
  P(point at decoy  | DECOY) -- if high, the instruction->colour mapping works
                                and the loss is in finding/steering
  when it points elsewhere, is the chosen gate the most central / nearest /
  largest one?  That names the substitute rule the model falls back on.

ASCII only.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

F_PX = 73.4
COLORS = ["red", "green", "blue"]


def qrot_b(vw, q):
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    return R.T @ vw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"C:\work\drone_lab\out\ablate")
    ap.add_argument("--ckpt", default="C:/work/drone_lab/ckpt/smolvla_v6nv/checkpoints/025000/pretrained_model")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--qi_max", type=int, default=99, help="only use frames with qi <= this")
    args = ap.parse_args()

    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline

    pol = SmolVLAPolicy.from_pretrained(args.ckpt).to("cuda").eval()
    pre = PolicyProcessorPipeline.from_pretrained(
        args.ckpt, config_filename="policy_preprocessor.json", local_files_only=True)
    post = PolicyProcessorPipeline.from_pretrained(
        args.ckpt, config_filename="policy_postprocessor.json", local_files_only=True)

    I = np.load(args.dir + "/frames.npy")
    M = json.load(open(args.dir + "/frames_meta.json", encoding="utf-8"))
    sel = np.linspace(0, len(I) - 1, min(args.n, len(I))).astype(int)
    sel = np.array([i for i in sel if int(M[int(i)]['qi']) <= args.qi_max])

    def act(st, img, task):
        b = pre({"observation.state": torch.tensor(st, dtype=torch.float32),
                 "observation.images.camera1": torch.from_numpy(img).float().permute(2, 0, 1) / 255.0,
                 "task": task})
        with torch.inference_mode():
            torch.manual_seed(424242)
            c = pol.predict_action_chunk(b)
        return post({"action": c})["action"].clamp(-1, 1)[0, 0].cpu().numpy()

    rows = []
    for k in sel:
        m = M[k]
        tgt = int(m["tgt"])
        dec = (tgt + 1) % 3
        pos = np.array(m["pos"], dtype=np.float64)
        q = np.array(m["quat"], dtype=np.float64)
        G = np.array(m["gates"], dtype=np.float64)
        rel = np.stack([qrot_b(G[g] - pos, q) for g in range(3)])
        if rel[tgt, 0] <= 0.8:
            continue
        # the direction the policy SHOULD command for each gate (lateral, vertical)
        dirs = np.stack([rel[g, 1:3] for g in range(3)])
        norm = np.linalg.norm(dirs, axis=1, keepdims=True)
        dirs = dirs / np.maximum(norm, 1e-6)
        st = np.array(m["state"], dtype=np.float32)
        img = I[k]

        out = {}
        for arm, c in (("true", tgt), ("decoy", dec)):
            s = st.copy()
            s[9:12] = 0.0
            s[9 + c] = 1.0
            a = act(s, img, f"Fly through the {COLORS[c]} gate.")
            v = np.array([a[1], a[2]], dtype=np.float64)
            nv = np.linalg.norm(v)
            if nv < 0.05:
                out[arm] = (int(np.argmax(-np.abs(dirs[:, 0]) * 0)), nv)  # ambiguous
            else:
                cos = dirs @ (v / nv)
                out[arm] = (int(np.argmax(cos)), nv)
        # which gate is most central / nearest / largest in this frame?
        bearing = np.abs(np.degrees(np.arctan2(rel[:, 1], rel[:, 0])))
        central = int(np.argmin(bearing))
        near = int(np.argmin(rel[:, 0]))
        area = (1.0 / np.maximum(rel[:, 0], 0.1)) * np.hypot(0.45, 0.35)
        largest = int(np.argmax(area))
        rows.append((tgt, dec, out["true"][0], out["decoy"][0],
                     out["true"][1], out["decoy"][1], central, near, largest,
                     float(bearing[tgt])))

    R = np.array(rows, dtype=np.float64)
    n = len(R)
    tgt, dec = R[:, 0].astype(int), R[:, 1].astype(int)
    ct, cd = R[:, 2].astype(int), R[:, 3].astype(int)
    print(f"[S] frames={n}  (policy = base v6nv@25k)")
    print(f"[S] TRUE arm : action points at the TARGET gate  {np.mean(ct == tgt)*100:5.1f}%")
    print(f"[S] DECOY arm: action points at the DECOY  gate  {np.mean(cd == dec)*100:5.1f}%")
    print(f"[S] DECOY arm: action points at the ORIGINAL target {np.mean(cd == tgt)*100:5.1f}%")
    print()
    print("[S] when the TRUE arm is wrong, what does it point at instead?")
    wrong = ct != tgt
    if wrong.sum():
        print(f"[S]   n_wrong={int(wrong.sum())}  most-central gate {np.mean(ct[wrong] == R[wrong,6].astype(int))*100:5.1f}%  "
              f"nearest gate {np.mean(ct[wrong] == R[wrong,7].astype(int))*100:5.1f}%  "
              f"largest gate {np.mean(ct[wrong] == R[wrong,8].astype(int))*100:5.1f}%")
    print()
    print("[S] command magnitude |(a_lat,a_up)| : "
          f"true mean={R[:,4].mean():.3f}  decoy mean={R[:,5].mean():.3f}")
    print("[S] correctness vs |bearing| of the target")
    for lo, hi in ((0, 8), (8, 15), (15, 25), (25, 90)):
        m = (R[:, 9] >= lo) & (R[:, 9] < hi)
        if m.sum() > 5:
            print(f"[S]   |bearing| in [{lo:2d},{hi:2d}) n={int(m.sum()):3d}  "
                  f"points-at-target={np.mean(ct[m] == tgt[m])*100:5.1f}%")
    print("[S] DONE")


if __name__ == "__main__":
    main()
