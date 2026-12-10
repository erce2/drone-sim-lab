"""Vision-tower probe v2: at what input resolution can the FROZEN tower localise
each gate colour, and is that resolution enough to tell the gates apart?

v1 result that motivates this: a 128x128 frame produces only an 8x8 token grid
(16 px per cell), while the gate frame is 3-4 px wide and neighbouring gates sit
30-60 px apart.  So "can it tell which gate is red" is a resolution question.

Method: take the policy's own preprocessed tensor at 128, bilinearly upsample it
to 128/192/256/384 (same normalisation, more sampling), run the frozen tower,
ridge-regress token features onto a Gaussian heat-map centred on that colour's
blob centroid, and report the ARGMAX localisation error in raw-image pixels
against a shuffled-target control.

Usage (server, C:\\work\\drone_lab):
  call python.bat -u _v7_vision_probe2.py --n 64 --device cpu
"""
from __future__ import annotations

import argparse
import glob
import math
import os

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="C:/work/drone_lab/ckpt/smolvla_v7/checkpoints/015000/pretrained_model")
ap.add_argument("--root", default="C:/work/drone_lab/datasets/drone_gate_v7")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--ridge", type=float, default=10.0)
ap.add_argument("--sizes", default="128,192,256,384")
ap.add_argument("--device", default="cpu")
args = ap.parse_args()

COLORS = ["red", "green", "blue"]


def masks(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.int16)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    base = (s > 28) & (v > 55)
    return [base & ((h < 15) | (h > 165)),
            base & (h > 35) & (h < 90),
            base & (h > 95) & (h < 145)]


def load_frames(n):
    files = sorted(glob.glob(os.path.join(args.root, "data", "chunk-000", "*.parquet")))[:2]
    imgs, cents = [], []
    per = max(1, n // max(1, len(files)))
    for f in files:
        t = pq.read_table(f, columns=["observation.images.camera1"])
        rows = t.column("observation.images.camera1").to_pylist()
        step = max(1, len(rows) // per)
        for i in range(0, len(rows), step):
            buf = np.frombuffer(rows[i]["bytes"], np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            ms = masks(bgr)
            c = []
            for m in ms:
                ys, xs = np.nonzero(m)
                c.append((float(xs.mean()), float(ys.mean())) if len(xs) > 8 else None)
            if any(x is None for x in c):
                continue
            imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cents.append(c)
            if len(imgs) >= n:
                return imgs, np.array(cents, dtype=np.float32)
    return imgs, np.array(cents, dtype=np.float32)


def main():
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline

    print("[V2] loading policy (CPU)...", flush=True)
    pol = SmolVLAPolicy.from_pretrained(args.ckpt).to(args.device).float().eval()
    pre = PolicyProcessorPipeline.from_pretrained(
        args.ckpt, config_filename="policy_preprocessor.json", local_files_only=True)
    vis = pol.model.vlm_with_expert.vlm.model.vision_model

    imgs, cents = load_frames(args.n)
    print(f"[V2] frames = {len(imgs)}", flush=True)

    task = "Fly through the red gate."
    xs = torch.stack([torch.from_numpy(a).permute(2, 0, 1).float() / 255.0 for a in imgs])
    bb = pre({"observation.state": torch.zeros(len(imgs), 12),
              "observation.images.camera1": xs,
              "task": [task] * len(imgs)})
    pv = None
    for k in bb:
        if "image" in str(k) and torch.is_tensor(bb[k]):
            pv = bb[k]
            break
    if pv is None:
        raise SystemExit("[V2] no image tensor")
    if pv.ndim == 3:
        pv = pv.unsqueeze(0)
    pv = pv.detach().cpu()
    print(f"[V2] native preprocessed tensor: {tuple(pv.shape)}", flush=True)

    rng = np.random.default_rng(0)
    for size in [int(s) for s in args.sizes.split(",")]:
        p = torch.nn.functional.interpolate(pv, size=(size, size), mode="bilinear",
                                            align_corners=False)
        with torch.inference_mode():
            out = vis(pixel_values=p, output_hidden_states=True)
        X = out.last_hidden_state.numpy()
        N, P, D = X.shape
        G = int(round(math.sqrt(P)))
        cell = 128.0 / G
        py, px = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
        py = py.ravel().astype(np.float64); px = px.ravel().astype(np.float64)
        Xf = X.reshape(N * P, D).astype(np.float64)
        Xf = np.concatenate([Xf, np.ones((N * P, 1))], axis=1)
        A = Xf.T @ Xf + args.ridge * np.eye(Xf.shape[1])
        row = [f"{size:3d}px {G}x{G}"]
        for c in range(3):
            Y = np.zeros((N, P))
            for i in range(N):
                gx = cents[i, c, 0] / cell; gy = cents[i, c, 1] / cell
                Y[i] = np.exp(-((px - gx) ** 2 + (py - gy) ** 2) / (2 * 1.2 ** 2))
            Yr = Y.ravel()
            W = np.linalg.solve(A, Xf.T @ Yr)
            pred = (Xf @ W).reshape(N, P)
            j = pred.argmax(axis=1)
            ex = (px[j] + 0.5) * cell - cents[:, c, 0]
            ey = (py[j] + 0.5) * cell - cents[:, c, 1]
            err = np.hypot(ex, ey)
            Ys = Y[rng.permutation(N)].ravel()
            Ws = np.linalg.solve(A, Xf.T @ Ys)
            ps = (Xf @ Ws).reshape(N, P).argmax(axis=1)
            exs = (px[ps] + 0.5) * cell - cents[:, c, 0]
            eys = (py[ps] + 0.5) * cell - cents[:, c, 1]
            errs = np.hypot(exs, eys)
            row.append(f"{COLORS[c]} p50={np.median(err):5.1f}/shuf={np.median(errs):5.1f}px")
        print("[V2] " + "  ".join(row), flush=True)

    print("\n[V2] gate-to-gate spacing 30-60 px; frame bar width 3-4 px; "
          "median error must be well under 30 px to disambiguate.")
    print("[V2] DONE")


if __name__ == "__main__":
    main()