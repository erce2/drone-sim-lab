"""How much of the expert's lateral action can be explained WITHOUT knowing
which gate is the target?

This decides whether the marginal (instruction-ignoring) solution is "good
enough" for the loss.  For every sampled frame we compute the three gate
centroids in the image directly from the pixels, then fit linear models:

  A) a_lat ~ target gate's centroid            (needs the instruction)
  B) a_lat ~ mean of the three centroids       (no instruction at all)
  C) a_lat ~ target centroid residual vs mean  (only the conditional part)
  D) a_lat ~ one-hot only                      (instruction, no position)

Reported as R^2 on held-out frames.

ASCII only.
"""
from __future__ import annotations

import glob
import os

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = r"C:\work\drone_lab\datasets\drone_gate_v7"


def masks(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.int16)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    base = (s > 28) & (v > 55)
    return [base & ((h < 15) | (h > 165)),
            base & (h > 35) & (h < 90),
            base & (h > 95) & (h < 145)]


def r2(X, y, Xt, yt):
    X1 = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    Xt1 = np.concatenate([Xt, np.ones((len(Xt), 1))], axis=1)
    w = np.linalg.solve(X1.T @ X1 + 1e-3 * np.eye(X1.shape[1]), X1.T @ y)
    p = Xt1 @ w
    ss = ((yt - yt.mean()) ** 2).sum()
    return 1.0 - ((yt - p) ** 2).sum() / max(ss, 1e-9)


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "data", "chunk-000", "*.parquet")))[:3]
    U = []          # (n,3,2) centroids per colour, NaN if missing
    T = []          # target index
    A = []          # action (4)
    for f in files:
        t = pq.read_table(f, columns=["observation.images.camera1",
                                      "observation.state", "action"])
        imgs = t.column("observation.images.camera1").to_pylist()
        st = np.array(t.column("observation.state").to_pylist(), dtype=np.float32)
        ac = np.array(t.column("action").to_pylist(), dtype=np.float32)
        for i in range(0, len(imgs), 11):
            buf = np.frombuffer(imgs[i]["bytes"], np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            ms = masks(bgr)
            cen = np.full((3, 2), np.nan)
            for c, m in enumerate(ms):
                ys, xs = np.nonzero(m)
                if len(xs) > 8:
                    cen[c] = (xs.mean(), ys.mean())
            if np.isnan(cen).any():
                continue
            U.append(cen)
            T.append(int(np.argmax(st[i, 9:12])))
            A.append(ac[i])

    U = np.array(U); T = np.array(T); A = np.array(A)
    n = len(U)
    tgt = U[np.arange(n), T]                 # (n,2)
    mean = U.mean(axis=1)                    # (n,2)
    resid = tgt - mean
    oh = np.eye(3)[T]
    y = A[:, 1]                              # lateral command

    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    cut = n // 2
    tr, te = idx[:cut], idx[cut:]

    def ev(name, F):
        r = r2(F[tr], y[tr], F[te], y[te])
        print(f"[D] {name:44s} R2(held-out) = {r:+.3f}")

    print(f"[D] frames = {n}")
    ev("A target centroid (u,v)", tgt)
    ev("B mean of three centroids (no instruction)", mean)
    ev("C residual target-mean + mean", np.concatenate([resid, mean], axis=1))
    ev("D one-hot only", oh)
    ev("E residual only (pure conditional part)", resid)
    ev("F mean + one-hot", np.concatenate([mean, oh], axis=1))
    ev("G target centroid + one-hot", np.concatenate([tgt, oh], axis=1))

    print("\n[D] reading: if B is already high, an instruction-ignoring policy "
          "explains most of the action variance and the loss gives little "
          "incentive to learn conditioning.")
    print("[D] DONE")


if __name__ == "__main__":
    main()