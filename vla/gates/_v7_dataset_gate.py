"""Dataset acceptance gate -- run before ANY training.

Hard rules learned on 2026-12-10:
  1. instruction text colour MUST equal the state one-hot colour  (the collector
     used to read the instruction after env auto-reset -> 66% mismatch)
  2. state must NOT be able to predict the lateral action  (R^2 < 0.3), otherwise
     the model learns a damping controller and ignores vision

Usage (server):
  call python.bat -u _v7_dataset_gate.py --root C:/work/drone_lab/datasets/drone_gate_v7_nv
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--r2_limit", type=float, default=0.3)
args = ap.parse_args()

COLORS = ["red", "green", "blue"]
ROOT = args.root


def ridge_r2(S, A, alpha=1e-3):
    n = len(S)
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    tr, te = idx[: int(0.8 * n)], idx[int(0.8 * n):]
    mu, sd = S[tr].mean(0), S[tr].std(0) + 1e-6
    Xtr = np.concatenate([(S[tr] - mu) / sd, np.ones((len(tr), 1), np.float32)], 1)
    Xte = np.concatenate([(S[te] - mu) / sd, np.ones((len(te), 1), np.float32)], 1)
    w = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1]), Xtr.T @ A[tr])
    pred = Xte @ w
    return float(1 - ((A[te] - pred) ** 2).sum() / max(((A[te] - A[te].mean()) ** 2).sum(), 1e-9))


tk = pq.read_table(os.path.join(ROOT, "meta", "tasks.parquet")).to_pydict()
key = "__index_level_0__" if "__index_level_0__" in tk else list(tk.keys())[-1]
tasks = {int(a): b for a, b in zip(tk["task_index"], tk[key])}

files = sorted(glob.glob(os.path.join(ROOT, "data", "chunk-000", "*.parquet")))
S, A, TI = [], [], []
bad = tot = 0
for f in files[:3]:
    t = pq.read_table(f, columns=["task_index", "observation.state", "action"])
    ti = np.array(t.column("task_index").to_pylist())
    st = np.array(t.column("observation.state").to_pylist(), dtype=np.float32)
    ac = np.array(t.column("action").to_pylist(), dtype=np.float32)
    oh = st[:, 9:12].argmax(axis=1)
    for a, b in zip(ti, oh):
        txt = tasks.get(int(a), "")
        ci = next((i for i, c in enumerate(COLORS) if c in txt), -1)
        tot += 1
        bad += int(ci != int(b))
    S.append(st); A.append(ac); TI.append(ti)
S = np.concatenate(S); A = np.concatenate(A)

print(f"[G] root = {ROOT}")
print(f"[G] files = {len(files)}  rows checked = {tot}")
r_txt = bad / max(tot, 1) * 100
print(f"[G] rule 1  text colour != one-hot : {bad}/{tot} = {r_txt:.2f}%  "
      f"-> {'PASS' if bad == 0 else 'FAIL'}")
r2 = ridge_r2(S, A[:, 1])
print(f"[G] rule 2  R2(state -> a_lat) = {r2:+.3f}  "
      f"-> {'PASS' if r2 < args.r2_limit else 'FAIL'} (limit {args.r2_limit})")
print(f"[G] VERDICT: {'OK to train' if (bad == 0 and r2 < args.r2_limit) else 'DO NOT TRAIN'}")
print("[G] DONE")
