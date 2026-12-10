"""Check instruction-text vs state one-hot consistency for any dataset.

If the v6 datasets show the same ~66% mismatch, then the 2026-12-10 bug
(collect_demos reading the instruction after env auto-reset) has been present
all along, and every v6 conclusion about "the model ignores language" has to be
re-examined.

Usage (server):
  call python.bat -u _v7_text_consistency_any.py --root C:/work/drone_lab/datasets/drone_gate_v6_nv
"""
from __future__ import annotations

import argparse
import collections
import glob
import os

import numpy as np
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--max_files", type=int, default=2)
args = ap.parse_args()

COLORS = ["red", "green", "blue"]
ROOT = args.root
tk = pq.read_table(os.path.join(ROOT, "meta", "tasks.parquet")).to_pydict()
key = "__index_level_0__" if "__index_level_0__" in tk else list(tk.keys())[-1]
tasks = {int(a): b for a, b in zip(tk["task_index"], tk[key])}

files = sorted(glob.glob(os.path.join(ROOT, "data", "chunk-000", "*.parquet")))[: args.max_files]
mism = 0
total = 0
table = collections.Counter()
for f in files:
    t = pq.read_table(f, columns=["task_index", "observation.state"])
    ti = np.array(t.column("task_index").to_pylist())
    st = np.array(t.column("observation.state").to_pylist(), dtype=np.float32)
    oh = st[:, 9:12].argmax(axis=1)
    for a, b in zip(ti, oh):
        txt = tasks.get(int(a), "")
        ci = next((i for i, c in enumerate(COLORS) if c in txt), -1)
        total += 1
        table[(ci, int(b))] += 1
        if ci != int(b):
            mism += 1
print(f"[C] root = {ROOT}")
print(f"[C] rows = {total}   text!=onehot = {mism} ({mism/max(total,1)*100:.2f}%)")
for ci in range(3):
    print(f"[C]   text={COLORS[ci]:5s} -> " +
          "  ".join(f"{COLORS[j]}:{table[(ci,j)]:6d}" for j in range(3)))
print("[C] DONE")