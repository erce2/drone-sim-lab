"""Fix the instruction/target inconsistency in the v7 dataset.

Root cause: collect_demos.py reads u.get_instructions() / u.get_target_colors()
AFTER env.step() has already auto-reset the env, so every episode's recorded
instruction belongs to the NEXT episode on that env, while the 12-dim state's
one-hot still belongs to the episode actually recorded.  Result: 66% of samples
carry a text that contradicts the one-hot, and the model learns to ignore both.

This rewrites task_index (and the per-episode task lists if present) from the
state one-hot, which is authoritative.

Usage (server, C:\\work\\drone_lab):
  call python.bat -u _v7_fix_tasks.py --root datasets/drone_gate_v7
  call python.bat -u _v7_fix_tasks.py --root datasets/drone_gate_v7_nv
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

COLORS = ["red", "green", "blue"]

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="C:/work/drone_lab/datasets/drone_gate_v7")
ap.add_argument("--dry", action="store_true")
args = ap.parse_args()

root = args.root
tk = pq.read_table(os.path.join(root, "meta", "tasks.parquet")).to_pydict()
tasks = {int(a): b for a, b in zip(tk["task_index"], tk["__index_level_0__"])}
task_colour = {}
for ti, txt in tasks.items():
    c = next((i for i, name in enumerate(COLORS) if name in txt), -1)
    task_colour[ti] = c
by_colour = {c: sorted(ti for ti, cc in task_colour.items() if cc == c) for c in range(3)}
print(f"[F] tasks={len(tasks)}  per-colour templates: {by_colour}")
assert all(len(v) > 0 for v in by_colour.values()), "a colour has no template"

# -------- per-frame task_index, rebuilt from the one-hot -------------------
files = sorted(glob.glob(os.path.join(root, "data", "chunk-000", "*.parquet")))
print(f"[F] data files = {len(files)}")
rng = np.random.default_rng(11)
total = 0
fixed = 0
for f in files:
    t = pq.read_table(f, columns=["episode_index", "task_index", "observation.state"])
    ep = np.array(t.column("episode_index").to_pylist())
    old = np.array(t.column("task_index").to_pylist())
    st = np.array(t.column("observation.state").to_pylist(), dtype=np.float32)
    colour = st[:, 9:12].argmax(axis=1)
    # one template per episode, chosen at random among that colour's templates
    ep_choice = {}
    for e, c in zip(ep.tolist(), colour.tolist()):
        if e not in ep_choice:
            ep_choice[e] = int(by_colour[c][rng.integers(len(by_colour[c]))])
    new = np.array([ep_choice[e] for e in ep.tolist()], dtype=np.int64)
    fixed += int((new != old).sum())
    total += len(new)
    if args.dry:
        continue
    idx = t.schema.get_field_index("task_index")
    t2 = t.set_column(idx, t.schema.field(idx), pa.array(new.tolist(), type=t.schema.field(idx).type))
    pq.write_table(t2, f)
print(f"[F] rows={total}  task_index changed={fixed} ({fixed/max(total,1)*100:.1f}%)")

# -------- per-episode metadata, if it carries task lists -------------------
epdir = os.path.join(root, "meta", "episodes")
epfiles = sorted(glob.glob(os.path.join(epdir, "**", "*.parquet"), recursive=True))
for f in epfiles:
    t = pq.read_table(f)
    print(f"[F] episodes meta {os.path.basename(f)} cols={t.column_names}")
    if "tasks" in t.column_names:
        d = t.to_pydict()
        # rebuild each episode's task list from its first frame's colour
        data_files = sorted(glob.glob(os.path.join(root, "data", "chunk-000", "*.parquet")))
        first = {}
        for df in data_files:
            tt = pq.read_table(df, columns=["episode_index", "task_index", "observation.state"])
            e = np.array(tt.column("episode_index").to_pylist())
            ti = np.array(tt.column("task_index").to_pylist())
            st = np.array(tt.column("observation.state").to_pylist(), dtype=np.float32)
            for k in range(len(e)):
                if int(e[k]) not in first:
                    first[int(e[k])] = int(ti[k])
            if len(first) >= int(np.max(e)) + 1:
                break
        new_tasks = [[tasks[first[int(e)]]] if int(e) in first else d["tasks"][i]
                     for i, e in enumerate(d["episode_index"])]
        if args.dry:
            print("[F]   (dry) would rewrite per-episode task lists")
        else:
            col = t.schema.get_field_index("tasks")
            t2 = t.set_column(col, t.schema.field(col), pa.array(new_tasks, type=t.schema.field(col).type))
            pq.write_table(t2, f)
            print("[F]   rewritten")

# -------- verify ----------------------------------------------------------
bad = tot = 0
for f in files:
    t = pq.read_table(f, columns=["task_index", "observation.state"])
    ti = np.array(t.column("task_index").to_pylist())
    st = np.array(t.column("observation.state").to_pylist(), dtype=np.float32)
    oh = st[:, 9:12].argmax(axis=1)
    for a, b in zip(ti, oh):
        tot += 1
        bad += int(task_colour[int(a)] != int(b))
print(f"[F] VERIFY: text colour != one-hot colour : {bad}/{tot} ({bad/max(tot,1)*100:.2f}%)")
print(f"[F] {'PASS' if bad == 0 else 'FAIL'}")
print("[F] DONE")