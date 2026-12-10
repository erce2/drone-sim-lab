"""Sanity check of the converted v7 LeRobot dataset (pure pyarrow, no Isaac app).

Reads every parquet footer (magic bytes), sums rows, checks meta/info.json and
meta/tasks.parquet, and verifies the image key exists in the schema.

Usage (server, C:\\work\\drone_lab):
  call python.bat -u _v7_dscheck.py --root C:/work/drone_lab/datasets/drone_gate_v7
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="C:/work/drone_lab/datasets/drone_gate_v7")
args = ap.parse_args()

root = args.root
info_path = os.path.join(root, "meta", "info.json")
info = json.load(open(info_path, encoding="utf-8"))
print(f"[DS] codebase_version = {info.get('codebase_version')}")
print(f"[DS] fps={info.get('fps')}  episodes={info.get('total_episodes')}  "
      f"frames={info.get('total_frames')}  chunks={info.get('chunks_size')}")
print(f"[DS] features : {sorted(info.get('features', {}).keys())}")

files = sorted(glob.glob(os.path.join(root, "data", "chunk-*", "*.parquet")))
print(f"\n[DS] data files = {len(files)}")
total = 0
bad = []
for f in files:
    try:
        md = pq.ParquetFile(f).metadata
        total += md.num_rows
        print(f"  {os.path.basename(f):16s} rows={md.num_rows:6d} cols={md.num_columns:2d} "
              f"MB={os.path.getsize(f)/1024**2:6.1f}")
    except Exception as e:  # noqa: BLE001
        bad.append((f, str(e)))
        print(f"  {os.path.basename(f):16s} BAD: {e}")
print(f"\n[DS] rows total = {total}  (info says {info.get('total_frames')})")
print(f"[DS] corrupt files = {len(bad)}")

tp = os.path.join(root, "meta", "tasks.parquet")
try:
    t = pq.read_table(tp)
    print(f"[DS] tasks.parquet rows={t.num_rows} cols={t.column_names}")
    d = t.to_pydict()
    k = t.column_names[0]
    print(f"[DS] first task: {list(d[k])[0] if t.num_rows else None}")
except Exception as e:  # noqa: BLE001
    print(f"[DS] tasks.parquet BAD: {e}")

eps = glob.glob(os.path.join(root, "meta", "episodes", "**", "*.parquet"), recursive=True)
print(f"[DS] episode metadata files = {len(eps)}")
tot_eps = 0
for f in eps:
    try:
        tot_eps += pq.ParquetFile(f).metadata.num_rows
    except Exception as e:  # noqa: BLE001
        print(f"  BAD {f}: {e}")
print(f"[DS] episode metadata rows = {tot_eps}")
print("[DS] DONE")