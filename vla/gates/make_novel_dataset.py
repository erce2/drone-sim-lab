"""造「状态扰动」数据集：把 observation.state 的 3 维机体系线速度按行打乱。

目的：Phase 0 实测 d(a1)/d(v_y)=+1.09、状态线性 R2(a1)=0.944，说明动作头靠速度项就能
压低 loss，从不读图像。打乱这 3 维后：
  - 边缘分布不变（模型看不出哪行被动过，不会学到"模式切换"）
  - 状态与动作的对应关系被破坏 -> R2(a1) 应从 0.944 塌到 ~0.1（只剩姿态项）
  - 模型只能从图像取横向位置信息

保留不动：角速度(3-5)、投影重力(6-8)、颜色 one-hot(9-11) —— 这些是真实可用的状态。

验收门：打乱后 状态->a1 的 R2 必须 < 0.3，否则说明打乱无效。
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

VEL_DIMS = [0, 1, 2]


def r2(y, yhat):
    return float(1 - ((y - yhat) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9))


def ridge_r2(S, A, alpha=1e-3):
    n = len(S)
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    tr, te = idx[: int(0.8 * n)], idx[int(0.8 * n):]
    mu, sd = S[tr].mean(0), S[tr].std(0) + 1e-6
    Xtr = np.concatenate([(S[tr] - mu) / sd, np.ones((len(tr), 1), np.float32)], 1)
    Xte = np.concatenate([(S[te] - mu) / sd, np.ones((len(te), 1), np.float32)], 1)
    w = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1]), Xtr.T @ A[tr])
    return r2(A[te], Xte @ w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"C:\work\drone_lab\datasets\drone_gate_v6")
    ap.add_argument("--dst", default=r"C:\work\drone_lab\datasets\drone_gate_v6_nv")
    args = ap.parse_args()

    if os.path.exists(args.dst):
        print(f"[N] 删除已存在的 {args.dst}")
        shutil.rmtree(args.dst)
    print(f"[N] 拷贝数据集 {args.src} -> {args.dst}")
    shutil.copytree(args.src, args.dst)

    files = sorted(glob.glob(os.path.join(args.dst, "data", "**", "*.parquet"), recursive=True))
    print(f"[N] parquet 文件数={len(files)}")

    # 先把全部状态读进来
    tables, states, actions = [], [], []
    for f in files:
        t = pq.read_table(f)
        tables.append(t)
        states.append(np.asarray(t.column("observation.state").to_pylist(), dtype=np.float32))
        actions.append(np.asarray(t.column("action").to_pylist(), dtype=np.float32))
    S = np.concatenate(states, 0)
    A = np.concatenate(actions, 0)
    n = len(S)
    print(f"[N] 总帧数={n}  状态维度={S.shape[1]}")

    print(f"[N] 打乱前: R2(a0)={ridge_r2(S, A[:,0]):+.3f}  R2(a1)={ridge_r2(S, A[:,1]):+.3f}  "
          f"R2(a2)={ridge_r2(S, A[:,2]):+.3f}")
    print(f"[N] 打乱前: corr(v_y,a1)={np.corrcoef(S[:,1], A[:,1])[0,1]:+.3f}")

    rng = np.random.default_rng(7)
    perm = rng.permutation(n)
    Sn = S.copy()
    Sn[:, VEL_DIMS] = S[perm][:, VEL_DIMS]

    print(f"[N] 打乱后: R2(a0)={ridge_r2(Sn, A[:,0]):+.3f}  R2(a1)={ridge_r2(Sn, A[:,1]):+.3f}  "
          f"R2(a2)={ridge_r2(Sn, A[:,2]):+.3f}")
    print(f"[N] 打乱后: corr(v_y,a1)={np.corrcoef(Sn[:,1], A[:,1])[0,1]:+.3f}")
    print(f"[N] 边缘分布检查: 打乱前 v_y mean/std={S[:,1].mean():+.4f}/{S[:,1].std():.4f}  "
          f"打乱后={Sn[:,1].mean():+.4f}/{Sn[:,1].std():.4f}")

    # 写回（逐文件替换 observation.state 列）
    off = 0
    for f, t in zip(files, tables):
        m = t.num_rows
        idx = t.schema.get_field_index("observation.state")
        ftype = t.schema.field(idx).type          # 必须沿用原列类型（可能是 double）
        new_col = pa.array([[float(v) for v in row] for row in Sn[off:off + m]], type=ftype)
        t2 = t.set_column(idx, t.schema.field(idx), new_col)
        pq.write_table(t2, f)
        off += m
    print(f"[N] 已写回 {len(files)} 个文件，共 {off} 行")

    ok = ridge_r2(Sn, A[:, 1]) < 0.3
    print(f"[N] 验收: R2(a1) 打乱后 < 0.3 -> {'PASS' if ok else 'FAIL（打乱无效）'}")
    print("[N] DONE")


if __name__ == "__main__":
    main()