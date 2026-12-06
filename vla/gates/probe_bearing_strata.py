"""闸门：视觉方位估计误差是否随偏移角增大而恶化？

若是 -> 大偏移动不了是因为"门在画面边缘时看不清"，属于视觉精度/几何问题（B/D/F）
若否 -> 大偏移失败不是视觉精度问题，而是别的东西（覆盖/符号/耦合）

数据：out/vit_feats.npz（冻结视觉塔特征 + 真值方位角/仰角，1524 帧示范态）
方法：按 |bearing| 分层重训/评估岭回归，报每层 MAE 与 R2。
"""
from __future__ import annotations

import numpy as np

P = r"C:\work\drone_lab\out\vit_feats.npz"


def r2(y, yhat):
    return float(1 - ((y - yhat) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9))


def ridge(Xtr, ytr, Xte, alpha=30.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = (Xtr - mu) / sd
    B = (Xte - mu) / sd
    A1 = np.concatenate([A, np.ones((len(A), 1), np.float32)], 1)
    B1 = np.concatenate([B, np.ones((len(B), 1), np.float32)], 1)
    w = np.linalg.solve(A1.T @ A1 + alpha * np.eye(A1.shape[1]), A1.T @ ytr)
    return B1 @ w


def main():
    z = np.load(P)
    F = z["F"].astype(np.float32)
    B = z["B"].astype(np.float32)
    E = z["elev"].astype(np.float32)
    TG = z["TG"]
    print(f"[G] 帧数={len(F)}  |bearing| 分布: "
          f"p50={np.percentile(np.abs(B),50):.1f} p90={np.percentile(np.abs(B),90):.1f} "
          f"max={np.abs(B).max():.1f} deg")

    OneHot = np.eye(3, dtype=np.float32)[TG]
    X = np.concatenate([F, OneHot], 1)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(F))
    ntr = int(0.75 * len(F))
    tr, te = idx[:ntr], idx[ntr:]
    w = None
    # 用全样本训练一个统一模型，再按 |bearing| 分层评估（保证各层用的是同一模型）
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    A1 = np.concatenate([(X[tr] - mu) / sd, np.ones((len(tr), 1), np.float32)], 1)
    w = np.linalg.solve(A1.T @ A1 + 30.0 * np.eye(A1.shape[1]), A1.T @ B[tr])
    pred = np.concatenate([(X[te] - mu) / sd, np.ones((len(te), 1), np.float32)], 1) @ w
    err = pred - B[te]
    ab = np.abs(B[te])

    print("\n[G] 统一模型按 |bearing| 分层（留出集 n=%d）:" % len(te))
    print("[G]  |bearing| 区间 |   n |  MAE  |  signed bias |  该处穿门需要的精度")
    for lo, hi, need in [(0, 5, "~40 deg(很宽)"), (5, 10, "~12 deg"), (10, 15, "~11 deg"),
                         (15, 20, "~9 deg"), (20, 30, "~7 deg")]:
        m = (ab >= lo) & (ab < hi)
        if m.sum() < 8:
            continue
        print(f"[G]  {lo:2d}-{hi:2d} deg    | {int(m.sum()):3d} | {np.abs(err[m]).mean():5.2f} | "
              f"{err[m].mean():+11.2f} | {need}")

    # 误差 vs |bearing| 的相关
    c = np.corrcoef(ab, np.abs(err))[0, 1]
    print(f"\n[G] corr(|bearing|, |error|) = {c:+.3f}")
    # 用线性和二次拟合看趋势
    for deg, tag in [(1, "线性"), (2, "二次")]:
        co = np.polyfit(ab, np.abs(err), deg)
        fit = np.polyval(co, ab)
        ss = 1 - ((np.abs(err) - fit) ** 2).sum() / max(((np.abs(err) - np.abs(err).mean()) ** 2).sum(), 1e-9)
        # 在 5deg 与 25deg 处的预测误差
        e5 = np.polyval(co, 5.0)
        e25 = np.polyval(co, 25.0)
        print(f"[G] {tag}拟合: R2={ss:+.3f}  MAE@5deg={e5:.2f}  MAE@25deg={e25:.2f}  "
              f"（放大 {e25/max(e5,1e-6):.2f} 倍）")

    # 升高角同理
    w2 = np.linalg.solve(A1.T @ A1 + 30.0 * np.eye(A1.shape[1]), A1.T @ E[tr])
    pe = np.concatenate([(X[te] - mu) / sd, np.ones((len(te), 1), np.float32)], 1) @ w2
    ee = np.abs(pe - E[te])
    ae = np.abs(E[te])
    print("\n[G] 仰角：按 |elev| 分层")
    for lo, hi in [(0, 5), (5, 10), (10, 15), (15, 30)]:
        m = (ae >= lo) & (ae < hi)
        if m.sum() < 8:
            continue
        print(f"[G]  {lo:2d}-{hi:2d} deg | n={int(m.sum()):3d} | MAE={ee[m].mean():5.2f} | "
              f"bias={ (pe - E[te])[m].mean():+6.2f}")
    print("[G] DONE")


if __name__ == "__main__":
    main()