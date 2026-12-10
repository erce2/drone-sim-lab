"""probe_lib.py -- 冻结模型上的探针工具库（最小可用版）

用途
----
在**不训练模型**的前提下，回答三个问题：

  1. 读出型：这个量在某一层的特征里**线性可解码**吗？  -> ridge_probe()
  2. 介入型：模型**真的在用**这个输入吗？                -> counterfactual_delta()
  3. 数据型：标签自己有没有打架 / 有没有捷径？           -> label_consistency(), shortcut_r2()

设计原则
--------
* 只依赖 numpy（hook() 里才用到 torch）
* 每个读数都必须带**对照**：打乱目标（shuffled control）+ 留出集
* 输出统一是 dict，便于写进日志/表格

最小用法
--------
    from probe_lib import ridge_probe, counterfactual_delta, label_consistency

    # 1) 读出型：X 是某层特征 (n,d)，Y 是要预测的量 (n,) 或 (n,k)
    r = ridge_probe(X, Y)
    print(r["r2_test"], r["r2_shuffled"])      # 前者要远高于后者才有意义

    # 2) 介入型：只改一个输入通道，看输出变化
    d = counterfactual_delta(policy_fn, inputs, mutate=swap_instruction)
    print(d["mean_abs_delta"], d["frac_gt_0.05"])

    # 3) 数据型：指令文本与 one-hot 是否一致
    c = label_consistency(texts, onehot_idx, ["red", "green", "blue"])
    print(c["mismatch_rate"])

命令行
------
    python probe_lib.py selftest
    python probe_lib.py ridge    --x X.npy --y Y.npy [--json]
    python probe_lib.py shortcut --state S.npy --action A.npy
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

# --------------------------------------------------------------------------
# 通用统计
# --------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.96):
    """二项比例的 Wilson 置信区间（百分点）。"""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d * 100, (c + h) / d * 100)


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """整体 R²（多输出时按所有元素统一算）。"""
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean(axis=0, keepdims=True)) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float):
    """带截距、特征标准化的岭回归闭式解。返回 (mu, sd, W, b)。"""
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-8
    Xs = (X - mu) / sd
    A = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
    W = np.linalg.solve(A, Xs.T @ Y)
    b = Y.mean(axis=0, keepdims=True)
    return mu, sd, W, b


def _predict(mu, sd, W, b, X):
    return ((X - mu) / sd) @ W + b


# --------------------------------------------------------------------------
# 1) 读出型探针
# --------------------------------------------------------------------------


def ridge_probe(X, Y, lam: float = 1e-3, test_frac: float = 0.2,
                seed: int = 0, n_shuffle: int = 3) -> dict:
    """线性读出探针：特征 X 能否线性预测 Y？

    X : (n, d) 冻结层特征
    Y : (n,) 或 (n, k) 目标

    返回 dict：
      r2_train / r2_test    训练集与留出集 R²
      r2_shuffled           打乱行后重训的留出集 R²（**对照**）
      gap                   r2_test - r2_shuffled（越大越说明真信息）
      n, d, n_test
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    n = len(X)
    if n != len(Y):
        raise ValueError(f"X/Y 行数不一致: {n} vs {len(Y)}")
    if n < 10:
        raise ValueError("样本太少（<10）")

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_test = max(1, int(round(n * test_frac)))
    te, tr = idx[:n_test], idx[n_test:]

    mu, sd, W, b = _fit_ridge(X[tr], Y[tr], lam)
    r2_train = _r2(Y[tr], _predict(mu, sd, W, b, X[tr]))
    r2_test = _r2(Y[te], _predict(mu, sd, W, b, X[te]))

    shuf = []
    for s in range(n_shuffle):
        perm = np.random.default_rng(seed + 100 + s).permutation(len(tr))
        _, _, Ws, bs = _fit_ridge(X[tr], Y[tr][perm], lam)
        shuf.append(_r2(Y[te], _predict(mu, sd, Ws, bs, X[te])))
    r2_sh = float(np.mean(shuf))

    return {
        "n": int(n), "d": int(X.shape[1]), "n_test": int(n_test),
        "r2_train": float(r2_train), "r2_test": float(r2_test),
        "r2_shuffled": r2_sh, "gap": float(r2_test - r2_sh),
    }


def shortcut_r2(state, action, lam: float = 1e-3, seed: int = 0) -> dict:
    """捷径探针：仅用「自身状态」能解释多少「动作」？

    这是本项目发现 0.927 那条捷径的同一算法：
      R² 高 -> 模型可以学成"状态反馈控制器"，不读图像/指令
    判据：R² > 0.5 报警；< 0.3 可接受（本项目打乱后 0.207）
    """
    r = ridge_probe(state, action, lam=lam, seed=seed)
    r["verdict"] = "SHORTCUT" if r["r2_test"] > 0.5 else ("ok" if r["r2_test"] < 0.3 else "warn")
    return r


# --------------------------------------------------------------------------
# 2) 介入型探针
# --------------------------------------------------------------------------


def counterfactual_delta(policy_fn, inputs, mutate, reduce: str = "max",
                         thr: float = 0.05, n: int | None = None) -> dict:
    """只改一个输入通道，测输出变化量。

    policy_fn(x) -> np.ndarray   # 单条样本，返回动作向量
    inputs       -> 可迭代的样本列表
    mutate(x)    -> x'           # 只改一个通道的副本

    返回 mean/p50/p90 of |Δ|，以及超过 thr 的样本比例。
    判据：若所有通道的 Δ 都 < 0.01 -> 该通道完全没进模型；若某个通道远小于其他 -> 该通道被忽略。
    """
    vals = []
    xs = list(inputs)
    if n:
        xs = xs[:n]
    for x in xs:
        base = np.asarray(policy_fn(x), dtype=np.float64)
        alt = np.asarray(policy_fn(mutate(x)), dtype=np.float64)
        d = np.abs(alt - base)
        vals.append(float(d.max() if reduce == "max" else d.mean()))
    v = np.asarray(vals, dtype=np.float64) if vals else np.zeros(1)
    out = {
        "n": int(len(vals)),
        "mean_abs_delta": float(v.mean()),
        "p50": float(np.percentile(v, 50)),
        "p90": float(np.percentile(v, 90)),
    }
    out[f"frac_gt_{thr}"] = float((v > thr).mean())
    return out


# --------------------------------------------------------------------------
# 3) 数据型探针
# --------------------------------------------------------------------------


def label_consistency(texts, onehot_idx, categories) -> dict:
    """指令文本里提到的类别 vs 结构化标签是否一致。

    texts       : 可迭代的字符串
    onehot_idx  : 可迭代的整数（one-hot 的 argmax）
    categories  : 类别名列表，如 ["red","green","blue"]

    返回 mismatch_rate 与混淆矩阵。**要求 mismatch_rate == 0 才能开训**
    （本项目就是这里 65.7% 的矛盾让模型卡了一个月）
    """
    K = len(categories)
    M = np.zeros((K, K), dtype=int)
    bad = tot = 0
    for txt, idx in zip(texts, onehot_idx):
        t = str(txt).lower()
        ci = next((i for i, c in enumerate(categories) if c.lower() in t), -1)
        idx = int(idx)
        tot += 1
        if ci != idx:
            bad += 1
        if 0 <= ci < K and 0 <= idx < K:
            M[ci, idx] += 1
    lo, hi = wilson(bad, max(tot, 1))
    return {
        "n": int(tot), "mismatch": int(bad),
        "mismatch_rate": float(bad / max(tot, 1)),
        "mismatch_rate_ci": [float(lo), float(hi)],
        "confusion_text_x_label": M.tolist(),
        "verdict": "PASS" if bad == 0 else "FAIL",
    }


def duplicate_rate(feature_hashes) -> dict:
    """连续帧是否重复（相机没刷新的经典症状）。传入每帧的哈希/字节。"""
    h = list(feature_hashes)
    dup = sum(1 for a, b in zip(h, h[1:]) if a == b)
    n = max(len(h) - 1, 1)
    return {"pairs": int(n), "identical": int(dup),
            "rate": float(dup / n), "verdict": "PASS" if dup == 0 else "FAIL"}


# --------------------------------------------------------------------------
# 4) 特征抓取（唯一需要 torch 的部分）
# --------------------------------------------------------------------------


def hook(module):
    """上下文管理器：在前向时把该 module 的 output 抓进 dict。

        with hook(model.vision_model) as store:
            model(batch)
        feats = store["out"]

    不需要改模型代码，也不需要 forward hook 的样板。
    """
    import contextlib
    import torch  # noqa: F401

    @contextlib.contextmanager
    def _cm():
        store: dict = {}

        def _fn(_m, _i, out):
            store["out"] = out

        h = module.register_forward_hook(_fn)
        try:
            yield store
        finally:
            h.remove()

    return _cm()


# --------------------------------------------------------------------------
# 自检
# --------------------------------------------------------------------------


def selftest() -> None:
    rng = np.random.default_rng(0)
    n, d = 400, 32

    # 有信号：Y 是 X 的线性函数
    X = rng.normal(size=(n, d))
    Wt = rng.normal(size=(d, 1))
    Y = X @ Wt + 0.3 * rng.normal(size=(n, 1))
    r = ridge_probe(X, Y)
    print("[selftest] 有信号 :", json.dumps({k: round(v, 3) for k, v in r.items()}))

    # 无信号：Y 与 X 无关
    Yn = rng.normal(size=(n, 1))
    rn = ridge_probe(X, Yn)
    print("[selftest] 无信号 :", json.dumps({k: round(v, 3) for k, v in rn.items()}))

    assert r["r2_test"] > 0.5 and r["gap"] > 0.3, "有信号时探针应当高"
    assert rn["r2_test"] < 0.1, "无信号时探针应当接近 0"
    assert abs(rn["gap"]) < 0.3, "无信号时 gap 应当小"

    # 介入型
    def pol(x):
        return np.array([x["lat"] * 2.0, x["up"]])

    xs = [{"lat": float(i), "up": 0.0} for i in range(10)]
    d_lat = counterfactual_delta(pol, xs, lambda x: {**x, "lat": x["lat"] + 1})
    d_up = counterfactual_delta(pol, xs, lambda x: {**x, "up": x["up"] + 1})
    print("[selftest] 改 lat :", {k: round(v, 3) for k, v in d_lat.items()})
    print("[selftest] 改 up  :", {k: round(v, 3) for k, v in d_up.items()})
    assert d_lat["mean_abs_delta"] > d_up["mean_abs_delta"], "lat 通道对动作影响更大"

    # 标签一致性
    c = label_consistency(["fly through the red gate", "fly through the blue gate"],
                          [0, 0], ["red", "green", "blue"])
    print("[selftest] 标签一致:", {k: c[k] for k in ("n", "mismatch", "verdict")})
    assert c["mismatch"] == 1 and c["verdict"] == "FAIL"

    # 重复帧
    dd = duplicate_rate(["a", "a", "b"])
    print("[selftest] 重复帧 :", dd)
    assert dd["identical"] == 1

    print("[selftest] ALL PASS")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="冻结模型探针工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="用合成数据自检")

    p1 = sub.add_parser("ridge", help="读出型探针：X -> Y 的线性可解码性")
    p1.add_argument("--x", required=True, help="特征 .npy (n,d)")
    p1.add_argument("--y", required=True, help="目标 .npy (n,) 或 (n,k)")
    p1.add_argument("--lam", type=float, default=1e-3)
    p1.add_argument("--test_frac", type=float, default=0.2)
    p1.add_argument("--json", action="store_true")

    p2 = sub.add_parser("shortcut", help="捷径探针：状态 -> 动作的 R²")
    p2.add_argument("--state", required=True)
    p2.add_argument("--action", required=True)
    p2.add_argument("--json", action="store_true")

    args = ap.parse_args()

    if args.cmd == "selftest":
        selftest()
        return

    if args.cmd == "ridge":
        r = ridge_probe(np.load(args.x), np.load(args.y), lam=args.lam,
                        test_frac=args.test_frac)
        if args.json:
            print(json.dumps(r, ensure_ascii=False, indent=1))
        else:
            print(f"[probe] n={r['n']} d={r['d']} n_test={r['n_test']}")
            print(f"[probe] R2 train={r['r2_train']:+.3f}  test={r['r2_test']:+.3f}  "
                  f"shuffled={r['r2_shuffled']:+.3f}  gap={r['gap']:+.3f}")
            print(f"[probe] 判读: gap>0.3 -> 信息线性可读；gap<0.1 -> 读不出来")
        return

    if args.cmd == "shortcut":
        r = shortcut_r2(np.load(args.state), np.load(args.action))
        if args.json:
            print(json.dumps(r, ensure_ascii=False, indent=1))
        else:
            print(f"[probe] R2(状态->动作) test={r['r2_test']:+.3f} "
                  f"shuffled={r['r2_shuffled']:+.3f}  -> {r['verdict']}")
            print("[probe] 判读: >0.5 报警（模型可以只靠自身状态），<0.3 可接受")
        return


if __name__ == "__main__":
    main()