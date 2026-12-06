"""Phase 0-1/0-2：反事实 Jacobian + 状态捷径量化。

问题：闭环里 a1 为什么等于"漂移方向"（正反馈）？
  若 d(a1)/d(v_y) > 0 且幅值大 -> 状态捷径（反阻尼）成立 -> 首投用状态通道扰动
  若两项都接近 0 -> 动作头整体塌到条件均值 -> 先查训练/采样，而不是投任何一条路

同时给图像平移的敏感度做对照（同一批帧）。
"""
from __future__ import annotations

import random

import numpy as np
import torch

CK = r"C:\work\drone_lab\ckpt\smolvla_v6\checkpoints\025000\pretrained_model"
DS = r"C:\work\drone_lab\datasets\drone_gate_v6"


def r2(y, yhat):
    return float(1 - ((y - yhat) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9))


def main():
    import glob
    import os

    import pyarrow.parquet as pq
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import PolicyProcessorPipeline

    # ---------- 0-2 捷径量化：只用 12 维状态线性预测 a1 / a2 ----------
    files = sorted(glob.glob(os.path.join(DS, "data", "**", "*.parquet"), recursive=True))
    S, A = [], []
    for f in files:
        t = pq.read_table(f, columns=["observation.state", "action"])
        S.append(np.asarray(t.column("observation.state").to_pylist(), dtype=np.float32))
        A.append(np.asarray(t.column("action").to_pylist(), dtype=np.float32))
    S = np.concatenate(S, 0)
    A = np.concatenate(A, 0)
    n = len(S)
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    tr, te = idx[: int(0.8 * n)], idx[int(0.8 * n):]

    def ridge_r2(X, y, alpha=1e-3):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Atr = (X[tr] - mu) / sd
        Ate = (X[te] - mu) / sd
        Atr = np.concatenate([Atr, np.ones((len(Atr), 1), dtype=np.float32)], 1)
        Ate = np.concatenate([Ate, np.ones((len(Ate), 1), dtype=np.float32)], 1)
        w = np.linalg.solve(Atr.T @ Atr + alpha * np.eye(Atr.shape[1]), Atr.T @ y[tr])
        return r2(y[te], Ate @ w)

    print(f"[P] 数据 frames={n}")
    print("[P] 只用 12 维状态线性预测（留出 20%）:")
    for d, nm in enumerate(["a0 前向", "a1 横向", "a2 垂直"]):
        if A[:, d].std() > 1e-6:
            print(f"[P]   {nm}: R2 = {ridge_r2(S, A[:, d]):+.3f}")
        else:
            print(f"[P]   {nm}: 标签恒定（std=0），跳过")
    print(f"[P] corr(v_y, a1) = {np.corrcoef(S[:, 1], A[:, 1])[0, 1]:+.3f}")
    print(f"[P] corr(roll_proxy=pg_y, a1) = {np.corrcoef(S[:, 7], A[:, 1])[0, 1]:+.3f}")
    print(f"[P] corr(w_x, a1) = {np.corrcoef(S[:, 3], A[:, 1])[0, 1]:+.3f}")

    # ---------- 0-1 反事实 Jacobian（模型层） ----------
    ds = LeRobotDataset(repo_id="local/drone_gate_v6", root=DS, revision="local")
    pol = SmolVLAPolicy.from_pretrained(CK).to("cuda").eval()
    pre = PolicyProcessorPipeline.from_pretrained(CK, config_filename="policy_preprocessor.json", local_files_only=True)
    post = PolicyProcessorPipeline.from_pretrained(CK, config_filename="policy_postprocessor.json", local_files_only=True)

    def run(st, img):
        b = pre({"observation.state": st, "observation.images.camera1": img, "task": TASK})
        with torch.inference_mode():
            c = pol.predict_action_chunk(b)
        return post({"action": c})["action"][0, 0].cpu().numpy()

    def shift(img, dx):
        if dx == 0:
            return img
        out = torch.empty_like(img)
        W = img.shape[-1]
        if dx > 0:
            out[..., :, dx:] = img[..., :, :W - dx]
            out[..., :, :dx] = img[..., :, :1].expand(-1, -1, dx)
        else:
            d = -dx
            out[..., :, :W - d] = img[..., :, d:]
            out[..., :, W - d:] = img[..., :, -1:].expand(-1, -1, d)
        return out

    global TASK
    random.seed(5)
    idxs = random.sample(range(len(ds)), 120)
    slopes_vy, d_vy, d_px = [], [], []
    for k in idxs:
        s = ds[k]
        img = s["observation.images.camera1"]
        if img.dtype != torch.float32:
            img = img.float() / 255.0
        if img.shape[-1] == 3:
            img = img.permute(2, 0, 1)
        st0 = s["observation.state"].float().clone()
        TASK = s["task"]

        a_base = run(st0, img)
        st_p = st0.clone(); st_p[1] += 0.5
        st_m = st0.clone(); st_m[1] -= 0.5
        a_p, a_m = run(st_p, img), run(st_m, img)
        d_vy.append(abs(a_p[1] - a_m[1]) / 1.0)
        slopes_vy.append((a_p[1] - a_m[1]) / 1.0)

        a_s = run(st0, shift(img, 24))
        d_px.append(abs(a_s[1] - a_base[1]))

    d_vy = np.array(d_vy)
    slopes = np.array(slopes_vy)
    d_px = np.array(d_px)
    print(f"\n[P] ===== 反事实 Jacobian（{len(idxs)} 帧）=====")
    print(f"[P] d(a1)/d(v_y)：均值 {slopes.mean():+.3f}  中位 {np.median(slopes):+.3f}  "
          f">0 的比例 {100*float((slopes > 0).mean()):.0f}%")
    print(f"[P] v_y 扰动 +-0.5 时 |delta a1| 均值 = {d_vy.mean():.3f}  (a1 自身 std = {A[:,1].std():.3f})")
    print(f"[P] 图像平移 +24px 时 |delta a1| 均值 = {d_px.mean():.3f}")
    print(f"[P] 判据: d(a1)/d(v_y)>0 且 |delta a1|>0.2 -> 状态捷径成立")
    print(f"[P]       两项都<0.03 -> 动作头塌到条件均值")
    print("[P] DONE")


if __name__ == "__main__":
    TASK = ""
    main()