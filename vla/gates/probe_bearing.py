"""对等探针（最终版）：冻结视觉塔特征 -> 回归目标门方位角。

要点（来自 _probe_prep 的实测）：
  - processor 把多张图当"视频"，返回 5 维；这里逐张处理，压成 4 维
  - 只传 pixel_values，不要传 patch_attention_mask（会 OOM）
  - processor 会把图放大到 512，视觉塔输出 (N, 1024, 768)
"""
from __future__ import annotations

import argparse

import numpy as np
import torch


def r2(y, yhat):
    return float(1 - ((y - yhat) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9))


def ridge(Xtr, ytr, Xte, alpha=30.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = (Xtr - mu) / sd
    B = (Xte - mu) / sd
    A1 = np.concatenate([A, np.ones((len(A), 1), dtype=np.float32)], 1)
    B1 = np.concatenate([B, np.ones((len(B), 1), dtype=np.float32)], 1)
    w = np.linalg.solve(A1.T @ A1 + alpha * np.eye(A1.shape[1]), A1.T @ ytr)
    return B1 @ w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=r"C:\work\drone_lab\out\probe_c.npz")
    ap.add_argument("--vlm", default=r"C:\work\drone_lab\smolvlm2_cfg")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    z = np.load(args.npz)
    I = z["images"]
    B = z["bearing_deg"].astype(np.float32)
    R = z["rel"]
    TG = z["target"].astype(np.int64)
    keep = (np.abs(B) < 35.0) & (R[:, 0] < -0.5)
    I, B, TG = I[keep], B[keep], TG[keep]
    elev = np.degrees(np.arctan2(R[keep, 2], -R[keep, 0])).astype(np.float32)
    print(f"[V] 样本={len(I)} bearing std={B.std():.2f}° 基线 MAE={np.abs(B - B.mean()).mean():.2f}°")

    from PIL import Image
    from transformers import AutoProcessor, SmolVLMForConditionalGeneration

    proc = AutoProcessor.from_pretrained(args.vlm, local_files_only=True)
    model = SmolVLMForConditionalGeneration.from_pretrained(
        args.vlm, local_files_only=True, torch_dtype=torch.bfloat16
    ).to("cuda").eval()
    vision = model.model.vision_model
    print(f"[V] 视觉塔: {type(vision).__name__}")

    feats = []
    with torch.inference_mode():
        for i in range(0, len(I), args.batch):
            imgs = [Image.fromarray(a) for a in I[i:i + args.batch]]
            inp = proc.image_processor(images=imgs, return_tensors="pt")
            pv = inp["pixel_values"]
            n, f, c, h, w = pv.shape
            pv = pv.reshape(n * f, c, h, w).to("cuda")
            if pv.dtype != torch.bfloat16:
                pv = pv.to(torch.bfloat16)
            out = vision(pixel_values=pv)
            hstate = (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]).float()
            hs = hstate.mean(1).cpu().numpy()                      # (tiles_total, 768)
            per_img = hs.shape[0] // len(imgs)
            hs = hs.reshape(len(imgs), per_img, hs.shape[-1]).mean(1)   # 每张图的 tile 均值
            feats.append(hs)
            if (i // args.batch) % 20 == 0:
                print(f"[V]   {min(i + args.batch, len(I))}/{len(I)}  tiles/图={per_img}  特征 {feats[-1].shape}")
    F = np.concatenate(feats, 0)
    print(f"[V] 特征矩阵 {F.shape}")

    rng = np.random.default_rng(0)
    idx = rng.permutation(len(F))
    ntr = int(0.75 * len(F))
    tr, te = idx[:ntr], idx[ntr:]
    OneHot = np.eye(3, dtype=np.float32)[TG]

    for tag, X, y in [
        ("视觉特征 -> 方位角", F, B),
        ("视觉特征+颜色 -> 方位角", np.concatenate([F, OneHot], 1), B),
        ("视觉特征 -> 仰角(对照)", F, elev),
    ]:
        yhat = ridge(X[tr], y[tr], X[te])
        print(f"[V] {tag:24s}: val R2={r2(y[te], yhat):+.3f}  MAE={np.abs(yhat - y[te]).mean():.2f}°")

    np.savez_compressed(r"C:\work\drone_lab\out\vit_feats.npz", F=F, B=B, elev=elev, TG=TG)
    print("[V] 特征已存 out/vit_feats.npz")
    print("[V] DONE")


if __name__ == "__main__":
    main()