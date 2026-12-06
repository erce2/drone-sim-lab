"""闸门：把门周围裁切放大后再探针，看 MAE 能降到多少。

原理：若瓶颈是"每度像素数"，则裁切放大（等效窄视场）应显著降低 MAE；
      若 MAE 几乎不动，说明瓶颈在冻结特征本身，改分辨率/视场也难有收益。

做法：用真值方位角/仰角算出目标门在 128 图里的像素坐标，裁 48x48 窗口，
      放大到 128x128，再过同一个冻结视觉塔，重训同一套岭回归，比较分层 MAE。
"""
from __future__ import annotations

import numpy as np

P = r"C:\work\drone_lab\out\probe_c.npz"     # 有 images / bearing_deg / rel / target
CROP = 48
HALF_FOV = 41.1                              # 128px 相机水平半视场（度）


def r2(y, yhat):
    return float(1 - ((y - yhat) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9))


def ridge_predict(Xtr, ytr, Xte, alpha=30.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A1 = np.concatenate([(Xtr - mu) / sd, np.ones((len(Xtr), 1), np.float32)], 1)
    B1 = np.concatenate([(Xte - mu) / sd, np.ones((len(Xte), 1), np.float32)], 1)
    w = np.linalg.solve(A1.T @ A1 + alpha * np.eye(A1.shape[1]), A1.T @ ytr)
    return B1 @ w


def main():
    import torch
    from PIL import Image
    from transformers import AutoProcessor, SmolVLMForConditionalGeneration

    z = np.load(P)
    I = z["images"]
    B = z["bearing_deg"].astype(np.float32)
    R = z["rel"]
    TG = z["target"].astype(np.int64)
    elev = np.degrees(np.arctan2(R[:, 2], -R[:, 0])).astype(np.float32)
    keep = (np.abs(B) < 35.0) & (R[:, 0] < -0.5)
    I, B, TG, elev = I[keep], B[keep], TG[keep], elev[keep]
    print(f"[Z] 帧数={len(I)}  |bearing| p50={np.percentile(np.abs(B),50):.1f} "
          f"p90={np.percentile(np.abs(B),90):.1f}")

    # 目标门在画面里的像素坐标（针孔模型）
    f_px = 64.0 / np.tan(np.radians(HALF_FOV))
    u = 64.0 + f_px * np.tan(np.radians(B))
    v = 64.0 + f_px * np.tan(np.radians(elev))
    print(f"[Z] 焦距={f_px:.1f}px  门心 u 范围=[{u.min():.0f},{u.max():.0f}] "
          f"v 范围=[{v.min():.0f},{v.max():.0f}]")

    crops = np.zeros((len(I), 128, 128, 3), np.uint8)
    inside = 0
    for i, (img, uu, vv) in enumerate(zip(I, u, v)):
        x0 = int(round(uu - CROP / 2)); y0 = int(round(vv - CROP / 2))
        x0 = max(0, min(x0, 128 - CROP)); y0 = max(0, min(y0, 128 - CROP))
        if 0 <= uu < 128 and 0 <= vv < 128:
            inside += 1
        crop = img[y0:y0 + CROP, x0:x0 + CROP]
        crops[i] = np.asarray(Image.fromarray(crop).resize((128, 128), Image.BICUBIC))
    print(f"[Z] 门心落在画面内 {inside}/{len(I)}；裁切 {CROP}x{CROP} 放大到 128")

    proc = AutoProcessor.from_pretrained(r"C:\work\drone_lab\smolvlm2_cfg", local_files_only=True)
    model = SmolVLMForConditionalGeneration.from_pretrained(
        r"C:\work\drone_lab\smolvlm2_cfg", local_files_only=True, torch_dtype=torch.bfloat16
    ).to("cuda").eval()
    vision = model.model.vision_model

    def feats(images, tag):
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), 8):
                imgs = [Image.fromarray(a) for a in images[i:i + 8]]
                pv = proc.image_processor(images=imgs, return_tensors="pt")["pixel_values"]
                n, f, c, h, w = pv.shape
                pv = pv.reshape(n * f, c, h, w).to("cuda")
                if pv.dtype != torch.bfloat16:
                    pv = pv.to(torch.bfloat16)
                hs = vision(pixel_values=pv).last_hidden_state.float().mean(1).cpu().numpy()
                per = hs.shape[0] // len(imgs)
                out.append(hs.reshape(len(imgs), per, -1).mean(1))
                if (i // 8) % 20 == 0:
                    print(f"[Z]   {tag} {min(i+8, len(images))}/{len(images)}")
        return np.concatenate(out, 0)

    OneHot = np.eye(3, dtype=np.float32)[TG]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(I))
    ntr = int(0.75 * len(I))
    tr, te = idx[:ntr], idx[ntr:]

    for tag, imgs in [("原图 128", I), ("裁切放大", crops)]:
        F = feats(imgs, tag)
        X = np.concatenate([F, OneHot], 1)
        pred = ridge_predict(X[tr], B[tr], X[te])
        err = np.abs(pred - B[te])
        ab = np.abs(B[te])
        line = f"[Z] {tag:10s} 总体 MAE={err.mean():5.2f}  R2={r2(B[te], pred):+.3f} | 分层:"
        for lo, hi in [(0, 10), (10, 20), (20, 35)]:
            m = (ab >= lo) & (ab < hi)
            line += f"  {lo}-{hi}deg={err[m].mean():5.2f}(n={int(m.sum())})" if m.sum() >= 5 else ""
        print(line)
    print("[Z] DONE")


if __name__ == "__main__":
    main()