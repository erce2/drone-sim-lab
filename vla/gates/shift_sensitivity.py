"""视觉敏感度复测（带参数版）：图像水平平移 -> 横向指令变化多少。

验收门：干预前是 0.050（平移 24px）。若新模型 >0.15 说明动作头开始读横向视觉了。
"""
from __future__ import annotations

import argparse
import random

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--ds", default=r"C:\work\drone_lab\datasets\drone_gate_v6")
ap.add_argument("--n", type=int, default=100)
args = ap.parse_args()

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.processor import PolicyProcessorPipeline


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


def main():
    ds = LeRobotDataset(repo_id="local/drone_gate_v6", root=args.ds, revision="local")
    pol = SmolVLAPolicy.from_pretrained(args.ckpt).to("cuda").eval()
    pre = PolicyProcessorPipeline.from_pretrained(args.ckpt, config_filename="policy_preprocessor.json", local_files_only=True)
    post = PolicyProcessorPipeline.from_pretrained(args.ckpt, config_filename="policy_postprocessor.json", local_files_only=True)

    random.seed(5)
    idxs = random.sample(range(len(ds)), args.n)
    d24, d8, base_std = [], [], []
    for k in idxs:
        s = ds[k]
        img = s["observation.images.camera1"]
        if img.dtype != torch.float32:
            img = img.float() / 255.0
        if img.shape[-1] == 3:
            img = img.permute(2, 0, 1)
        st = s["observation.state"].float()

        def run(im):
            b = pre({"observation.state": st, "observation.images.camera1": im, "task": s["task"]})
            with torch.inference_mode():
                c = pol.predict_action_chunk(b)
            return post({"action": c})["action"][0, 0].cpu().numpy()

        a0 = run(img)
        d24.append(abs(run(shift(img, 24))[1] - a0[1]))
        d8.append(abs(run(shift(img, 8))[1] - a0[1]))
        base_std.append(a0[1])

    print(f"[S] 帧数={len(idxs)}  横向指令 std={np.std(base_std):.3f}")
    print(f"[S] 平移 8px  -> |delta a1| = {np.mean(d8):.4f}")
    print(f"[S] 平移 24px -> |delta a1| = {np.mean(d24):.4f}   (干预前基线 = 0.050)")
    print(f"[S] 判据: >0.15  -> 动作头开始读横向视觉  ({'PASS' if np.mean(d24) > 0.15 else 'FAIL'})")
    print("[S] DONE")


if __name__ == "__main__":
    main()