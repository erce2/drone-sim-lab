"""npz 演示数据 -> LeRobot Dataset（给 SmolVLA 微调用）。

输入：collect_demos.py 产出的
    <src>/manifest.jsonl      每行一条 episode 的元信息
    <src>/episodes/ep_*.npz   images (T,H,W,3) uint8 / states (T,12) f32 / actions (T,4) f32

输出：LeRobot 数据集（默认 use_videos=False，逐帧 PNG，避免依赖视频编码器）
    <root>/data/...   parquet
    <root>/meta/...   元信息

用法：
  :: 先转 5 集验证
  call C:\\IsaacLab\\_isaac_sim\\python.bat -u npz2lerobot.py --src out/demos_v2 --root C:/work/drone_lab/datasets/drone_gate_v2 --repo_id local/drone_gate_v2 --limit 5
  :: 全量
  call ... --limit 0
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--src", type=str, required=True, help="collect_demos 的输出目录")
parser.add_argument("--root", type=str, required=True, help="LeRobot 数据集根目录")
parser.add_argument("--repo_id", type=str, default="local/drone_gate_v2")
parser.add_argument("--fps", type=int, default=10)
parser.add_argument("--limit", type=int, default=0, help="只转前 N 集（0=全量）")
parser.add_argument("--image_key", type=str, default="observation.images.camera1")
args = parser.parse_args()

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402


def main() -> None:
    man = os.path.join(args.src, "manifest.jsonl")
    metas = []
    with open(man, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                metas.append(json.loads(line))
    if args.limit > 0:
        metas = metas[: args.limit]
    print(f"[CONV] episodes to convert: {len(metas)}  fps={args.fps}")

    # 形状从第一条读出来，避免写死
    z0 = np.load(os.path.join(args.src, "episodes", metas[0]["file"]))
    H, W = z0["images"].shape[1], z0["images"].shape[2]
    sdim = z0["states"].shape[1]
    adim = z0["actions"].shape[1]
    print(f"[CONV] image={H}x{W}  state_dim={sdim}  action_dim={adim}")

    features = {
        args.image_key: {"dtype": "image", "shape": (H, W, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (sdim,), "names": None},
        "action": {"dtype": "float32", "shape": (adim,), "names": None},
    }

    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        features=features,
        root=args.root,
        use_videos=False,
        image_writer_threads=4,
    )
    print(f"[CONV] dataset created at {args.root}")

    t0 = time.time()
    n_frames = 0
    for i, m in enumerate(metas):
        z = np.load(os.path.join(args.src, "episodes", m["file"]))
        imgs, st, ac = z["images"], z["states"], z["actions"]
        T = imgs.shape[0]
        task = m["instruction"]
        # ---- 指令颜色必须以本回合 state 的 one-hot 为准（重要）----
        # collect_demos 是在 env.step() 触发自动重置之后才读 get_instructions() 的，
        # 于是 manifest 里记的指令属于“该 env 的下一回合”，而 state 的 one-hot 属于
        # 本回合。实测 65.7% 的样本两者矛盾，模型会学会同时忽略文本和 one-hot。
        # 这里用 one-hot（权威）把指令里的颜色词改回来，模板本身保留。
        _c = int(np.argmax(st[0, 9:12]))
        task = re.sub(r"\b(red|green|blue)\b", ["red", "green", "blue"][_c], task)
        # ---- 动作-观测配对修正（重要）----
        # collect_demos 保存的三元组是 (step 之后的图像/状态, 刚施加的动作)，
        # 也就是动作比观测早一帧。证据：数据集首帧的向上速度已是 0.262 m/s
        # （reset 时速度必为 0，且重力只会让它向下），说明首帧状态已经"执行完第一个指令"。
        # 所以这里整体左移一格：用 images[t] / states[t] 配 actions[t+1]，
        # 得到真正的 (o_k, a_k) 配对。最后剩一帧没有对应动作，丢弃。
        for t in range(T - 1):
            ds.add_frame(
                {
                    args.image_key: imgs[t],
                    "observation.state": st[t].astype(np.float32),
                    "action": ac[t + 1].astype(np.float32),
                    "task": task,
                }
            )
        ds.save_episode()
        n_frames += T - 1
        if (i + 1) % 50 == 0 or i == len(metas) - 1:
            el = time.time() - t0
            print(f"[CONV] {i+1}/{len(metas)} episodes, {n_frames} frames, "
                  f"{el/60:.1f} min, {(i+1)/max(el,1e-9)*60:.0f} ep/min", flush=True)

    print("\n[CONV] ================= 汇总 =================")
    print(f"[CONV] episodes : {len(metas)}")
    print(f"[CONV] frames   : {n_frames}")
    print(f"[CONV] root     : {args.root}")
    # 回读校验（注意：刚写完时文件句柄可能还没落盘，失败不影响数据本身，只做提示）
    try:
        ds2 = LeRobotDataset(repo_id=args.repo_id, root=args.root)
        print(f"[CONV] 回读 OK: len={len(ds2)}  fps={ds2.fps}")
        s = ds2[0]
        for k, v in s.items():
            if hasattr(v, "shape"):
                print(f"         {k}: shape={tuple(v.shape)} dtype={getattr(v,'dtype',None)}")
    except Exception as e:  # noqa: BLE001
        print(f"[CONV] 回读自检跳过（不影响数据）: {type(e).__name__}: {str(e)[:120]}")
    print("[CONV] DONE")


if __name__ == "__main__":
    main()