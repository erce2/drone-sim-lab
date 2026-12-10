# 实验二 · 语言条件 VLA 穿门

> 目标：让预训练 VLA（SmolVLA 0.45B）听懂「穿过红色/绿色/蓝色的门」，
> 只靠 **128×128 机载 FPV + 12 维状态（含目标色 one-hot）+ 一句文本**，自主飞过指令指定的那扇门。

---

## 结果

| 指标 | 值 |
|---|---|
| **成功率** | **94.5%**（189/200，95% CI [90.4, 97.0]） |
| 选门正确率 | 95.0% |
| 选对后穿门率 | **99.5%** |
| 分色成功率 | 红 93.0% / 绿 96.6% / 蓝 95.8% |
| 坠机 / 超时 | 0 / 0 |

对照：PPO 专家（特权观测）100%；不用学习的经典视觉伺服（颜色阈值 + 比例控制）在同一张图上也是 **100%**。

### 走到这个数字的过程

```
数据带两个 bug         12.5%
  ↓ 修指令标签 + 去状态捷径
修复后 15k              63.0%
修复后 30k              92.5%
修复后 45k              94.5%
```

卡了整整一个月的 45%，根因不是模型能力，而是两条数据 bug：
**65.7% 的训练样本里「指令文本的颜色」和「状态 one-hot 的颜色」互相矛盾**
（采集脚本在环境自动重置之后才读指令），以及 **光靠自身速度就能预测 93% 的横移动作**的状态捷径。
详见 `../docs/04-bugs-and-lessons.md`。

---

## 结构

```
vla/
  env/drone_gate_vla_env.py     任务环境（v7：三扇门共面 + 门洞不相交 + 视场约束）
  data/
    collect_demos.py            专家采集（5000 成功回合）
    npz2lerobot.py              → LeRobot v3（含动作对齐与指令颜色修正）
  eval/
    eval_vla_ablate.py          主评测（配对协议 + 指令通道消融）
    eval_vla_servo.py           上界：经典视觉伺服（无学习）
    eval_vla_speed.py           速度/增益扫描
    _v7_three_way.py            三分读（穿对 / 穿错门 / 都没穿）
  probes/
    _probe_select_stage.py      换指令反事实探针
    _probe_cue_audit.py         闭环逐色线索精度
    _v7_vision_probe2.py        视觉塔颜色定位能力（含分辨率扫描）
    _v7_state_probe.py          状态块扰动（哪一路输入在被使用）
    _v7_marginal_check.py       "忽略指令"是不是近优解
    _v7_text_consistency_any.py 指令与 one-hot 一致性检查
  gates/
    innerloop_gate.py           内环门禁（采数据前必跑）
    make_novel_dataset.py       打乱线速度维（去状态捷径）
    _v7_dataset_gate.py         训练前数据门禁（两条硬规则）
    _v7_layout_check.py         场景布局采样验证
  docs/                         四份主线文档
  deploy_s1.ps1                 部署到 Isaac Lab 任务树（两跳 + 哈希校验）
```

---

## 最短复现路径

```bat
:: 0) 内环门禁（1 分钟，不过不准采数据）
python -u vla/gates/innerloop_gate.py --headless

:: 1) 采 5000 成功回合（16 envs，约 77 分钟）
python -u vla/data/collect_demos.py --headless --enable_cameras ^
  --checkpoint <expert.pt> --num_envs 16 --target_episodes 5000 --frame_stride 1

:: 2) 转 LeRobot（约 17 分钟）
python -u vla/data/npz2lerobot.py --src out/demos --root datasets/drone_gate_v7

:: 3) 去状态捷径（生成 nv 数据集）
python -u vla/gates/make_novel_dataset.py ^
  --src datasets/drone_gate_v7 --dst datasets/drone_gate_v7_nv

:: 4) 数据门禁（两条硬规则，都 PASS 才训练）
python -u vla/gates/_v7_dataset_gate.py --root datasets/drone_gate_v7_nv

:: 5) 微调（15k ≈ 1 小时；45k ≈ 3 小时）
python -m lerobot.scripts.lerobot_train --policy.path=./smolvla_base ^
  --policy.chunk_size=10 --policy.n_action_steps=5 ^
  --dataset.root=datasets/drone_gate_v7_nv --batch_size=16 --steps=45000

:: 6) 评测（200 回合配对，约 30 分钟）
python -u vla/eval/eval_vla_ablate.py --headless --enable_cameras ^
  --ckpt <ckpt> --arms base --episodes 200 --seed0 7000
```

---

## ⚠ 两个必须知道的部署坑

1. **改了工作区的 env 不等于改了被 import 的 env**。真正生效的是
   `C:\IsaacLab\source\isaaclab_tasks\isaaclab_tasks\direct\drone_gate_vla\`。
   用 `deploy_s1.ps1` 做两跳 + SHA256 校验，冒烟日志必须出现 `coplanar=True`。
2. **kit 跑在 Session 0**，不加 `--headless` 渲染器会刷
   `backbuffers are not initialized` 并把速度拖慢 10 倍。

---

## 文档

| 文档 | 内容 |
|---|---|
| [01-system-and-task.md](../docs/01-system-and-task.md) | 任务定义、v7 共面场景设计、数据管线、模型与训练配置 |
| [02-experiments-and-results.md](../docs/02-experiments-and-results.md) | 全版本结果表、消融、被数据排除的方向 |
| [03-probes-and-protocol.md](../docs/03-probes-and-protocol.md) | 诊断探针库、评测协议、统计纪律 |
| [04-bugs-and-lessons.md](../docs/04-bugs-and-lessons.md) | 12 个 bug 复盘与可复用的方法论 |

---

<div align="right">2026-12-10</div>
