# 无人机 VLA 穿门实验

> 在 Isaac Lab / Isaac Sim 里让无人机听懂「穿过红色/绿色/蓝色的门」并自主飞过去。
> 仓库分两条**独立**的实验线，各自有 README 与代码，不要混读。

---

## 两条实验线

| | **实验一：PPO 穿门（不含 VLA）** | **实验二：语言条件 VLA 穿门** |
|---|---|---|
| 目的 | 跑通 Isaac Lab 训练链路、标定环境 | 让预训练 VLA 按语言指令选门 |
| 方法 | rsl_rl PPO，特权观测直接输出速度指令 | SmolVLA 0.45B 微调（冻结视觉塔与语言层，只训动作专家 ~98M） |
| 输入 | 15 维特权状态（含三扇门位姿） | 128×128 FPV + 12 维状态（含目标色 one-hot）+ 文本指令 |
| 目录 | [`labs/`](labs/) | [`vla/`](vla/) |
| 结果 | 成功率 **100%**（821 回合、0 坠机） | **94.5%**（200 回合、0 坠机/timeout） |

实验一的专家策略是实验二的数据来源：**专家飞 → 采 5000 回合 → LeRobot → 微调 SmolVLA**。

---

## 实验二的最终结果（v7 共面门场景）

| 指标 | 值 |
|---|---|
| **成功率** | **94.5%**（189/200，95% CI [90.4, 97.0]） |
| 选门正确率 | 95.0% |
| 选对后穿门率 | **99.5%**（说明执行已不是瓶颈） |
| 分色成功率 | 红 93.0% / 绿 96.6% / 蓝 95.8% |
| 坠机 / 超时 | 0 / 0 |

对照：PPO 专家 100%；不用学习的经典视觉伺服（颜色阈值 + 比例控制）在同一张 128×128 图上也是 100%。

**走到这个数字的过程本身就是结论**：

```
v7 数据带 bug        12.5%
  ↓ 修指令标签 + 去状态捷径
v7 修复后 15k         63.0%
  ↓ 继续训练
v7 修复后 30k         92.5%
v7 修复后 45k         94.5%   ← 最终
```

v6（旧场景、旧数据）停在 45.0%，卡了一个月。回头看，**那一个月的瓶颈不是模型能力，是两条数据 bug**：
训练集里 65.7% 的样本「指令文本的颜色」和「状态 one-hot 的颜色」互相矛盾（v6 数据集同样有 65.8%），
以及光靠自身速度就能预测 93% 的横移动作的状态捷径。细节见 [`docs/04-bugs-and-lessons.md`](docs/04-bugs-and-lessons.md)。

---

## 目录

```
docs/          五份主线文档（含本 README）
  01-system-and-task.md        任务定义、v7 场景设计、数据管线、模型配置
  02-experiments-and-results.md  全版本实验记录与结果表（v3 → v7）
  03-probes-and-protocol.md    诊断探针库、评测协议、统计纪律、数据门禁
  04-bugs-and-lessons.md       12 个 bug 复盘与可复用的方法论

labs/          实验一：PPO 穿门（Isaac Lab 入门 lab + racing）
  drone_racing/  环境与 PPO 配置
  scripts        训练 / 评测 / 出图（顶层 .py）
  docs/          Isaac Lab 教学系列 01-05
  README.md

vla/           实验二：VLA 穿门
  README.md      代码结构与复现命令
  env/           任务环境（v7：三扇门共面）
  data/          专家采集 + LeRobot 转换
  eval/          配对评测、经典伺服上界、三分读
  probes/        诊断探针（视觉塔、状态捷径、指令一致性…）
  gates/         训练前门禁（内环、数据一致性）

reference/     Isaac Lab 官方源码（对照用）
figures/       图表与演示视频
```

---

## 五份文档怎么读

| 文档 | 回答什么问题 |
|---|---|
| 本 README | 这是什么项目、做到多少、为什么卡过一个月 |
| [01-system-and-task](docs/01-system-and-task.md) | 环境怎么搭、为什么 v7 要改成共面门、数据怎么采、模型怎么配 |
| [02-experiments-and-results](docs/02-experiments-and-results.md) | 每个版本试了什么、结果多少、哪些被数据排除 |
| [03-probes-and-protocol](docs/03-probes-and-protocol.md) | 怎么判断"是模型不行还是数据不行"、怎么保证读数可信 |
| [04-bugs-and-lessons](docs/04-bugs-and-lessons.md) | 犯了哪些错、每个错的判据是什么、重做会怎么排 |

---

## 环境

| 项 | 值 |
|---|---|
| 仿真 | Isaac Lab 2.3.0 + Isaac Sim 5.1 |
| 机器 | Windows Server 2022，RTX 4090 24GB，16 核 / 64GB |
| 训练 | SmolVLA 0.45B（可训 99.9M），chunk 10 / n_action 5 / bs 16 |
| 数据 | 5000 成功回合 / 140,544 帧 / LeRobot v3 |

两个必踩的坑：

1. **kit 跑在 Session 0**，不加 `--headless` 渲染器会刷 `backbuffers are not initialized` 并慢 10 倍；
2. **改工作区的 env 不等于改被 import 的 env**，真正生效的是
   `C:\IsaacLab\source\isaaclab_tasks\isaaclab_tasks\direct\drone_gate_vla\`，见 `vla/deploy_s1.ps1`。

---

<div align="right">2026-12-10</div>