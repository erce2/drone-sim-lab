# 实验一 · PPO 穿门（不含 VLA）

> 这条线只做一件事：**用强化学习把"飞过门"这件事学会，并把它作为后面 VLA 实验的数据来源**。
> 输入是 15 维特权状态（含三扇门的位姿），输出是 4 维速度指令。**没有图像、没有语言。**

---

## 结果

| 项 | 值 |
|---|---|
| 成功率 | **100%**（821 回合评测，0 坠机） |
| 训练 | rsl_rl PPO，4096 envs，约 1 小时 |
| 输出 | 15 维状态 → 4 维速度指令（前向/横向/竖向/偏航） |

---

## 结构

```
labs/
  drone_racing/
    drone_racing_env.py        赛道环境（三扇门 + 门框可视化）
    agents/rsl_rl_ppo_cfg.py   PPO 配置
  eval_racing.py               评测
  play_racing.py               回放
  scripted_controller.py       脚本控制器（对照基线）
  lab1_smoke.py                环境冒烟
  lab3_debug.py                调试
  lab3_racing_smoke.py         赛道冒烟
  make_plots.py                出图
  docs/                        Isaac Lab 教学系列（01 概念 → 05 平台）
```

---

## 训练与评测

```bat
:: 环境：Isaac Lab 2.3.0 + Isaac Sim 5.1，RTX 4090 24GB，Windows Server 2022
:: 注意：kit 跑在 Session 0，必须加 --headless

python <isaaclab>/scripts/reinforcement_learning/rsl_rl/train.py ^
  --task Isaac-DroneRacing-Direct-v0 --headless --num_envs 4096 --max_iterations 1200

python -u labs/eval_racing.py --headless --checkpoint <model.pt>
```

---

## 为什么这条线放在前面

它承担了**环境标定**的职责。这条线跑通时踩过的坑（滚转反解符号、相机朝向约定、
动作-观测对齐、状态捷径）后来全部在 VLA 实验里复现，是 `../docs/04-bugs-and-lessons.md` 的主要来源。

给 VLA 实验留下的资产：

- 一个 100% 的专家策略（数据来源）；
- 一套内环门禁（`7 项恒定指令 × 25 步`），采数据前 1 分钟跑完；
- 一次"专家成功率高 ≠ 内环健康"的教训——专家横向指令均值只有 0.007，
  恰好绕开了滚转环的正反馈，把根因藏了整整两天。

---

## 教学文档

`docs/` 下是 Isaac Lab 的入门系列，和代码一一对应：

| 文档 | 内容 |
|---|---|
| 01-concepts.md | Isaac Lab 核心概念（env / scene / articulation / term） |
| 02-isaaclab-anatomy.md | DirectRLEnv 的解剖：`_setup_scene` / `_apply_action` / `_get_observations` 各在干什么 |
| 03-task-design.md | 赛道任务怎么设计（奖励塑形、终止条件） |
| 04-results.md | 训练结果与曲线 |
| 05-platforms.md | 平台/算力选型 |

---

<div align="right">2026-12-10</div>