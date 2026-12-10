"""S1 任务：语言条件的无人机穿门（DroneGateVLA）

与 S0 那个 racing 任务的差别
---------------------------
1. 三个门是**看得见的**（红/绿/蓝三色框），不再是纯数学平面；
2. 每个 episode **随机指定一个门为目标**，靠颜色区分 —— 这样语言才是必需信息，
   而不是装饰（如果永远按 x 顺序穿门，指令说什么都没用）；
3. 观测里带 **目标门颜色 one-hot**，供语言/视觉训练配对使用；
4. 训练时注入 **目标门位置延迟**（0~300 ms），模拟 VLA 推理延迟，
   保证后面做分层控制时低层专家不会因为"上层反应慢"而崩；
5. 预留两个任务变体：
   - `Isaac-DroneGateVLA-Direct-v0`      专家模式：15 维状态，无相机（训练快）
   - `Isaac-DroneGateVLAVision-Direct-v0` VLA 模式：12 维状态 + 机载 RGB（S2 用）

动作空间（与 racing / 官方 quadcopter 一致）
--------------------------------------------
a[0]   归一化总推力  thrust = thrust_to_weight * W * (a0+1)/2
a[1:4] 归一化三轴力矩 moment = moment_scale * a[1:4]（机体系）

观测（专家模式，15 维）
-----------------------
[0:3]  机体系线速度
[3:6]  机体系角速度
[6:9]  投影重力（机体坐标系下的重力方向，等价于姿态）
[9:12] 目标门相对机体的位置（可被延迟注入污染）
[12:15] 目标门颜色 one-hot

奖励（势能式进度整形，沿用 racing 里防 reward hacking 的写法）
------------------------------------------------------------
r = k*(d_{t-1} - d_t) + 穿门奖励 + 失败/坠机惩罚 + alive 惩罚 + 动作平滑惩罚
悬停时 d 不变 -> 进度奖励为 0，堵住"在门前悬停刷分"的漏洞。

实现上的三个健壮性约定（踩过坑，写在这里免得后面忘）
---------------------------------------------------
* 基类可能在 `__init__` 期间就调用一次 `_reset_idx`。所以缓冲区用 `_buffers_ready`
  标记守卫，未就绪时只做基类重置，不碰自定义状态。
* `_get_dones` / `_get_rewards` 的调用顺序可能变。事件只在 `_ensure_events()` 里算一次，
  两边谁先调都安全。
* 复位后的位置不要从 `self._robot.data` 读（仿真还没 step，值是旧的），
  直接用刚写进 sim 的 `default_state`。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms

from isaaclab_assets import CRAZYFLIE_CFG


def _look_at_quat(eye, target, up=(0.0, 0.0, 1.0)):
    """相机朝向四元数 (w,x,y,z)，ROS 约定：+X 视线方向、+Y 左、+Z 上。

    约定依据：本环境的 FPV 相机用 rot=(1,0,0,0)、convention="world"，单位四元数
    下相机看向父坐标系的 +X —— 所以是 ROS 约定，不是 OpenGL(-Z)。
    （第一版按 OpenGL 构造，结果相机对着穹顶：画面高饱和像素 0 个。）
    """
    ex, ey, ez = (float(v) for v in eye)
    tx, ty, tz = (float(v) for v in target)

    # 前向 f = target - eye
    fx, fy, fz = tx - ex, ty - ey, tz - ez
    n = math.sqrt(fx * fx + fy * fy + fz * fz) or 1.0
    fx, fy, fz = fx / n, fy / n, fz / n

    # 左向 l = up × f
    ux, uy, uz = (float(v) for v in up)
    lx = uy * fz - uz * fy
    ly = uz * fx - ux * fz
    lz = ux * fy - uy * fx
    n = math.sqrt(lx * lx + ly * ly + lz * lz)
    if n < 1e-8:  # 视线与 up 平行时退化，换参考轴
        ux, uy, uz = 0.0, 1.0, 0.0
        lx = uy * fz - uz * fy
        ly = uz * fx - ux * fz
        lz = ux * fy - uy * fx
        n = math.sqrt(lx * lx + ly * ly + lz * lz) or 1.0
    lx, ly, lz = lx / n, ly / n, lz / n

    # 上向 u = f × l
    px = fy * lz - fz * ly
    py = fz * lx - fx * lz
    pz = fx * ly - fy * lx

    # R 的列 = 相机三轴 (f, l, u) 在世界系
    m00, m01, m02 = fx, lx, px
    m10, m11, m12 = fy, ly, py
    m20, m21, m22 = fz, lz, pz

    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, qx = 0.25 * s, (m21 - m12) / s
        qy, qz = (m02 - m20) / s, (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w, qx = (m21 - m12) / s, 0.25 * s
        qy, qz = (m01 + m10) / s, (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w, qx = (m02 - m20) / s, (m01 + m10) / s
        qy, qz = 0.25 * s, (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w, qx = (m10 - m01) / s, (m02 + m20) / s
        qy, qz = (m12 + m21) / s, 0.25 * s
    return (w, qx, qy, qz)

# 可选依赖：可视化 / 相机。缺失时只降级，不阻塞训练。
try:
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

    _HAS_MARKERS = True
except Exception:  # noqa: BLE001
    VisualizationMarkers = None  # type: ignore
    VisualizationMarkersCfg = None  # type: ignore
    _HAS_MARKERS = False

try:
    from isaaclab.sensors import Camera, CameraCfg

    _HAS_CAMERA = True
except Exception:  # noqa: BLE001
    Camera = None  # type: ignore
    CameraCfg = None  # type: ignore
    _HAS_CAMERA = False


# 语言指令模板：同一个目标用多种说法，避免模型只记住一个句子
INSTRUCTION_TEMPLATES = [
    "Fly through the {c} gate.",
    "Go through the {c} gate.",
    "Pass the {c} gate.",
    "Head to the {c} gate.",
    "The goal is the {c} gate.",
]


def clamp_angle(x: torch.Tensor, lim: float = 0.8) -> torch.Tensor:
    """把角度误差限幅（避免大误差时力矩打满导致翻转）。"""
    return x.clamp(-lim, lim)


@configclass
class DroneGateVLAEnvCfg(DirectRLEnvCfg):
    """专家模式：15 维状态观测，无相机。"""

    # ---------------------------------------------------------------- 接口尺寸
    episode_length_s = 8.0
    decimation = 10  # 100 Hz 物理 / 10 = 10 Hz 决策（与 VLA 部署频率一致）
    action_space = 4
    observation_space = 15
    state_space = 0

    # ---------------------------------------------------------------- 物理
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 100,
        render_interval=2,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    # ---------------------------------------------------------------- 场景
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=8.0, replicate_physics=True, clone_in_fabric=True
    )

    # ---------------------------------------------------------------- 机器人
    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    thrust_to_weight = 1.9
    moment_scale = 0.01

    # ---------------------------------------------------------------- 控制接口
    # "thrust"   : 旧接口，策略直接输出 [归一化推力, 三轴力矩]（50Hz 高频控制）
    # "velocity" : 新接口，策略输出 4 维速度指令，由内环 PID 转成推力/力矩
    #              对齐 Jevol / CognitiveDrone / PX4 的速度控制语义，VLA 只需 10Hz
    control_mode = "velocity"

    # 速度指令的物理量程（action ∈ [-1,1] 线性映射到这些范围）
    v_max_forward = 1.2   # m/s  (+x 机头方向；降速让 episode 更长、指令更平滑)
    v_max_lateral = 0.8   # m/s  (+y)
    v_max_vertical = 0.6  # m/s  (+z 向上)
    yaw_rate_max = 0.0    # rad/s  0 = 锁死偏航（内环把 w_z 拉回 0，机头始终朝 +x）
    # 历史：原来 1.5，结果 10Hz 专家全程以 -1.34 rad/s 自旋（yaw 指令恒为 -1）。
    # 原因是惩罚漏洞：ang_vel 惩罚只有 -0.01/步，而 action_rate 罚的是"指令变化"，
    # 恒定 -1 的 yaw 指令完全不罚。自旋本身对穿门没用（门最大方位角 18.4°，相机半视场 41°），
    # 但它让机体速度指令随航向旋转，而 12 维观测里没有绝对航向 -> 动作不可辨识。
    # 旧的 50Hz 专家不自旋（w_z=0.14 rad/s），成功率反而更高（93.97%）。

    # 内环增益（PID）
    kp_v = 3.0        # 速度误差 -> 期望加速度（水平）[1/s]
    kp_vz = 4.0       # 竖直方向的单独增益（用世界系 vz）
    a_max = 6.0       # 期望加速度上限        [m/s^2]
    kp_att = 0.004    # 姿态误差 -> 力矩       [N·m/rad]（标定后下调一个量级）
    kd_att = 0.0003   # 角速度阻尼             [N·m/(rad/s)]
    k_yaw = 0.0002    # 偏航角速度误差 -> 力矩 [N·m/(rad/s)]（偏航惯量极小，标定 w_z 到 56 rad/s）
    # 调试用的符号开关（若测试发现方向反了，改这里而不是改公式）
    roll_sign = -1.0  # 标定：+mx 产生 +roll rate，但机体系 +y 与滚转方向相反
    pitch_sign = -1.0  # 标定：+my 已是"机头前倾"，公式里的误差方向需取反

    # ---------------------------------------------------------------- 赛道
    num_gates = 3
    # ---- v7：三扇门共面 ----------------------------------------------------
    # v6 的门各自随机 x，同一场景内深度差中位 1.02 m，导致 91% 的场景至少有一对
    # 门在投影上重叠、43% 的成功回合"一箭双雕"（同时贴近另一扇门洞），归因无法做。
    # v7 改成：每回合抽一个平面距离，三扇门共用同一个 x，且门洞在平面内互不相交
    # -> 同一时刻最多穿过一扇门，投影上也永不重叠。
    gate_coplanar = True
    gate_no_overlap = True    # 门洞投影互不重叠（共面时才有意义）
    gate_layout_margin = 0.10  # 两门洞之间至少留的空隙 (m)
    gate_require_in_fov = True  # 三扇门都必须落在相机视场内，否则该回合无解
    cam_fov_half_deg = 41.1    # atan(20.955/2/12)，相机无俯仰，水平=垂直
    gate_layout_tries = 64     # 拒绝采样上限（实测接受率 ~18%，64 次不够的概率 1e-58）
    gate_x = [1.8, 2.6, 3.4]  # 兼容旧配置；randomize_gate_x=True 时改用 gate_x_min/max
    gate_x_min = 2.2
    gate_x_max = 4.2
    randomize_gate_x = True   # 门距随机化：逼专家调制前向速度（否则前向指令会恒定饱和）
    start_xy_jitter = 0.3     # 起始位置在 x/y 上 ±0.3 m 抖动
    start_z_jitter = 0.2      # 起始高度 ±0.2 m 抖动
    start_yaw_max = 0.21      # 起始偏航 ±12°(0.21 rad)
    # 门洞 v7 缩小到 0.70x0.55：0.9x0.7 时横向 3*0.9=2.7m > 2.2m、竖向 2*0.7=1.4m
    # 正好吃满 z 范围（零余量），共面放不下三扇互不重叠的门。
    # 代价（实测）：现有 90 个成功回合里只有 78.9% 还能穿过，即约 -21% 的纯几何损失。
    gate_half_width = 0.35
    gate_half_height = 0.275
    gate_y_range = 1.1  # v6 中等难度：y ~ U(-1.1, 1.1)（v5 是 ±0.6）
    gate_z_min = 0.4
    gate_z_max = 1.8
    color_names = ["red", "green", "blue"]
    randomize_target = True  # 每个 episode 随机挑一个门作为目标

    # ---------------------------------------------------------------- 观测 / 指令
    include_goal_state = True  # False -> 去掉目标门位置（VLA 模式，避免语言变冗余）
    instruction_template_idx = -1  # -1 = 每次 reset 随机选一个模板

    # ---------------------------------------------------------------- 延迟注入
    enable_latency = True
    latency_max_s = 0.3  # 0~300 ms，覆盖 VLA 推理延迟的量级
    latency_fixed_steps = -1  # -1 = 每回合随机；>=0 = 固定延迟步数（评估扫描用）

    # ---------------------------------------------------------------- 可视化 / 相机
    enable_gate_viz = False  # 训练时关掉；冒烟/录像时打开
    enable_camera = False
    cam_width = 128
    cam_height = 128
    cam_update_period = 0.1
    return_image_in_obs = True  # 采集脚本会设 False，改为直接从相机读，保持 obs 结构干净

    # ---- 第三人称相机（只用于录像/演示，训练与采集都关着）----
    # 注意：它固定在 /World 下、不做环境克隆，因此只在 num_envs == 1 时使用。
    enable_tp_cam = False
    tp_cam_pos = (1.30, -3.40, 1.60)
    tp_cam_target = (1.30, 0.0, 0.95)
    tp_cam_width = 480
    tp_cam_height = 360
    tp_cam_focal = 18.0

    # ---------------------------------------------------------------- 奖励
    progress_reward_scale = 3.0
    gate_pass_bonus = 10.0
    missed_penalty = -5.0
    crash_penalty = -10.0
    alive_penalty = -0.01
    lin_vel_reward_scale = -0.01
    ang_vel_reward_scale = -0.01
    # 动作平滑：罚相邻两步指令的差，逼策略输出低频指令（这样 10Hz 采样才不丢信息）
    action_rate_reward_scale = -0.8

    # ---------------------------------------------------------------- 终止
    min_height = 0.1
    max_height = 3.0    # v6：门最高 z=2.0，需要留够爬升余量（v5 是 2.5）
    max_lateral = 4.5   # v6：门横向到 ±1.2，加上起始抖动与修正余量（v5 是 3.5）


@configclass
class DroneGateVLAVisionCfg(DroneGateVLAEnvCfg):
    """VLA 模式：12 维状态（去掉目标门位置）+ 机载 RGB。给 S2/S3 用。

    ⚠️ 必须关掉 clone_in_fabric。
    实测（2026-11-27）：开着 clone_in_fabric 时，env_1..N 的相机 prim 没有真正复制出来，
    相机的 num_envs 只有 1，于是 scene.reset()->sensor.reset() 里
    `_timestamp_last_update[env_ids]` 用 [0,1,2,3] 索引长度为 1 的张量 ->
    "CUDA error: device-side assert triggered / index out of bounds"。
    没有相机的专家模式不受影响，所以只在 Vision 变体里覆盖。
    """

    observation_space = 12
    include_goal_state = False
    enable_camera = True
    enable_gate_viz = True  # 没门就看不清任务
    # 渲染实验（2026-12-09）：默认等于原行为，只有显式覆盖才改变外观
    dome_intensity = 2000.0   # 原值；实测门框被照成 (183,152,142)/(146,189,142)/(153,171,177)
    gate_emissive = 0.0       # 0 = 关闭自发光（原行为）；>0 = 门框自发光强度
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=8.0, replicate_physics=True, clone_in_fabric=False
    )


class DroneGateVLAEnv(DirectRLEnv):
    cfg: DroneGateVLAEnvCfg

    # ================================================================== 构造
    def __init__(self, cfg: DroneGateVLAEnvCfg, render_mode: str | None = None, **kwargs):
        # 必须在 super().__init__ 之前置位：
        #   1) 基类初始化期间可能调用 _reset_idx
        #   2) _cam / _gate_markers 是 _setup_scene 里创建的，这里只能先给占位，
        #      绝不能在 super() 之后再把它们设成 None（那会把建好的相机/门覆盖掉）
        self._buffers_ready = False
        self._cam = None
        self._gate_markers = None
        self._marker_names = []
        self._marker_index_of_gate = []

        # 相机 + clone_in_fabric 是冲突的：fabric 克隆不会复制相机 prim，
        # 于是 Camera 只认到 1 个环境，reset 时 _timestamp_last_update[env_ids] 越界崩溃。
        # 这里在场景构建之前强制关掉，两个任务变体都安全。
        if getattr(cfg, "enable_camera", False) and getattr(cfg.scene, "clone_in_fabric", False):
            cfg.scene.clone_in_fabric = False
            print("[CAM] enable_camera=True -> 强制 clone_in_fabric=False（否则相机 prim 不会被克隆）")

        super().__init__(cfg, render_mode, **kwargs)

        self._arange = torch.arange(self.num_envs, device=self.device)

        # ---- 动作缓存 ----
        self._actions = torch.zeros(self.num_envs, 4, device=self.device)
        self._thrust = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment = torch.zeros(self.num_envs, 1, 3, device=self.device)

        # ---- 赛道状态 ----
        self._gate_pos_w = torch.zeros(self.num_envs, self.cfg.num_gates, 3, device=self.device)
        self._target_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._prev_rel_x = torch.zeros(self.num_envs, device=self.device)
        self._prev_dist = torch.zeros(self.num_envs, device=self.device)

        # ---- 每步事件（_ensure_events 里算一次，doness/rewards 共用）----
        self._passed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._missed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._progress = torch.zeros(self.num_envs, device=self.device)
        self._event_step = -1  # 事件是在哪一步算的
        self._prev_policy_action = None
        self._policy_action = None
        # 终止原因统计：0=none 1=crash 2=miss 3=success 4=timeout
        self._term_reason = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._tally = torch.zeros(5, dtype=torch.long, device=self.device)
        self._step_id = 0  # 自己维护的步计数（不依赖基类的 common_step_counter）

        # ---- 指标 ----
        self._episode_success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._gates_passed = torch.zeros(self.num_envs, device=self.device)

        # ---- 指令字符串 ----
        self._instructions = ["Fly through the red gate."] * self.num_envs

        # ---- 延迟缓冲 ----
        self._latency_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        if self.cfg.enable_latency:
            self._hist_len = int(math.ceil(self.cfg.latency_max_s / self.step_dt)) + 2
        else:
            self._hist_len = 1
        self._gate_hist = torch.zeros(self.num_envs, self._hist_len, 3, device=self.device)
        self._hist_ptr = 0

        # ---- 机身参数 ----
        self._body_id = self._robot.find_bodies("body")[0]
        self._robot_mass = self._robot.root_physx_view.get_masses()[0].sum()
        self._gravity_magnitude = torch.tensor(self.sim.cfg.gravity, device=self.device).norm()
        self._robot_weight = (self._robot_mass * self._gravity_magnitude).item()

        self._buffers_ready = True

    # ================================================================== 场景
    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)

        # ---- 机载 FPV 相机（构造方式与 S0 已跑通的 probe/bench 完全一致）----
        if self.cfg.enable_camera:
            if not _HAS_CAMERA:
                print("[CAM] isaaclab.sensors.Camera 不可用，跳过相机")
            else:
                cam_cfg = CameraCfg(
                    prim_path="/World/envs/env_.*/Robot/body/fpv_cam",
                    offset=CameraCfg.OffsetCfg(
                        pos=(0.04, 0.0, 0.02), rot=(1.0, 0.0, 0.0, 0.0), convention="world"
                    ),
                    data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(
                        focal_length=12.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.0)
                    ),
                    width=self.cfg.cam_width,
                    height=self.cfg.cam_height,
                    update_period=self.cfg.cam_update_period,
                    update_latest_camera_pose=True,
                )
                self._cam = Camera(cam_cfg)
                self.scene.sensors["cam"] = self._cam
                # 诊断：相机的 num_envs 必须与场景一致，否则 reset 时必然越界
                cam_n = getattr(self._cam, "num_envs", "?")
                print(f"[CAM] created: cam.num_envs={cam_n} scene.num_envs={self.scene.cfg.num_envs} "
                      f"clone_in_fabric={getattr(self.scene.cfg, 'clone_in_fabric', '?')}")

        # ---- 第三人称相机（录像用；注册到 scene.sensors 才会被正确初始化）----
        # 挂在机身下方后方、朝前带 20° 俯角 —— 即"追尾视角"。
        # 早期版本把相机固定在世界系(/World/tp_cam)，结果画面冻结不刷新
        # （实测：不同帧、不同回合的暗块坐标完全一致）。挂到机器人骨架上与 FPV
        # 相机走同一条 prim 路径模式，可以正常刷新。
        if getattr(self.cfg, "enable_tp_cam", False) and _HAS_CAMERA:
            tp_cfg = CameraCfg(
                prim_path="/World/envs/env_.*/Robot/body/chase_cam",
                offset=CameraCfg.OffsetCfg(
                    pos=(-1.15, 0.0, 0.45),
                    rot=(0.9848, 0.0, 0.1736, 0.0),   # 绕 +Y 转 20°：视线向下压
                    convention="world",
                ),
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=self.cfg.tp_cam_focal, horizontal_aperture=20.955, clipping_range=(0.05, 30.0)
                ),
                width=self.cfg.tp_cam_width,
                height=self.cfg.tp_cam_height,
                update_period=self.cfg.cam_update_period,
                update_latest_camera_pose=True,
            )
            self._tp_cam = Camera(tp_cfg)
            self.scene.sensors["tp_cam"] = self._tp_cam
            print(f"[CAM] chase camera: pos=(-1.15,0,0.45) rot=(0.985,0,0.174,0) "
                  f"size={self.cfg.tp_cam_width}x{self.cfg.tp_cam_height}")

        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])

        light_cfg = sim_utils.DomeLightCfg(
            intensity=float(getattr(self.cfg, "dome_intensity", 2000.0)),
            color=(0.75, 0.75, 0.75),
        )
        light_cfg.func("/World/Light", light_cfg)

        # ---- 可视门（纯视觉，不参与物理）----
        if self.cfg.enable_gate_viz:
            self._build_gate_markers()

    def _build_gate_markers(self) -> None:
        if not _HAS_MARKERS:
            print("[GATE] VisualizationMarkers 不可用，跳过可视门")
            return
        colors = {"red": (0.90, 0.10, 0.10), "green": (0.10, 0.85, 0.10), "blue": (0.15, 0.35, 0.95)}
        emis = float(getattr(self.cfg, "gate_emissive", 0.0))
        markers = {}
        for name in self.cfg.color_names:
            c = colors.get(name, (0.8, 0.8, 0.8))
            if emis > 0.0:
                mat = sim_utils.PreviewSurfaceCfg(
                    diffuse_color=c, metallic=0.0, roughness=0.5,
                    emissive_color=c, emissive_intensity=emis,
                )
            else:
                mat = sim_utils.PreviewSurfaceCfg(diffuse_color=c, metallic=0.0, roughness=0.5)
            markers[name] = sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=mat)
        try:
            self._gate_markers = VisualizationMarkers(
                VisualizationMarkersCfg(prim_path="/World/Visuals/gates", markers=markers)
            )
            self._marker_names = list(markers.keys())
            self._marker_index_of_gate = [self._marker_names.index(n) for n in self.cfg.color_names]
            print("[GATE] 可视门已创建:", self._marker_names)
        except Exception as e:  # noqa: BLE001
            print(f"[GATE] 可视门创建失败（不影响训练）: {type(e).__name__}: {e}")
            self._gate_markers = None

    def _refresh_gate_markers(self) -> None:
        """把三个门的门框画出来：每门 4 根细棍（上/下/左/右）。"""
        if self._gate_markers is None:
            return
        try:
            n, g = self.num_envs, self.cfg.num_gates
            hw, hh, t = self.cfg.gate_half_width, self.cfg.gate_half_height, 0.08

            offsets = torch.tensor(
                [[0.0, 0.0, hh], [0.0, 0.0, -hh], [0.0, -hw, 0.0], [0.0, hw, 0.0]], device=self.device
            )  # (4,3)
            sizes = torch.tensor(
                [[t, 2 * hw + t, t], [t, 2 * hw + t, t], [t, t, 2 * hh], [t, t, 2 * hh]],
                device=self.device,
            )  # (4,3)

            base = self._gate_pos_w[:, :, None, :]  # (N,G,1,3)
            trans = (base + offsets[None, None, :, :]).reshape(n * g * 4, 3)
            scales = sizes[None, None, :, :].expand(n, g, 4, 3).reshape(n * g * 4, 3)
            quats = torch.zeros(n * g * 4, 4, device=self.device)
            quats[:, 0] = 1.0
            idx = torch.tensor(
                [self._marker_index_of_gate[gi] for gi in range(g) for _ in range(4)], device=self.device
            ).repeat(n)

            self._gate_markers.visualize(
                translations=trans, orientations=quats, scales=scales, marker_indices=idx
            )
        except Exception as e:  # noqa: BLE001
            print(f"[GATE] 可视门刷新失败（不影响训练）: {type(e).__name__}: {e}")
            self._gate_markers = None

    # ================================================================== 动作
    def _pre_physics_step(self, actions: torch.Tensor):
        self._step_id += 1
        # 这里只保存策略指令；真正的推力/力矩在 _apply_action 里按 100Hz 内环重算，
        # 所以策略可以是 10Hz，而姿态/速度内环仍是 100Hz —— 和真机部署一致。
        raw = actions.clone().clamp(-1.0, 1.0)
        self._policy_action = raw
        if self.cfg.control_mode != "velocity":
            self._actions = raw

    def _velocity_to_thrust_moment(self, a: torch.Tensor) -> None:
        """内环：4 维速度指令 -> 推力 + 力矩。

        关键点（第一版踩过的坑）：
            竖直方向**必须用世界系速度**。机体系 z 轴随姿态倾斜，
            用机体系 vz 做竖直环会导致"一边倾斜一边爬升"，而且横向永远追不上。

        结构：
            指令(机头方向的速度) --按当前 yaw 旋到世界--> 世界系速度目标
            世界系速度误差 --kp_v / kp_vz--> 世界系期望加速度（水平/竖直分开）
            水平加速度 --几何--> 期望 roll/pitch（再旋回 yaw 对齐系）
            倾角误差 --PD--> 力矩；偏航角速度误差 --P--> 力矩
            总推力 = m * |a + g|  并按倾角补偿
        """
        cfg = self.cfg
        g = self._gravity_magnitude
        n = self.num_envs

        # ---- 当前 yaw（四元数 w,x,y,z）----
        q = self._robot.data.root_quat_w
        w_, x_, y_, z_ = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        yaw = torch.atan2(2.0 * (w_ * z_ + x_ * y_), 1.0 - 2.0 * (y_ * y_ + z_ * z_))
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        # ---- 指令：机头方向的水平速度 + 世界竖直速度 ----
        v_fwd = a[:, 0] * cfg.v_max_forward
        v_lat = a[:, 1] * cfg.v_max_lateral
        v_up = a[:, 2] * cfg.v_max_vertical
        yaw_rate_des = a[:, 3] * cfg.yaw_rate_max

        # 旋到世界系（只绕 z 转，水平分量）
        v_des_w_x = cy * v_fwd - sy * v_lat
        v_des_w_y = sy * v_fwd + cy * v_lat
        v_des_w_z = v_up

        # ---- 世界系速度误差 -> 期望加速度（水平/竖直分别增益）----
        v_w = self._robot.data.root_lin_vel_w
        ax = (cfg.kp_v * (v_des_w_x - v_w[:, 0])).clamp(-cfg.a_max, cfg.a_max)
        ay = (cfg.kp_v * (v_des_w_y - v_w[:, 1])).clamp(-cfg.a_max, cfg.a_max)
        az = (cfg.kp_vz * (v_des_w_z - v_w[:, 2])).clamp(-cfg.a_max, cfg.a_max)

        # 旋回 yaw 对齐系，用于算倾角
        ax_b = cy * ax + sy * ay
        ay_b = -sy * ax + cy * ay

        pitch_des = -torch.atan(ax_b / g)  # 前向加速 -> 低头
        roll_des = cfg.roll_sign * torch.atan(ay_b / g)

        # ---- 当前姿态（投影重力反解）----
        pg = self._robot.data.projected_gravity_b
        pitch_cur = -torch.asin(pg[:, 0].clamp(-1.0, 1.0))
        # 滚转反解必须取负号：Isaac 的 projected_gravity_b 在这里给出的是 -sin(roll)。
        # 实测（2026-12-02，注入 m_x=+3e-3 N·m）：真实 roll=+45.14° 时反解出 -45.14°。
        # 原来少这个负号 -> e_roll = roll_des + roll 而不是 roll_des - roll，
        # 滚转环变成正反馈（增长率约 8.4/s），任何持续的横向指令都会在 6~14 步内翻滚。
        # 俯仰没有暴露这个错误，是因为 pitch_sign=-1 把同一个符号问题意外抵消掉了。
        roll_cur = -torch.asin((pg[:, 1] / torch.cos(pitch_cur).clamp(min=0.5)).clamp(-1.0, 1.0))

        wb = self._robot.data.root_ang_vel_b
        e_roll = roll_des - roll_cur
        e_pitch = clamp_angle(pitch_des - pitch_cur)

        m = torch.zeros(n, 3, device=self.device)
        m[:, 0] = cfg.kp_att * e_roll - cfg.kd_att * wb[:, 0]
        m[:, 1] = cfg.pitch_sign * cfg.kp_att * e_pitch - cfg.kd_att * wb[:, 1]
        m[:, 2] = cfg.k_yaw * (yaw_rate_des - wb[:, 2])

        # ---- 总推力：抵消重力 + 竖直加速度，并按倾角补偿 ----
        thrust_mag = (
            self._robot_mass
            * (g + az)
            / torch.cos(roll_des).clamp(min=0.5)
            / torch.cos(pitch_des).clamp(min=0.5)
        )
        a0 = 2.0 * thrust_mag / (cfg.thrust_to_weight * self._robot_weight) - 1.0
        a0 = a0.clamp(-1.0, 1.0)

        self._actions = torch.cat([a0.unsqueeze(-1), (m / cfg.moment_scale).clamp(-1.0, 1.0)], dim=-1)
        self._thrust[:, 0, 2] = cfg.thrust_to_weight * self._robot_weight * (a0 + 1.0) / 2.0
        self._moment[:, 0, :] = cfg.moment_scale * self._actions[:, 1:]

    def _apply_action(self):
        if self.cfg.control_mode == "velocity" and self._policy_action is not None:
            # 用「当前状态 + 保持的控制指令」重算，等价于 100Hz 内环跟踪 10Hz 参考
            self._velocity_to_thrust_moment(self._policy_action)
        self._robot.set_external_force_and_torque(self._thrust, self._moment, body_ids=self._body_id)

    # ================================================================== 观测
    def _get_observations(self) -> dict:
        gate_w = self._gate_pos_w[self._arange, self._target_idx]
        gate_b, _ = subtract_frame_transforms(
            self._robot.data.root_pos_w, self._robot.data.root_quat_w, gate_w
        )

        # ---- 延迟注入：读 hist_len 步之前的目标位置 ----
        if self.cfg.enable_latency and self._hist_len > 1:
            self._gate_hist[:, self._hist_ptr] = gate_b
            read_idx = (self._hist_ptr - self._latency_steps) % self._hist_len
            gate_b_used = self._gate_hist[self._arange, read_idx]
            self._hist_ptr = (self._hist_ptr + 1) % self._hist_len
        else:
            gate_b_used = gate_b

        onehot = F.one_hot(self._target_idx, num_classes=self.cfg.num_gates).float()
        parts = [
            self._robot.data.root_lin_vel_b,
            self._robot.data.root_ang_vel_b,
            self._robot.data.projected_gravity_b,
        ]
        if self.cfg.include_goal_state:
            parts.append(gate_b_used)
        parts.append(onehot)

        out = {"policy": torch.cat(parts, dim=-1)}

        if self._cam is not None and self.cfg.return_image_in_obs:
            try:
                rgb = self._cam.data.output.get("rgb")
                if rgb is not None:
                    out["image"] = rgb
            except Exception:  # noqa: BLE001
                pass
        out["instruction"] = list(self._instructions)
        return out

    # ================================================================== 事件（只算一次）
    def _ensure_events(self) -> None:
        """算穿门/脱靶/进度。无论 _get_dones 与 _get_rewards 谁先调用，都只算一次。"""
        step_id = self._step_id
        if self._event_step == step_id:
            return
        self._event_step = step_id

        pos_w = self._robot.data.root_pos_w
        gate_w = self._gate_pos_w[self._arange, self._target_idx]
        rel = pos_w - gate_w
        dist_now = torch.linalg.norm(rel, dim=-1)

        # 势能式进度奖励：只有真的靠近才给分
        self._progress[:] = self.cfg.progress_reward_scale * (self._prev_dist - dist_now)

        crossed = (self._prev_rel_x < 0.0) & (rel[:, 0] >= 0.0)
        inside = (rel[:, 1].abs() <= self.cfg.gate_half_width) & (
            rel[:, 2].abs() <= self.cfg.gate_half_height
        )
        self._passed[:] = crossed & inside
        self._missed[:] = crossed & (~inside)
        self._gates_passed += self._passed.float()

        self._prev_rel_x[:] = rel[:, 0]
        self._prev_dist[:] = dist_now

    def _crashed_mask(self) -> torch.Tensor:
        pos_w = self._robot.data.root_pos_w
        origins = self._terrain.env_origins
        local_z = pos_w[:, 2] - origins[:, 2]
        local_y = pos_w[:, 1] - origins[:, 1]
        return (
            (local_z < self.cfg.min_height)
            | (local_z > self.cfg.max_height)
            | (local_y.abs() > self.cfg.max_lateral)
        )

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure_events()
        crashed = self._crashed_mask()
        self._episode_success |= self._passed
        terminated = crashed | self._passed | self._missed
        truncated = self.episode_length_buf >= self.max_episode_length - 1

        # 终止原因（success 最后写，优先级最高）
        self._term_reason[:] = 0
        self._term_reason[crashed] = 1
        self._term_reason[self._missed] = 2
        self._term_reason[truncated & ~terminated] = 4
        self._term_reason[self._passed] = 3

        return terminated, truncated

    # ================================================================== 奖励
    def _get_rewards(self) -> torch.Tensor:
        self._ensure_events()
        rew = self._progress.clone()
        rew = rew + torch.where(
            self._passed, torch.full_like(rew, self.cfg.gate_pass_bonus), torch.zeros_like(rew)
        )
        rew = rew + torch.where(
            self._missed, torch.full_like(rew, self.cfg.missed_penalty), torch.zeros_like(rew)
        )
        rew = rew + torch.where(
            self._crashed_mask(), torch.full_like(rew, self.cfg.crash_penalty), torch.zeros_like(rew)
        )
        rew = rew + self.cfg.alive_penalty
        rew = rew + self.cfg.lin_vel_reward_scale * self._robot.data.root_lin_vel_b.norm(dim=-1)
        rew = rew + self.cfg.ang_vel_reward_scale * self._robot.data.root_ang_vel_b.norm(dim=-1)
        # 动作平滑项：罚相邻两步「策略指令」的变化，逼出低频指令
        if self._prev_policy_action is not None and self._policy_action is not None:
            rew = rew + self.cfg.action_rate_reward_scale * (
                self._policy_action - self._prev_policy_action
            ).pow(2).sum(dim=-1)
        if self._policy_action is not None:
            self._prev_policy_action = self._policy_action.clone()

        try:
            self.extras.setdefault("log", {})
            self.extras["log"]["Metrics/success_rate_inst"] = float(self._episode_success.float().mean())
            self.extras["log"]["Metrics/gates_passed"] = float(self._gates_passed.mean())
            tot = float(self._tally.sum().item())
            if tot > 0:
                self.extras["log"]["Metrics/crash_rate"] = float(self._tally[1].item()) / tot
                self.extras["log"]["Metrics/miss_rate"] = float(self._tally[2].item()) / tot
                self.extras["log"]["Metrics/success_rate"] = float(self._tally[3].item()) / tot
                self.extras["log"]["Metrics/timeout_rate"] = float(self._tally[4].item()) / tot
        except Exception:  # noqa: BLE001
            pass
        return rew

    # ================================================================== 门布局
    def _sample_start_state(self, env_ids, origins):
        """采样起始位姿（位置抖动 + 偏航）。

        返回 (default_state, yaw, start_local)；start_local 是相对 env 原点的位置，
        门的视野检查要用它。
        """
        n = len(env_ids)
        st = self._robot.data.default_root_state[env_ids].clone()
        st[:, :3] += origins
        jx = (torch.rand(n, device=self.device) * 2 - 1) * getattr(self.cfg, "start_xy_jitter", 0.0)
        jy = (torch.rand(n, device=self.device) * 2 - 1) * getattr(self.cfg, "start_xy_jitter", 0.0)
        jz = (torch.rand(n, device=self.device) * 2 - 1) * getattr(self.cfg, "start_z_jitter", 0.0)
        st[:, 0] += jx
        st[:, 1] += jy
        st[:, 2] += jz
        yaw = (torch.rand(n, device=self.device) * 2 - 1) * float(
            getattr(self.cfg, "start_yaw_max", 0.17)
        )
        st[:, 3] = torch.cos(yaw / 2)
        st[:, 4] = 0.0
        st[:, 5] = 0.0
        st[:, 6] = torch.sin(yaw / 2)
        return st, yaw, st[:, :3] - origins

    def _layout_valid(self, x, y, z, start, yaw) -> torch.Tensor:
        """(n,G) 布局是否合法：门洞两两不相交，且三扇门都在相机视场内。

        门洞是平面上的矩形 (2*hw, 2*hh)，两个矩形不相交 <=> 在 y 或 z 上至少
        有一个方向拉开超过自身尺寸。共面 + 不相交 => 同一时刻最多穿一扇门，
        且针孔投影下永不重叠。
        """
        n, G = x.shape
        hw = float(self.cfg.gate_half_width)
        hh = float(self.cfg.gate_half_height)
        m = float(getattr(self.cfg, "gate_layout_margin", 0.0))
        ok = torch.ones(n, dtype=torch.bool, device=self.device)
        if getattr(self.cfg, "gate_no_overlap", True):
            for i in range(G):
                for j in range(i + 1, G):
                    sep = ((y[:, i] - y[:, j]).abs() >= 2 * hw + m) | (
                        (z[:, i] - z[:, j]).abs() >= 2 * hh + m
                    )
                    ok &= sep
        if getattr(self.cfg, "gate_require_in_fov", False):
            lim = math.tan(math.radians(float(getattr(self.cfg, "cam_fov_half_deg", 41.1))))
            cy, sy = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
            rx = x - start[:, 0:1]
            ry = y - start[:, 1:2]
            rz = z - start[:, 2:3]
            bx = cy * rx + sy * ry            # 机体前向
            by = -sy * rx + cy * ry           # 机体左向
            in_frustum = ((bx > 0.5) & (by.abs() <= lim * bx) & (rz.abs() <= lim * bx)).all(dim=1)
            ok &= in_frustum
        return ok

    def _sample_gate_layout(self, start, yaw):
        """采样 (x, y, z)，各 (n, G)。共面模式下 x 在整批 env 内是同一值。"""
        n = start.shape[0]
        G = self.cfg.num_gates
        hw = float(self.cfg.gate_half_width)
        hh = float(self.cfg.gate_half_height)
        m = float(getattr(self.cfg, "gate_layout_margin", 0.0))

        # 平面距离：每回合一个，三扇门共用
        x = (self.cfg.gate_x_min + torch.rand(n, 1, device=self.device)
             * (self.cfg.gate_x_max - self.cfg.gate_x_min)).expand(n, G)
        y = torch.empty(n, G, device=self.device)
        z = torch.empty(n, G, device=self.device)

        ok = torch.zeros(n, dtype=torch.bool, device=self.device)
        for _ in range(max(1, int(getattr(self.cfg, "gate_layout_tries", 64)))):
            idx = ~ok
            if not bool(idx.any()):
                break
            k = int(idx.sum())
            yy = (torch.rand(k, G, device=self.device) * 2 - 1) * self.cfg.gate_y_range
            zz = self.cfg.gate_z_min + torch.rand(k, G, device=self.device) * (
                self.cfg.gate_z_max - self.cfg.gate_z_min
            )
            y[idx] = yy
            z[idx] = zz
            ok[idx] = self._layout_valid(x[idx], yy, zz, start[idx], yaw[idx])

        if not bool(ok.all()):
            # 兜底：两下一上，门序号随机置换（避免颜色和位置绑定）
            yl, yr = -(hw + m / 2.0), +(hw + m / 2.0)
            zlo = self.cfg.gate_z_min + hh
            zhi = zlo + 2 * hh + m
            slots = [(yl, zlo), (yr, zlo), (0.0, zhi)]
            for e in (~ok).nonzero(as_tuple=False).flatten().tolist():
                for g, s in zip(torch.randperm(G).tolist(), slots):
                    y[e, g] = s[0]
                    z[e, g] = s[1]
        return x, y, z

    # ================================================================== 重置
    def _reset_idx(self, env_ids):
        # 先统计这批 env 的终止原因（此刻 _term_reason 还没被下一步覆盖）
        if getattr(self, "_buffers_ready", False) and env_ids is not None:
            try:
                eids = env_ids if torch.is_tensor(env_ids) else torch.as_tensor(env_ids, device=self.device)
                r = self._term_reason[eids]
                for code in range(5):
                    self._tally[code] += int((r == code).sum().item())
            except Exception:  # noqa: BLE001
                pass
        super()._reset_idx(env_ids)
        if not self._buffers_ready:
            return  # 基类初始化期间的那次重置：只做基类逻辑

        if env_ids is None:
            env_ids = self._arange
        elif not torch.is_tensor(env_ids):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        n = len(env_ids)
        if n == 0:
            return

        origins = self._terrain.env_origins[env_ids]

        # ---- v7：共面模式下先采起始位姿（门的视野检查依赖它）----
        coplanar = bool(getattr(self.cfg, "gate_coplanar", False))
        if coplanar:
            default_state, yaw, start_local = self._sample_start_state(env_ids, origins)

        # ---- 三个门 ----
        if coplanar:
            # 共面 + 互不重叠 + 全在视场内
            x, y, z = self._sample_gate_layout(start_local, yaw)
        else:
            # 旧行为（v6）：三扇门各自随机 x，不做任何布局约束
            y = (torch.rand(n, self.cfg.num_gates, device=self.device) * 2 - 1) * self.cfg.gate_y_range
            z = self.cfg.gate_z_min + torch.rand(n, self.cfg.num_gates, device=self.device) * (
                self.cfg.gate_z_max - self.cfg.gate_z_min
            )
            if getattr(self.cfg, "randomize_gate_x", False):
                x = self.cfg.gate_x_min + torch.rand(n, self.cfg.num_gates, device=self.device) * (
                    self.cfg.gate_x_max - self.cfg.gate_x_min
                )
            else:
                x = torch.tensor(self.cfg.gate_x, device=self.device, dtype=torch.float32).expand(n, -1)
        local = torch.stack([x, y, z], dim=-1)  # (n, G, 3)
        self._gate_pos_w[env_ids] = local + origins[:, None, :]

        # ---- 目标门 ----
        if self.cfg.randomize_target:
            self._target_idx[env_ids] = torch.randint(0, self.cfg.num_gates, (n,), device=self.device)
        else:
            self._target_idx[env_ids] = 0

        # ---- 指令字符串 ----
        for k in range(n):
            eid = int(env_ids[k].item())
            color = self.cfg.color_names[int(self._target_idx[eid].item())]
            if self.cfg.instruction_template_idx < 0:
                tidx = int(torch.randint(0, len(INSTRUCTION_TEMPLATES), (1,)).item())
            else:
                tidx = int(self.cfg.instruction_template_idx)
            self._instructions[eid] = INSTRUCTION_TEMPLATES[tidx].format(c=color)

        # ---- 无人机初始状态（写入 sim，不从 data 读回）----
        if not coplanar:
            # 旧路径：随机数顺序与 v6 完全一致（门->目标->指令->起始位姿）
            default_state, yaw, start_local = self._sample_start_state(env_ids, origins)
        self._robot.write_root_pose_to_sim(default_state[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_state[:, 7:], env_ids)

        # ---- 追踪量复位（用刚写入的位置，避免读到旧值）----
        gate_w = self._gate_pos_w[env_ids, self._target_idx[env_ids]]
        rel = default_state[:, :3] - gate_w
        self._prev_rel_x[env_ids] = rel[:, 0]
        self._prev_dist[env_ids] = torch.linalg.norm(rel, dim=-1)
        self._passed[env_ids] = False
        self._missed[env_ids] = False
        self._progress[env_ids] = 0.0
        self._episode_success[env_ids] = False
        self._gates_passed[env_ids] = 0.0
        self._prev_policy_action = None  # 跨 episode 不罚动作跳变

        # ---- 延迟：每个 env 随机一个延迟步数 ----
        if self.cfg.enable_latency and self._hist_len > 1:
            max_steps = self._hist_len - 2
            self._latency_steps[env_ids] = torch.randint(0, max_steps + 1, (n,), device=self.device)
            self._gate_hist[env_ids] = 0.0
        else:
            self._latency_steps[env_ids] = 0

        # ---- 可视门跟随新位置 ----
        if self._gate_markers is not None:
            self._refresh_gate_markers()

    # ================================================================== 给采集/评估脚本的辅助
    def get_instructions(self) -> list[str]:
        return list(self._instructions)

    def get_target_colors(self) -> list[str]:
        return [self.cfg.color_names[int(i)] for i in self._target_idx.tolist()]

    def get_success_flags(self) -> list[bool]:
        return [bool(x) for x in self._episode_success.tolist()]


__all__ = ["DroneGateVLAEnvCfg", "DroneGateVLAVisionCfg", "DroneGateVLAEnv", "INSTRUCTION_TEMPLATES"]