# RoadLab 的 Python 模块和 ROS 2 接入点

RoadLab 负责定义仿真驾驶任务、组织训练、执行对照实验与回放。AirSim 负责车辆物理和场景渲染。Gymnasium 提供训练环境接口，Stable-Baselines3 提供 PPO。默认实现不启动 ROS 2 节点，也不需要 Autoware。

## 从一次绕障读代码

在项目根目录运行 `python -m drive.loopback`。用轻量仿真器检查消息经过序列化、反序列化后能否驱动车辆。示例没有训练策略。所有仿真状态与消息都留在进程内。

| 模块 | 入口 | 整理或计算的内容 |
|---|---|---|
| [感知](../drive/perception.py) | `capture`、`policy_input` | 读结构化场景或相机帧，编码网络输入 |
| [决策](../drive/decision.py) | `Driver`、`rule_decision`、`direct` | 判断绕行意图，或接受网络输出的直接动作 |
| [规划](../drive/planning.py) | `plan` | 将意图转换为局部路径与车速参考，直接动作透传 |
| [控制](../drive/control.py) | `control`、`controls` | 跟踪参考或沿用直接动作，再转换为执行量 |
| [仿真接口](../drive/bridge.py) | `AirSim.advance` | 通过本机 RPC 发出指令、推进模拟器、取回状态和碰撞信息 |

固定种子 10000 的规则回环里，第 16 步自车行至约 17.8 米。右侧障碍触发向左绕行，参考横向目标从 −1 米移至 −2.52 米。控制器根据横向误差、航向和速度给出动作。这里的规则对照直接读取停车位置，没有通过相机做目标检测。

规则规划器每次用三次插值生成前方 12 米的参考曲线。控制器只读取末端横向位置和 8.5 m/s 的目标车速，保持原有反馈规律。这条路径只适用于当前直路，未进行通用碰撞约束优化。回放中同时保留规划参考和实际行驶轨迹。

## PPO 数据流

- **训练**时 [DriveEnv](../drive/learning.py) 的 `reset` 和 `step` 返回感知模块编码的观测。SB3 根据观测采样动作，环境通过 `Pipeline.act(frame, action=...)` 使用这一次采样，避免重复推理。
- **评测和演示**时 [rollout](../drive/evaluation.py) 由 `Driver` 对当前观测调用一次 `model.predict`。直行、随机和规则策略分开运行。
- 状态策略使用 12 个归一化量。两个障碍槽位的范围、顺序和动作历史与旧版本相同。完整的 `Scene` 仅供规则算法和观测编码使用，状态 PPO 收到的是筛选后的向量。
- RGB 和深度策略只接收相机数组，以及归一化车速、上一帧转向和踏板。相机消息没有车辆坐标、障碍物布局、航向或奖励。环境在策略之外使用真值计算碰撞或奖励。
- PPO 输出 `Direct`。规划器不生成虚构轨迹，控制器也不使用规则修正策略。回放中的“直接控制”标记这条路径。现有实验仍是单层 PPO。

## 换掉一个模块

[interfaces.py](../drive/interfaces.py) 定义消息和可调用接口。[Pipeline](../drive/pipeline.py) 接受自定义 `perception`、`decider`、`planner`、`controller` 和可选的 `publish`。下面的例子把规则规划的参考车速改到 6 m/s，只推进一步。可在项目根目录的 Python 解释器中运行。

```python
from dataclasses import replace
from drive.decision import rule_decision
from drive.interfaces import PathPlan
from drive.pipeline import Pipeline
from drive.planning import plan
from drive.task import Bicycle, Episode

def slower(frame, intent):
    ref = plan(frame, intent)
    return replace(ref, speed_mps=6.0) if isinstance(ref, PathPlan) else ref

sim = Bicycle()
try:
    ep = Episode(sim, "fast", "challenge", 10000)
    pipe = Pipeline("state", rule_decision, planner=slower)
    result = pipe.act(pipe.sense(ep))
    print(result.trace())
    ep.apply(result.command)
finally:
    sim.close()
```

## 四个消息接口

每条消息带有 `Header(episode_id, step, stamp_ns, frame_id)`。一个回合内每步为 200,000,000 ns。时间表示自重置后目标仿真步进的累计值，不代表真实相机采样时刻。相同种子的新回合也会获得新的 ID。默认坐标标识为 `roadlab_ned`，原点在自车出生点，沿路前方为 +X，右方为 +Y，长度单位为米，航向单位为弧度。

| 预留话题 | 消息类型 | 数据 |
|---|---|---|
| `/roadlab/observation` | `Scene` 或 `Camera` | 自车、障碍和上次动作，或前视图像和本车量 |
| `/roadlab/decision` | `Maneuver` 或 `Direct` | keep、left、right，或两个连续动作 |
| `/roadlab/plan` | `PathPlan` 或 `Direct` | 有序的 (x, y) 路点和目标速度，或直接动作 |
| `/roadlab/command` | `Command` | 两个范围为 [−1, 1] 的数，正转向向右，踏板正值加速、负值制动 |

`controls()` 只在执行端把第一维缩放到 ±0.52，再将有符号踏板拆为油门和制动。这里的转向量是归一化指令。不要直接当成轮胎转角或角速度。命令回传后由 `Episode.apply` 校验当前回合和步号。已执行过的指令不能再次推进该回合。

[ros2_adapter.py](../drive/ros2_adapter.py) 提供版本为 1 的项目自定义 JSON 格式，字段为 `version`、`topic`、`type`、`data`。相机数据以 CHW 顺序的 uint8 原始字节进行 Base64 编码，RGB 为 3×64×96，深度为 1×64×96 的归一化灰度图。正常训练通过 Python 对象传递数据，默认不启用 JSON 编解码。

```python
from drive.decision import rule_decision
from drive.pipeline import Pipeline
from drive.ros2_adapter import decode, make_publisher
from drive.task import Bicycle, Episode

events = []
def send_text(topic, payload):
    events.append((topic, decode(topic, payload)))

sim = Bicycle()
try:
    pipe = Pipeline("state", rule_decision, publish=make_publisher(send_text))
    ep = Episode(sim, "fast", "challenge", 10000)
    result = pipe.act(pipe.sense(ep))
    print([(topic, type(message).__name__) for topic, message in events])
    assert events[-1][1] == result.command
finally:
    sim.close()
```

## 以后怎样接 ROS 2 和 Autoware

1. 先在独立的 ROS 2 Python 包中创建节点和发布器。用 `make_publisher(send_text)` 将文本送到对应话题，可先用 `std_msgs/msg/String` 的 data 字段调试。订阅端调用 `decode(topic, payload)`。现有 `publish` 是同步旁路观察接口，仍由本地管线完成决策。
2. 需要跨进程控制时参考 [loopback.py](../drive/loopback.py)，在每个消息交界处用订阅回调替换 `transfer`。规划和控制还需要同一帧的观测，按完整消息头配对。一个仿真实例只允许一个执行端调用 `ep.apply`。增加等待超时、队列上限、回合重置与停止机制，再启用远程控制。高频图像可单独使用图像消息。
3. **接入 Autoware 需要额外适配**。可保留自己的 PPO，或在独立实验中让 Autoware 接管规划与控制。先决定哪一方有车辆控制权。需要匹配地图、定位、车体坐标、时钟和车辆状态反馈。外部目标车速、加速度与轮胎转角需要经过独立的车辆接口适配器才能得到模拟器接受的执行量。若使用 Autoware 的低层控制器，PPO 需要改成能提供兼容规划输出的策略。
4. 本仓库没有安装 ROS 2、生成 ROS 消息包或实现 Autoware 节点。已有的 RPC 通路和四个项目话题不能直接互换为 Autoware 接口。参考 [AirSim ROS 2 车辆包](https://github.com/microsoft/AirSim/blob/v1.8.1/ros2/src/airsim_ros_pkgs/src/airsim_ros_wrapper.cpp#L179-L182)、[Autoware 车辆接口](https://docs.autoware.org/main/design/autoware-architecture-v1/interfaces/components/vehicle-interface/) 和 [Autoware 仿真选项](https://docs.autoware.org/main/simulation/)。

离线回归命令为 `python -B -m unittest discover -s tests -v`。测试覆盖旧版基线结果、Gym 训练动作路径、图像隔离、模块替换、过期指令拒绝、消息回环和回放数据。真实 AirSim、显卡和 ROS 网络仍需分别联调。
