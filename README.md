# RoadLab · AirSim 汽车避障强化学习

在另一台电脑上从随机权重训练一辆仿真汽车。实验问题是：**同一路段、同一批障碍布局下，给 PPO 前视 RGB、前视深度或仿真坐标，驾驶表现有什么差异？**

工程提供训练、断点、3D 驾驶、配对评测、带时间轴的轨迹回放和离线报告。用户需要在目标机运行训练才能获得自己的模型和成绩。没有附带外部车手权重。仅限仿真研究，不接真实车辆。

## 看懂一次驾驶决策

感知、决策、规划、控制四个模块用 Python 实现，默认在同一进程内传递带时间戳的数据。可以先用 Python 3.11 或 3.12 在工程根目录运行下面的命令。这个例子只用标准库，不需要 AirSim、ROS 2、显卡或训练好的模型。

```bash
python -m drive.loopback
```

例子用轻量车辆模型和规则策略完成一次绕障，每个模块的消息都经过编码和解码。终端在决策变化时显示车的位置、绕行意图、目标横向位置和控制动作。想看图形回放，可在安装环境后在面板选择规则驾驶，打开“驾驶复盘”查看参考路径和实际控制值。

| 驾驶方式 | 感知 | 决策 | 规划 | 控制 |
|---|---|---|---|---|
| 规则对照 | 自车与停车障碍的几何信息 | 保持、向左绕、向右绕 | 12 米局部参考路径及目标速度 | 跟踪路径末端横向位置和目标速度 |
| PPO 训练与推理 | 12 维状态或前视图像及本车量 | 输出连续转向和踏板值 | 原样传递直接动作 | 限幅并转换为转向、油门、刹车 |

详见 [模块设计、替换示例与 ROS 2 接入说明](docs/Python-ROS2.md)。已预留四个话题和消息转换接口。默认运行无需 ROS 2，尚未接入 Autoware。

## Ubuntu + Radeon RX 9070 GRE

推荐使用 Ubuntu 24.04.4 Desktop x86-64、HWE 6.17、ROCm 7.2.1、Python 3.12 和 PyTorch 2.9.1。先按 [驱动与训练指南](docs/Ubuntu-ROCm.md) 在目标机准备图形驱动、ROCm、Git 和 python3.12-venv。版本依据见 [AMD Radeon 兼容表](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html)。

```bash
git clone https://github.com/abotang/Autonomous-Driving.git
cd Autonomous-Driving
bash start-rocm.sh
```

启动器单独创建 `.venv-rocm`，安装 AMD 版 PyTorch 和 Triton。每次启动都会在显卡上验证卷积、矩阵乘法和反向传播。只想检查环境时用 `bash start-rocm.sh --check-only`。启动器不会修改系统驱动或自动开始训练。

进入 [本机控制台](http://127.0.0.1:8765/) 后，保留 **AMD GPU · 仅 ROCm**，选择 **AirSim → 前视 RGB → 联调**，先点环境自检，再从零训练。若 HIP 不可用，严格模式会停止。训练和续训会核对 PPO 网络的参数设备。评测和驾驶演示也支持使用 GPU 加载策略。

ROCm 加速策略网络计算。AirSim 的物理步进、渲染和图像传输仍会占用时间。先用日志中的每秒步数测量端到端速度。12 维状态小网络在 CPU 上也可能更快。

## Windows 或 Linux CPU 入口

1. 将整个压缩包解压到本机可写的短路径，例如 Windows 的 `D:\RoadLab` 或 Linux 的 `~/RoadLab`。建议避免中文和空格，照顾旧版 Unreal Engine 的路径解析。
2. **Windows 10/11 x64** 双击 `Start-Windows.cmd`。**Ubuntu x86-64 桌面** 在该目录执行 `bash start-linux.sh`，需要 curl、tar、sha256sum 和桌面显卡驱动。不要使用 root 运行 Unreal。
3. CPU 启动器下载并校验 uv，准备 Python 3.11、项目虚拟环境和 CPU 版 PyTorch，执行快训自检，打开 [本机控制台](http://127.0.0.1:8765/)。首次依赖下载需要网络，之后复用虚拟环境。控制台运行期间保留终端窗口。Linux 用户也可以用 `bash start-linux.sh --rocm` 转到上方的 ROCm 入口。

## 第一次实验

1. 新建实验 `check`，选轻量快训与联调规模，点击从零训练。完成后运行 PPO 演示、四策略评测，打开报告。联调只验证整个流程是否连通，不能保证收敛。想先看效果也可在没有模型时运行规则驾驶，注意它是单独的对照组。
2. 新建实验 `rgb01`，切到 AirSim，选择前视 RGB 并点环境自检。首次自动准备 **AirSimNH v1.8.1**。Windows 下载约 1.71 GB，Linux 约 2.11 GB，另留解压和存档空间。等场景窗口出现，确认看到主车和障碍车，检查 `runs/rgb01/sample-rgb.png`。通过后开始训练。深度和状态实验使用其他实验名。

**建议先跑短实验。** 3D 仿真按每步 0.2 秒推进，12,288 步约为 41 分钟仿真时间，标准 1,204,224 步约 67 小时仿真时间。实际还包含重置、渲染、网络通信和神经网络更新时间。CPU 图像训练可能更久。先观察吞吐量和效果，训练可在检查点停止。AirSim 仅单环境。快训可用 1、2 或 4 个并行环境。

## 能力边界

- 场景为 AirSimNH 出生点前方约 112 米的直道路段，使用第三人称跟车视角。在同一条道路上随机布置两辆停放的障碍车。课程依次为空路、一辆、两辆。没有实现开放世界导航、行人、交通灯、动态车流或真实车辆控制。
- 状态向量输入 12 维。包括相对中心线偏移、航向正余弦、车速、上步两个动作，以及最多两辆车的可见标志和相对纵横坐标。这些来自模拟器或实验布局，属于可观测真值基线。
- 前视 RGB 输入为 3×64×96 彩色图。前视深度输入为 1×64×96 的模拟距离灰度图，0–60 米从白到黑。两条视觉路线均附加本车速度及上步两个控制量，网络无法直接读取障碍车坐标、自车位置、航向、奖励或路线进度。使用单帧，未训练独立目标检测器。回放侧栏展示每次决策输入的图像。
- 三种策略模型独立训练。快训只提供状态输入，使用平面自行车运动学、五个子步的矩形碰撞检测和简化动力学随机化。快训模型可以切到 AirSim 复测，跨仿真器效果需实测。视觉模型不能用快训数据直接替代训练。
- PPO 输出两个连续值，第一维缩放为 ±0.52 的转向指令，第二维正值控制油门，负值控制制动。没有用规则替模型修正动作。训练全程是单层 PPO，课程阶段描述任务难度。
- 以下是真值在环境中的用途。奖励鼓励纵向进度，惩罚靠近障碍、急转、急变踏板、过快与偏离中心，成功加 18，碰撞扣 22，越界扣 14，超时扣 4。详见 [任务实现](drive/task.py)。成功要求沿 X 正向到达终点且当步未碰撞、未越界。横向边界为 Y=-1 左右 2.7 米，最大 150 步。AirSim 以其碰撞事件为准，快训用几何检测。
- 规则对照能直接读取几何布局，和视觉模型拥有的信息不同。规则策略的分数仅为参照。随机和直行是弱基线。训练使用 0–9999 号布局，评测使用 10000–10999 号布局，都是同一条路，不能将未见布局称为未见城市。

## 命令行复现

以下命令在项目根目录执行。先进入虚拟环境。Ubuntu ROCm 使用 `source .venv-rocm/bin/activate`，Windows CMD 使用 `.venv\Scripts\activate.bat`，Linux CPU 使用 `source .venv/bin/activate`。也可以直接把 python 换成对应的虚拟环境可执行文件路径。ROCm 环境默认要求 GPU，其他环境默认自动检测。可用 `--device rocm`、`--device auto` 或 `--device cpu` 明确指定。

```bash
python -m drive --help
python -m drive doctor
python -m drive smoke --backend fast
python -m drive train --run runs/fast01 --backend fast --preset standard --workers 2 --seed 42
python -m drive resume --run runs/fast01
python -m drive evaluate --run runs/fast01 --episodes 50 --backend fast
python -m drive demo --run runs/fast01 --policy ppo --seed 10003 --backend fast
python -m drive demo --run runs/fast01 --policy ppo --seed 10003 --backend airsim
```

直接在 AirSim 中训练，三种输入可分别用 state、rgb、depth，分别指定独立目录。

```bash
python -m drive smoke --run runs/rgb01 --backend airsim --sensor rgb
python -m drive train --run runs/rgb01 --backend airsim --sensor rgb --preset quick --seed 42
python -m drive demo --run runs/rgb01 --backend airsim --policy ppo --seed 10003
python -m drive evaluate --run runs/rgb01 --backend airsim --episodes 30
python -m drive evaluate --run runs/rgb01 --backend airsim --episodes 30 --checkpoint initial
python -m drive report --run runs/rgb01
```

评测和演示按 run.json 自动识别已训练模型的输入。可指定 initial、basics、traffic、challenge 或 latest 检查点。比较时固定测试种子，默认从 10000 顺次选取。政策训练结束后建议先评 initial，最后评 latest，让报告首页指向最终模型。不同评测快照单独留在 evaluations 下。

要研究动力学迁移，可单独新建实验，只加载自己快训的状态网络参数。此项不是随机初始化实验，需要在简历上注明。

```bash
python -m drive train --backend airsim --sensor state --run runs/adapt01 --init runs/fast01/latest.zip --preset quick
```

## 汇总三组输入实验

分别评测同一 AirSim 后端的三个实验，确保测试种子有交集。执行以下命令生成 `runs/compare.html`，查看共同测试集成功率、碰撞率，以及结果有差异的种子。每个路径也可指向单个评测存档目录。

```bash
python -m drive.compare runs/state01 runs/rgb01 runs/depth01
```

## 输出和代码

| 路径 | 内容 |
|---|---|
| drive/task.py | 道路布局、轻量物理、碰撞、奖励、回合状态与终止条件 |
| drive/bridge.py、drive/launch.py | 本地 MessagePack-RPC 适配、物理步进、多车初始化、目标机资源准备 |
| drive/perception.py、drive/sensors.py | 场景观测、图像解码、PPO 输入与 Gym 空间 |
| drive/decision.py | PPO 推理、外部训练动作、规则与其他对照策略 |
| drive/planning.py、drive/control.py | 局部路径生成、参考跟踪和车辆执行量转换 |
| drive/interfaces.py、drive/pipeline.py | 模块协议、消息类型、同步调用和可选发布接口 |
| drive/ros2_adapter.py、drive/loopback.py | 自定义消息编解码和离线回环示例 |
| drive/compute.py | HIP 识别、多 GPU 选择、卷积和梯度检查、模型参数设备验证 |
| drive/learning.py | Gymnasium、Stable-Baselines3 PPO、三阶段课程与检查点 |
| drive/evaluation.py、drive/report.py | 测试集对照、失败种子、独立 HTML 报告 |
| runs/实验名/run.json、progress.json | 初始参数、依赖版本、最近已保存步数 |
| initial.zip、latest.zip、各阶段名.zip | 初始、最新、阶段权重和优化器状态。仅加载可信的本地权重 |
| episodes.csv、tb/ | 训练回合和 TensorBoard 日志，可用 `tensorboard --logdir runs` |
| evaluation.csv、evaluation.json、evaluations/ | 最近对照评测、模型摘要、归档报告 |
| trace.json、replay.html | 最近一次演示的测量轨迹和页面，视觉演示附前视输入 |
| report.html | 当前实验训练曲线、同种子总表和复现实验命令 |

在面板点击安全停止，或在实验目录创建空文件 STOP。快训每 4096 步、AirSim 每 256 步保存。续训会恢复权重、优化器和计步，重新初始化场景；没有保存完整的物理引擎与随机数流。重跑场景时 AirSim 帧调度和浮点计算可能产生差异。保留报告、回放和相应权重能避免更新模型后无法复盘。

## 安装备选及排错

- 启动脚本下载失败时，已安装 **Python 3.11 x64** 的电脑可手动执行 `python -m venv .venv`，激活环境，`python -m pip install -r requirements.txt`，然后 `python -m drive panel`。端口冲突可用 `--port 8790`。依赖按 Windows 或 Linux x86-64 分别获取 CPU 轮子。
- [Windows AirSimNH](https://github.com/microsoft/AirSim/releases/tag/v1.8.1-windows) 和 [Linux AirSimNH](https://github.com/microsoft/AirSim/releases/tag/v1.8.1) 可手动下载。将对应系统的 AirSimNH.zip 放到 simulator/ 下，或用环境变量 AIRSIM_EXE 指向已有 .exe 或 .sh。不要跨系统共用解压目录或 .venv。运行 `python -m drive.launch --download-only` 只准备场景。无需自己编译 Unreal。
- 关闭旧版 AirSim 后再用本项目启动。程序显式传入 configs/settings.json，并检查 127.0.0.1:41451 和 Ego、Park1、Park2。不要连接正在进行其他任务的同名仿真实例，执行实验会重置该场景。若提示车辆位置不符，核对版本、地图和三辆车的 XYZ。Linux 需可用图形桌面和 Vulkan 驱动，Windows 需适用的 Unreal 运行库。查看 simulator/launch-*.log 和终端输出。
- 不要把 AirSim 窗口最小化后做性能结论。若相机异常，先看 sample-rgb.png、sample-depth.png，核对 0 号前视相机以及场景渲染状态。重载 settings 后需重启场景。
- 使用 `python -B -m unittest discover -s tests -v` 运行离线测试。测试包含伪造的相机帧与 RPC 回包，不证明真实游戏引擎连接成功。
- 安装和训练留给目标机执行。程序包不含仿真器二进制、Python 运行时、显卡驱动或训练好的 PPO 策略。需要在线下载依赖。控制台只监听回环地址，数据保留在本机。

继续阅读 [面试实验设计](docs/面试实验设计.md) 和 [相关开源项目](docs/项目调研.md)。平台接口参考 [AirSim 图像说明](https://microsoft.github.io/AirSim/image_apis/)、[多车配置](https://microsoft.github.io/AirSim/multi_vehicle/) 和 [SB3 PPO 手册](https://stable-baselines3.readthedocs.io/en/v2.6.0/modules/ppo.html)。
