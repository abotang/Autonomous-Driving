# 用 RX 9070 GRE 训练 AirSim 汽车

面向原生 Ubuntu 24.04.4 Desktop x86-64、HWE 6.17 和 ROCm 7.2.1。代码使用 Python 3.12、AMD PyTorch 2.9.1、Triton 3.5.1、NumPy 1.26.4 和 Stable-Baselines3 2.6.0。参见 [AMD Radeon 支持矩阵](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html) 和 [AMD PyTorch 安装说明](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/install/installrad/native_linux/install-pytorch.html)。其他内核和系统版本需要单独核对。

## 1. 在训练电脑上准备驱动

先查看系统和内核。AirSim 需要图形桌面和可用的 Vulkan 驱动。已有正常工作的同版本驱动与 ROCm 时，跳过驱动安装步骤。

```bash
cat /etc/os-release
uname -r
sudo apt update
sudo apt install git wget python3.12-venv vulkan-tools
```

以下命令只适用于准备安装 AMD 7.2.1 的 Ubuntu 24.04 系统。会改动系统软件源和驱动。已有其他版本时，先查 [AMD 驱动安装与升级说明](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/install/installrad/native_linux/install-radeon.html)，避免混装。在个人目录下运行。

```bash
cd ~
wget https://repo.radeon.com/amdgpu-install/7.2.1/ubuntu/noble/amdgpu-install_7.2.1.70201-1_all.deb
sudo apt install ./amdgpu-install_7.2.1.70201-1_all.deb
sudo amdgpu-install --usecase=graphics,rocm
sudo usermod -a -G render,video "$USER"
```

安装驱动后重启。在新的普通用户会话里执行以下检查，确认组权限、计算设备和 Vulkan 设备。若只有组权限发生变化，退出桌面会话后重新登录。

```bash
id -nG
ls -l /dev/kfd /dev/dri/renderD*
rocminfo | grep -E 'Marketing Name|gfx[0-9]'
vulkaninfo --summary
```

## 2. 准备工程并验证 GPU

已解压工程的用户直接进入含有 `start-rocm.sh` 的目录，跳过下载。建议使用英文短路径。

```bash
git clone https://github.com/abotang/Autonomous-Driving.git
cd Autonomous-Driving
bash start-rocm.sh --check-only
```

脚本使用系统 Python 3.12，在项目内创建独立的 `.venv-rocm`。首次需联网下载约 1.94 GB 的 AMD PyTorch 和 Triton 包，以及其他依赖。Linux AirSimNH 压缩包约 2.11 GB，另需解压、环境和检查点空间。请勿用 sudo 运行启动器。不要往这个环境安装 CPU 版 `requirements.txt`。

检查终端显示的 **ROCM、显卡名、显存和 HIP 版本**。自检还会在选中的设备上运行卷积、矩阵乘法并检查反向传播梯度。PyTorch 在 HIP 下也使用 `cuda:0` 或 `cuda:1` 标识设备，详见 [PyTorch HIP 语义](https://docs.pytorch.org/docs/stable/notes/hip.html)。严格模式要求检测到 HIP 和可用 GPU，无法使用时会退出。若有多块显卡，优先匹配 9070 GRE，其次按显存大小选择。请核对实际型号。

`--check-only` 还会用合成观测分别检查状态、RGB、深度三种 PPO 策略在 GPU 上的推理、保存和重载。测试不启动 AirSim，不调用训练，临时权重随检查结束自动清理。

## 3. 启动面板或直接训练

```bash
bash start-rocm.sh
```

面板地址是 [127.0.0.1:8765](http://127.0.0.1:8765/)。选择 **AMD GPU · 仅 ROCm**、AirSim、前视 RGB 和联调规模。先点环境自检。第一次使用 AirSim 后端会准备场景并启动窗口。确认前视图和车辆能正常移动，再启动训练。用户可在面板主动改选 CPU 或自动模式，自动模式在无 GPU 时允许使用 CPU。

也可直接使用下列命令。面板和命令行同一时间只能有一个任务操作 AirSim。已在面板创建过训练的用户请改用新的实验名或选择续训。

```bash
source .venv-rocm/bin/activate
python -m drive smoke --device rocm --backend airsim --sensor rgb --run runs/rgb9070
# 打开 runs/rgb9070/sample-rgb.png，核对画面后再执行下一行
python -m drive train --device rocm --backend airsim --sensor rgb --preset quick --run runs/rgb9070 --seed 42
```

训练开始时应出现“PPO 参数已验证”和选定的 GPU 编号。每 256 个 AirSim 步保存一次检查点。若要暂停，在面板点安全停止，或在另一个终端从项目根目录执行 `touch runs/rgb9070/STOP`，等待训练进程结束。恢复时沿用同一个目录。

```bash
python -m drive resume --device rocm --run runs/rgb9070
python -m drive evaluate --device rocm --backend airsim --run runs/rgb9070 --episodes 30
python -m drive demo --device rocm --backend airsim --run runs/rgb9070 --policy ppo --seed 10003
```

训练设备保存在 `runs/rgb9070/run.json` 的 `compute` 下。评测时的设备保存在 `evaluation.json`。用 `report.html` 查看结果。联调只检查管线是否通畅。正式实验请换一个目录并将 `--preset quick` 改为 `--preset standard`，让模型重新随机初始化。

## 4. 常见问题

| 现象 | 检查方法 |
|---|---|
| 缺少 HIP 或 GPU | 检查 `which python`、`rocminfo` 和用户组。执行 `bash start-rocm.sh --check-only`。若环境曾被混装，可在退出虚拟环境后将 `.venv-rocm` 改名备份并重新运行脚本。实验在 `runs/`，可独立保留。 |
| 选中了核显 | 核对系统 GPU 枚举顺序。可用 `ROCR_VISIBLE_DEVICES=1 bash start-rocm.sh --check-only` 只暴露选定的 GPU，示例中的 1 要换成实际独显编号。确认型号后用同样的环境变量启动面板。 |
| 自检成功但 AirSim 黑屏 | 在桌面会话中检查 Vulkan 的设备名、`simulator/launch-*.log` 和分辨率。ROCm 自检只覆盖神经网络计算，场景和摄像头需要单独通过 smoke。 |
| 显卡利用率低 | AirSim 每步推进 0.2 秒仿真时间，采样、图像传输和 PPO 更新交替进行。对比 CPU 和 ROCm 时，保持场景、随机种子、输入、训练步数和画质相同，用不同实验目录，记录热身后日志中的步/秒。状态小网络可能更适合 CPU。 |
| 想先检查训练管线 | 用 `bash start-rocm.sh smoke --backend fast` 验证简化环境。快训仅支持状态输入。相机和场景要通过 AirSim 单独验证。 |

项目只用于模拟驾驶。没有预训练权重，也没有预填的成功率或加速比。
