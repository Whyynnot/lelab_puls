# PI05 client

本机只跑 SO101 和两路相机。PI05 权重由远端策略服务器提供，经 SSH 把本机 `127.0.0.1:17448` 转到服务器的 `127.0.0.1:7447`。协议使用 Zenoh + MessagePack，部署名默认为 `so101-pi05-test`。隧道目标默认 `wsl-guest`，其他机器请设置 `PI05_SERVER=user@服务器地址`。

Windows 的 `remote-client-venv` 是 `win_amd64`，不能在 Linux 上使用。本机使用 Python 3.12、PyTorch 2.10.0 和 torchvision 0.25.0，客户端张量在 CPU 上处理。定制 LeRobot 源码位于 `lerobot-source`。本次分支缺少其中的 `lerobot.datasets`，本机启动脚本使用环境中与服务端一致的 `lerobot==0.7.0`。

本机 WSL 已使用用户级 systemd 托管隧道和网页。打开 http://127.0.0.1:8001/pi05，或运行 `systemctl --user status lelab-hwx-client lelab-hwx-tunnel` 查看状态。隧道已运行时无需再次执行 `start_tunnel.sh`。

## 环境

```bash
cd PI05client
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python 'torch==2.10.0' 'torchvision==0.25.0' \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements-client.txt
```

真机客户端将两路 RGB 等比缩放并居中补黑边，再按 JPEG 质量 85 传输，与参考机的真机采集脚本一致。当前 640 × 480 画面缩放为 224 × 168，上下各补 28 行，组成服务端要求的 224 × 224 输入。

本台从臂的 USB 序列号为 `5B8E112959`，默认按设备加载独立的标定文件：

`~/.cache/huggingface/lerobot/calibration/robots/so_follower/so101-5B8E112959.json`

使用 `./run_hardware_grasp.sh --check-calibration` 只读核对六个电机的标定。成功后会关闭串口并退出。

## 运行

客户端源码和定制 LeRobot 源码已随 `lelab_puls` 仓库提供；虚拟环境不进 Git，需在每台机器上按上面步骤单独创建。

先确认机械臂和相机已经接到这台 Linux 机器，而不是只挂着 Windows 磁盘。Windows 上的 `COM7`、DirectShow 索引 1 和 3 在这里没有对应关系。

```bash
ls /dev/ttyACM* /dev/video*
```

UVC 相机经常是采集节点和元数据节点交替出现，抓取要用能出图的节点。本仓库标定程序当前用的是 `/dev/video0`。

终端 1，设置远程策略服务器 SSH 地址并保持隧道运行：

```bash
./start_tunnel.sh
```

例如 `PI05_SERVER=hwx@192.0.2.10 ./start_tunnel.sh`。默认值 `wsl-guest` 使用本机 WSL 的 SSH 配置。

终端 2。服务器上的 policy server 需要已经在听 `127.0.0.1:7447`。

```bash
./run_hardware_grasp.sh \
  --seconds 300 \
  --task "pick up the red block and put it on the plate" \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E112959-if00 \
  --output outputs/hardware_grasp_5000_5min.json
```

`--head-camera` 和 `--wrist-camera` 可以写 `/dev/videoN`，也可以写 OpenCV 索引。

程序连接机械臂后会记录启动时的关节姿态。运行期间收到 Ctrl+C、SIGTERM、SIGHUP、SIGQUIT，或遇到异常退出时，会在断开电机前尝试逐步回到该姿态；每步最多移动 10 度，最多等待 30 秒。若设备已断开或尚未成功读取初始姿态，则跳过复位。

默认从仓库根目录的 `camera_config/camera_config.json` 加载两路相机的稳定设备路径和采集参数。Linux 需安装 `v4l-utils`。

## SO-101 Flow-GRPO

[同步采样、训练与验收](./flow_grpo/README.md)
