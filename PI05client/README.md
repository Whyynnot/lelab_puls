# PI05 client

本机只跑 SO101 和两路相机。PI05 权重由远端策略服务器提供，经 SSH 把本机 `127.0.0.1:17447` 转到服务器同一回环端口。协议使用 Zenoh + MessagePack，部署名默认为 `so101-pi05-test`。隧道目标默认 `user@robottwin`，其他机器请设置 `PI05_SERVER=user@服务器地址`。

Windows 的 `remote-client-venv` 是 `win_amd64`，不能在 Linux 上使用。这里用 Python 3.12 的 CPU 虚拟环境，随仓库提供的定制 LeRobot 源码位于 `lerobot-source`（`PYTHONPATH=lerobot-source/src`）。

## 环境

```bash
cd PI05client
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python 'torch==2.11.0' 'torchvision==0.26.0' \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements-client.txt
```

客户端只用 torch 做图像缩放，不在本机加载模型，所以装 CPU 轮子。

标定文件沿用本机已有的：

`~/.cache/huggingface/lerobot/calibration/robots/so_follower/SO101.json`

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

例如 `PI05_SERVER=hwx@192.0.2.10 ./start_tunnel.sh`。默认值 `user@robottwin` 仅适用于原开发环境。

终端 2。服务器上的 policy server 需要已经在听 `127.0.0.1:17447`。

```bash
./run_hardware_grasp.sh \
  --seconds 300 \
  --task "pick up the red block and put it on the plate" \
  --port /dev/ttyACM0 \
  --head-camera /dev/video0 \
  --wrist-camera /dev/video2 \
  --output outputs/hardware_grasp_5000_5min.json
```

`--head-camera` 和 `--wrist-camera` 可以写 `/dev/videoN`，也可以写 OpenCV 索引。

程序连接机械臂后会记录启动时的关节姿态。运行期间收到 Ctrl+C、SIGTERM、SIGHUP、SIGQUIT，或遇到异常退出时，会在断开电机前尝试逐步回到该姿态；每步最多移动 10 度，最多等待 30 秒。若设备已断开或尚未成功读取初始姿态，则跳过复位。

如同级存在 `camera_config/camera_config.json`，客户端会自动读取共享相机参数；否则请直接传入相机设备路径。Linux 需安装 `v4l-utils`。
