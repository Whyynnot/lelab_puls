# LeLab 双相机配置迁移

导出日期：2026-11-14（Asia/Hong_Kong）。用于在另一台 Linux / WSL 电脑上，复现这两台相机之前确认的配置。

**来源说明：导出时 LeLab 健康检查正常，但 WSL 没有相机节点，`/api/deploy/cameras` 返回空列表。此包依据 2026-11-08 的完整参数备份、最终修改回读和采集日志生成，并非本次实时快照。** 最终修改外的参数沿用完整历史备份；证据在 `evidence/`。未修改当前服务或硬件。

## 参数

| 参数 | head（Sonix USB2.0_CAM1） | wrist（ZSKJ Integrated Webcam HD） |
|---|---|---|
| 分辨率 / USB 输出格式 / 帧率 | 640×480 / MJPG / 30 FPS | 640×480 / MJPG / 30 FPS |
| 软件旋转 | 0° | 0° |
| `power_line_frequency` | 1：50 Hz | 1：50 Hz |
| `auto_exposure` | 1：手动 | 3：自动曝光（Aperture Priority） |
| `exposure_time_absolute` | 200：20 ms 固定曝光 | 156：历史缓存值，自动模式下不固定曝光 |
| `exposure_dynamic_framerate` | 0：关闭 | 原设备未提供此控件，不设置 |
| `brightness` | -8 | 0 |
| `contrast` | 42 | 3 |
| `saturation` | 64 | 69 |
| `hue` | 0 | 0 |
| `gamma` | 100 | 84 |
| `gain` | 0 | 1 |
| `sharpness` | 3 | 2 |
| `backlight_compensation` | 1 | 121 |
| `white_balance_automatic` | 1：开启 | 1：开启 |
| `white_balance_temperature` | 4600：历史缓存值 | 4600：历史缓存值 |

wrist 保留你最后要求恢复的原始自动曝光；没有套用 head 的手动曝光方案。白平衡自动开启后，实际色温可以变化，4600 不代表锁定色温。参数复现不能保证不同环境光、镜头位置或不同型号设备具有相同画面亮度。

## 另一台电脑上的操作

1. 将整个文件夹或 ZIP 复制到另一台电脑并解压。在 Ubuntu / WSL 中安装工具：

   ```bash
   sudo apt-get update
   sudo apt-get install -y v4l-utils python3
   ```

2. 若使用 WSL，先在 Windows 将这两台相机通过 usbipd 转发到目标 WSL。Windows 的 BUSID 应在目标电脑重新确认，不能照搬旧电脑的端口号。进入 WSL 检查：

   ```bash
   v4l2-ctl --list-devices
   ls -l /dev/v4l/by-id/
   ```

   `head` 是 Sonix USB2.0_CAM1；`wrist` 是 ZSKJ Integrated Webcam HD。配置优先使用稳定的 `/dev/v4l/by-id/...-video-index0`，而非容易变化的 `/dev/video0`。若无权限，给当前用户加入 `video` 组，重新登录后再运行；按目标电脑实际权限策略处理。

3. 退出两台相机的预览，并停止正在使用相机的采集、推理和遥操作。在解压目录先做只读检查（不会写参数）：

   ```bash
   python3 restore_cameras.py
   ```

   默认使用 `camera_config.json` 的两个稳定设备路径。若同型号相机在新电脑上名称不同，可显式指定路径；脚本还会检查相机名称，避免互换：

   ```bash
   python3 restore_cameras.py --head /dev/video0 --wrist /dev/video2
   ```

   示例编号必须换成目标电脑实测结果。若是不同型号相机，停止套用此包，先重新确认控件范围与成像效果。

4. 检查通过后写入配置，并设置、回读采集格式和帧率：

   ```bash
   python3 restore_cameras.py --apply --set-stream
   ```

   使用自定义设备路径时，给此命令加上相同的 `--head`、`--wrist` 参数。只有 `--apply` 会写控件；`--set-stream` 额外写入 MJPG、640×480、30 FPS。脚本会先检查两台相机，再写入；生成的 `camera_restore_report.json` 保存写入前参数、写入后参数及核对结果。设置失败会返回非零退出码，不会将部分成功报告为全部成功。它不是原子操作；失败时查看报告，排除问题后重新执行。

   wrist 的曝光缓存值、两台相机的白平衡缓存值会先在手动状态下写入，然后恢复最终自动模式。核对时不会将自动调节引起的缓存值变化当作错误，但会核对自动模式本身。

5. 在 LeLab 的推理相机设置中绑定正确的角色：

   - `head` → Sonix；`wrist` → ZSKJ。
   - 两台均选 640×480、30 FPS、MJPG，旋转 0°，与训练时一致。
   - `lelab_cameras.json` 是 LeLab 请求中 `cameras` 字段的参考片段；不是模型配置文件，也不包含模型、机械臂端口或完整推理请求。页面不能导入此 JSON 时，请手动选择相同参数。设备路径覆盖后应同步修改此文件。
   - 确认两台实际预览正常，且模型图像输入键仍为 `observation.images.head` 和 `observation.images.wrist`，再启动推理。

USB 重新上电后可能恢复默认控件；应重新执行恢复命令。此包不安装开机任务、不修改 LeLab 服务，也不会启动机械臂或自动建立 USB 转发。

## 文件与验证范围

- `camera_config.json`：完整设备身份、采集配置和 V4L2 参数目标值。
- `restore_cameras.py`：仅需 Python 标准库和 v4l2-ctl；默认只读，显式 `--apply` 才写入。
- `lelab_cameras.json`：推理请求的相机字段参考。
- `evidence/`：原始完整备份和最终调整记录。
- `SHA256SUMS`：本包文件校验值，运行 `sha256sum -c SHA256SUMS` 核对。
- `validation.json`：本次离线验证结果。因导出时未连接相机，没有执行实机写入或实际出帧验证；到新电脑后需按上述步骤回读并预览确认。

此脚本面向 Linux / WSL 的 V4L2，不能在 Windows 原生 PowerShell 中直接设置摄像头参数。
