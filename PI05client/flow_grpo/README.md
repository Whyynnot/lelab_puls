# SO-101 三块搭塔采集端

WSL 使用 `hwx` 的从臂、头相机、腕相机、关节顺序及图像预处理。GRPO 客户端使用同步动作块。每个动作块有一个 UUID，每条执行记录保存原始步号、策略指令、实际下发目标、执行前后的位置以及时间戳。每个回合另存并排的双相机视频。一次采集组使用同一策略和同一初始布局，串行执行四回合。

## 本机入口

```bash
cd /home/vla/vla/lelab_puls-grpo/PI05client/flow_grpo
PY=/home/vla/vla/lelab_puls-hwx/PI05client/.venv/bin/python
ROOT="$HOME/vla/so101-flow-runs"
```

在 WSL 中经 SSH 将本地 `127.0.0.1:17449` 转到采样服务器的 `127.0.0.1:7449`。已有转发时可直接查看版本。

```bash
curl -fsS http://127.0.0.1:17449/health
```

## 无动作联调

服务端使用 `--source synthetic`。下列命令通过真实网络和模型采四回合，以合成关节响应验证协议并更新测试 adapter。实机训练和评测使用各自的运行目录。

```bash
"$PY" rollout.py --synthetic --layout bench --steps 3 --horizon 3 --max-step 10 \
  --seconds 180 --timeout 180 --output-dir "$ROOT/smoke" --update-after-group
```

## 工位验收与真机训练

先在实物静止时记录一组双相机和关节观测，再通过同一 HTTP 服务验算动作形状。两条命令均无动作下发，probe 结果不进入训练账本。

```bash
"$PY" capture_observation.py --output "$ROOT/live.npz" --frames 1 --max-skew-ms 33
"$PY" rollout.py --probe "$ROOT/live.npz"
```

从 `station.template.json` 复制现场配置。依据 [工位标定与示教](STATION.md) 填入相机内参、桌面、方块和夹爪标记的实测几何，以及各布局的复位路线。可先对录像或单张实时画面做只读检测。六关节标定与毫米坐标标定各自独立。

在有人值守的工位先验证稳定塔、歪塔、倒塔、遮挡与自动复位。第一组先采不训，检查动作回执、两路视频、奖励和初始布局误差。退出采集时从臂释放扭矩，现场应支持机械臂安全停放。下列命令会驱动机械臂。

```bash
"$PY" rollout.py --hardware --layout train-a --station-profile "$HOME/so101-station.json" \
  --output-dir "$ROOT/train"
```

首次验证后可加 `--update-after-group`。用 `--groups N` 指定组数，用重复的 `--layout` 在已标定的训练布局间轮换。每次更新前先关闭设备，下一组重新从服务端读取策略版本。某组全同分时服务端保留样本，跳过更新请求并返回原因。可通过服务端批量接口把该组与其他有效组一起汇总。

回执保存在 `<output-dir>/<hardware|synthetic>/<group_uuid>/<episode_uuid>/episode.json`。网络故障后，`--republish PATH` 可以幂等重交已保存的回执。中途断电时，查看 `commands.jsonl` 的 intent/confirmed 对，仅有 intent 的动作按执行结果未知处理。现场恢复和复核后另起一组。设备异常或中止回合没有奖励。

## 留出布局评测

为原始 SFT 和实机训练得到的 adapter 分别启动 `--evaluation --source hardware` 采样服务。两者均使用同步 ODE、相同执行步数和步长限制。按同样的留出布局分别运行，无人工接管。下列示例中的版本号取自各自的 `/health`。

```bash
"$PY" rollout.py --hardware --evaluation --layout eval-a --station-profile "$HOME/so101-station.json" \
  --output-dir "$ROOT/eval"
"$PY" evaluate.py "$ROOT/eval" --training-root "$ROOT/train" --layout eval-a \
  --sft-version "$SFT_VERSION" --adapter-version "$ADAPTER_VERSION"
```

输出包含逐布局无接管成塔率、有效回合与所有尝试两种分母、两处水平错位、复位成功率、回合耗时和设备异常。它会核对视频帧数与动作回执，并检查指定的训练记录中是否出现留出布局。
