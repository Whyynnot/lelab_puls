# SO-101 搭塔工位标定与复位

现场验证过的 SO-101 从臂的六个舵机在扭矩关闭时写回原有 `Goal_Position` 也会自动使能。只读现场检查使用 `capture_observation.py`，通过 `Present_Position` 读关节，保留现有扭矩状态。需要使能的控制回合使用已校验的当前姿态作为起始保持目标。

将 `station.template.json` 复制为工位自己的 `station.json`。模板的 head 是 640 × 480 的 Sonix USB2.0_CAM1，wrist 用于策略观测。工位判分只使用固定 head 的原始画面。标定工具输出 JSON 到标准输出，训练客户端读取最终经现场确认的配置。

## 相机、桌面与块位姿

在 head 空闲时可以保存一张原始图像。用标定板在视野内不同位置和倾角采多张，逐次换文件名。

```bash
python station_commission.py --profile station.json inspect --head-camera --save-image board-01.png
python station_commission.py --profile station.json intrinsics --cols "$INNER_COLS" --rows "$INNER_ROWS" --square-mm "$MEASURED_SQUARE_MM" board-*.png > intrinsics.json
```

内角点个数和方格尺寸来自实际标定板。输出包括整体和逐图的像素重投影误差。将实测的 `camera_matrix` 和 `distortion` 填入配置。用未参与拟合的板位姿和已知间距检查量距误差，再据此确定毫米级支撑与复位容差。

选取与实体标签一致的 OpenCV 字典。先用 `inspect --image frame.png` 确认 ID 和像素角点。为桌面参考、三块及夹爪各分配唯一 ID，量取各标签外框边长。各块侧面的标签应在搭好塔、开爪撤离后可见。同一刚体可登记多个标签。

世界坐标系以桌面为 z=0，z 向上，单位为毫米。`world_from_tag_mm` 把桌面参考标签系映射到世界系。`tag_from_body_mm` 把每块中心或夹爪 TCP 的刚体系映射到对应标签系。两者都是右手齐次变换矩阵。标签四角按左上、右上、右下、左下排序，局部 x 向右、y 向上。夹爪 TCP 应标在用于检查撤离距离的工作点。每次改变相机几何、标签、工位或关节标定时分配可追溯的 `calibration_id`，再核对布局与复位示教。

```bash
python station_commission.py --profile station.json inspect --image reset-start.png --poses > reset-start.poses.json
```

输出的每个 `blocks` 矩阵都是世界系下的位姿，前三行第四列为中心 XYZ。为 `layouts` 填入平放、互相分开的三个中心位置。用现场稳定塔、偏塔、倒塔、仍被抓持和遮挡画面确定阈值。比较测得的 XYZ、水平错位与现场尺寸，验证 `gripper.pos` 的开爪阈值，以及释放后的多帧位置和姿态漂移。单张图像只提供几何观测。

## train-a 搭塔判分

每个回合取松爪撤离后的一段连续观测。完整三层塔有两个接触面，分别为底块与中块、中块与顶块。系统先按桌面高度、相邻块中心的高度差、水平支撑范围和多帧稳定性判断成塔，再按接触面的边缘错位评定对齐。正方形旋转 90° 后边缘仍可吻合。单纯比较块中心会漏掉中心重合、边缘旋转错开的情况。

| 实物状态 | 级别 | 奖励 |
| --- | --- | --- |
| 平铺或没有稳定堆叠 | 0 | 0 |
| 两块稳定相叠，第三块在旁 | 0 | 0.25 至 0.49，按这一处的对齐质量细分 |
| 三层稳定，两个接触面均超出对齐容差 | 1 | 1 加连续对齐奖励 |
| 三层稳定，任一接触面在对齐容差内 | 2 | 2 加连续对齐奖励 |
| 三层稳定，两个接触面都在对齐容差内 | 3 | 3 加连续对齐奖励 |

每一帧把下方块顶面与上方块底面的四角投影到桌面，选择方形四角最吻合的对应顺序。取最远一对角的距离，再取观测窗口内的最大值，得到界面误差 `e`。给定实测对齐容差 `t`，界面质量为 `q = t / (t + e)`。三层塔在等级分上加两处平均质量的 0.49 倍，完全对齐得 3.49 分。完整可见、仍被夹住或夹爪尚未撤离时计 0。缺块、遮住夹爪标记或采样不连续时，本回合的奖励为空。已释放的三层稳定塔计入成塔率，同时记录达成的对齐级别。

工位参数 `support_offset_mm` 控制允许的支撑中心偏移。`alignment_tolerance_mm` 控制两接触面边缘允许的水平误差，单位为毫米，须大于 0 且小于支撑中心偏移上限。用同一套方块分别手摆平铺、两层及三种等级的三层塔，两个单处对齐的方向都要试。重复观察标尺量过的对齐塔和故意错开的塔，核对实物间距、图像读数与帧间波动，再写入现场容差。每个可评分回合的 `metrics` 记录判分版本、等级、对齐数量及各接触面的误差和质量。

## 从现场示教创建复位路线

一条路线对应一个可识别的起始场景和机械臂起始姿态。保存示教开始前的原始 head 图与三块完整位姿，在同一关节标定下记录现场实际完成拆塔和复位的关节目标。用于导入的 JSON 包含以下字段。

| 字段 | 值 |
| --- | --- |
| `calibration_id` | 与起始图位姿相同的现场标定版本 |
| `start_joints` | 示教开始前实测六关节 |
| `period_s` | 固定采样周期，单位秒 |
| `waypoints` | 按原顺序保存的六维绝对目标 |

关节顺序为 shoulder_pan、shoulder_lift、elbow_flex、wrist_flex、wrist_roll、gripper。前五轴使用角度，夹爪使用 0–100。不要把一般任务示范当作拆塔路线使用。

```bash
python station_commission.py --profile station.json route-draft \
  --poses reset-start.poses.json --recording taught-reset.json \
  --start-mm "$START_MM" --start-angle-deg "$START_DEG" \
  --start-joint-tolerance "$START_JOINT_TOL" --tracking-tolerance "$TRACKING_TOL" \
  --max-step "$ROLLOUT_MAX_STEP" > reset-route.json
```

将草案放在目标布局的 `reset_routes[layout_id]` 列表中。草案保留 `commissioned=false`。现场复核轨迹、容差、采样周期、关节标定和目标布局，通过后再分别标记路线和工位。运行时仅在三块位置、姿态和起始关节唯一匹配一条已验收路线时执行，逐点检查实测偏差和单步行程，结束后重新观察三块并核验复位结果。起始场景没有匹配或匹配多条时，本次复位失败，需补充对应示教或收紧歧义范围。
