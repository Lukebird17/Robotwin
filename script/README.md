# RoboTwin dual-base 仿真评测脚本

## 常用入口

| 脚本 | 用途 |
|------|------|
| `dual_sim_smoke_gs.sh` | 单 task 冒烟（1 卡，1 episode） |
| `eval_dual_3tasks_sim_gs.sh` | 三 task 串行（1 卡） |
| `eval_dual_3tasks_8gpu_gs.sh` | 三 task 并行（8 卡，推荐） |
| `setup_uv.sh` | 首次安装 RoboTwin uv 环境 |
| `setup_dual_sim_deps.sh` | 检查仿真+推理依赖 |

## 示例

```bash
cd RoboTwin

# 冒烟
bash script/dual_sim_smoke_gs.sh

# 8 卡正式评测（每 task 10 次）
TEST_NUM_PER_TASK=10 bash script/eval_dual_3tasks_8gpu_gs.sh
```

结果：`eval_result/<batch>/summary.md`；评测录像为 **GIF**：`eval_result/<task>/.../episode*.gif`

旧脚本见 `script/archive/`。
