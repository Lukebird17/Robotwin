# RoboTwin dual-base 仿真评测脚本

## 常用入口

| 脚本 | 用途 |
|------|------|
| `dual_sim_smoke_gs.sh` | 单 task 冒烟（1 卡，1 episode） |
| `eval_dual_3tasks_sim_gs.sh` | 三 task 串行（1 卡） |
| `eval_dual_3tasks_8gpu_gs.sh` | 三 task 并行（8 卡，推荐） |
| `train_dp_multi3t_gs.sh` | **Dual 对齐** DP 混训 3 task（1 卡，batch=64，单模型） |
| `eval_dp_3tasks_8gpu_gs.sh` | DP 三 task 仿真评测（默认 `DP_MULTI_TASK=1` 共用 ckpt） |
| `setup_uv.sh` | 首次安装 RoboTwin uv 环境 |
| `setup_dual_sim_deps.sh` | 检查仿真+推理依赖 |

## 示例

```bash
cd RoboTwin

# 冒烟
bash script/dual_sim_smoke_gs.sh

# 8 卡正式评测（每 task 10 次）
TEST_NUM_PER_TASK=10 bash script/eval_dual_3tasks_8gpu_gs.sh

# Dual 对齐 DP 混训（1 模型 / 3 task / batch=64 / lr=1e-5）
bash script/train_dp_multi3t_gs.sh

# DP 评测（与 Dual 同 milestone，如 step25000）
CHECKPOINT_NUM=step25000 bash script/eval_dp_3tasks_8gpu_gs.sh
```

结果：`eval_result/<batch>/summary.md`；评测录像为 **GIF**：`eval_result/<task>/.../episode*.gif`

旧脚本见 `script/archive/`。
