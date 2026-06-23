# Archived scripts

从 `script/` 移出的旧/调试脚本，当前 dual-base closed-loop 评测流程不再使用。
需要时可直接 `bash script/archive/<name>.sh` 调用。

| 脚本 | 说明 |
|------|------|
| `eval_dual_3tasks_sim.sh` | 无 gs-srun 的三 task 串行评测（已被 `eval_dual_3tasks_sim_gs.sh` 替代） |
| `eval_dual_3tasks_offline.sh` | 离线 HDF5 推理（主流程在 `LHL-ActionImages-Dex/`） |
| `sbatch_dual_sim_smoke.sh` | sbatch 包装冒烟（已被 `dual_sim_smoke_gs.sh` 替代） |
| `run_gs_gpu.sh` | 通用单卡 gs-srun 启动器 |
| `gs_interactive.sh` | 交互式 GPU 容器 |
| `probe_dual_sim_vram_gs.sh` | 显存探测（Python 版仍在 `script/probe_dual_sim_vram.py`） |
| `check_render_env.sh` | Vulkan 环境检查 |
| `fix_vulkan_deps.sh` | Vulkan 依赖修复 |
| `check_vulkan_deep.sh` | Vulkan 深度诊断 |
| `_probe_vulkan_gpu.sh` | GPU 节点 Vulkan 探测 |
| `_install.sh` | 旧安装脚本（已被 `setup_uv.sh` 替代） |
