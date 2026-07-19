#!/bin/bash

task_name=${1}
task_config=${2}
expert_data_num=${3}
seed=${4}
action_dim=${5}
gpu_id=${6}

head_camera_type=D435

DEBUG=False
save_ckpt=True

alg_name=robot_dp_$action_dim
config_name=${alg_name}
addition_info=train
exp_name=${task_name}-robot_dp-${addition_info}
run_dir="data/outputs/${exp_name}_seed${seed}"

echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"


if [ $DEBUG = True ]; then
    wandb_mode=offline
else
    wandb_mode="${WANDB_MODE:-online}"
    echo -e "\033[33mTrain mode (wandb=${wandb_mode})\033[0m"
fi

DP_RESUME="${DP_RESUME:-True}"
if [[ "${DP_FRESH_TRAIN:-0}" == "1" ]]; then
    DP_RESUME=False
fi

# Grad-step aligned milestone ckpts (step10000.ckpt when global_step >= 10000).
export DP_DUAL_ALIGN_MODE="${DP_DUAL_ALIGN_MODE:-grad_steps}"
export DP_GRAD_MILESTONE_SAVE="${DP_GRAD_MILESTONE_SAVE:-1}"
export DUAL_MILESTONE_STEPS="${DUAL_MILESTONE_STEPS:-10000,20000,30000,40000,50000,60000,70000,80000,90000,100000}"

export HYDRA_FULL_ERROR=1 
export CUDA_VISIBLE_DEVICES=${gpu_id}

if [ ! -d "./data/${task_name}-${task_config}-${expert_data_num}.zarr" ]; then
    bash process_data.sh ${task_name} ${task_config} ${expert_data_num}
fi

python train.py --config-name=${config_name}.yaml \
                            task.name=${task_name} \
                            task.dataset.zarr_path="data/${task_name}-${task_config}-${expert_data_num}.zarr" \
                            training.debug=$DEBUG \
                            training.seed=${seed} \
                            training.device="cuda:0" \
                            training.checkpoint_every=${DP_CHECKPOINT_EVERY:-120} \
                            training.num_epochs=${DP_NUM_EPOCHS:-600} \
                            training.resume=${DP_RESUME} \
                            exp_name=${exp_name} \
                            logging.mode=${wandb_mode} \
                            setting=${task_config} \
                            expert_data_num=${expert_data_num} \
                            head_camera_type=$head_camera_type
                            # checkpoint.save_ckpt=${save_ckpt}
                            # hydra.run.dir=${run_dir} \

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
bash "${REPO_ROOT}/script/dp_export_dual_step_ckpts.sh" \
  "${task_name}" "${task_config}" "${expert_data_num}" "${seed}"