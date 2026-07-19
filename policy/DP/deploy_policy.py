import os
import sys

import cv2
import numpy as np
import yaml

from .dp_model import DP

# Dual-aligned obs: resize each camera to a square DP_IMG_SIZE (default 384,
# matches training process_data.py). Set DP_IMG_SIZE=0 to keep native res.
_DP_IMG_SIZE = int(os.environ.get("DP_IMG_SIZE", "384"))


def _prep_cam(rgb):
    img = np.asarray(rgb)
    if _DP_IMG_SIZE and _DP_IMG_SIZE > 0:
        img = cv2.resize(img, (_DP_IMG_SIZE, _DP_IMG_SIZE), interpolation=cv2.INTER_AREA)
    return np.moveaxis(img, -1, 0) / 255


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _resolve_ckpt_file(usr_args) -> str:
    override = (os.environ.get("DP_CKPT_PATH") or usr_args.get("ckpt_path") or "").strip()
    if override:
        return override

    repo = _repo_root()
    script_dir = os.path.join(repo, "script")
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    from dp_multi_paths import is_multi_task_enabled, multi_ckpt_path  # noqa: WPS433

    checkpoint_num = usr_args["checkpoint_num"]
    if is_multi_task_enabled(
        env=True,
        ckpt_setting=usr_args.get("ckpt_setting"),
        flag=usr_args.get("dp_multi_task"),
    ):
        return multi_ckpt_path(
            repo,
            usr_args["ckpt_setting"],
            int(usr_args["expert_data_num"]),
            int(usr_args["seed"]),
            checkpoint_num,
        )

    ckpt_name = checkpoint_num if str(checkpoint_num).endswith(".ckpt") else f"{checkpoint_num}.ckpt"
    return os.path.join(
        repo,
        "policy",
        "DP",
        "checkpoints",
        f"{usr_args['task_name']}-{usr_args['ckpt_setting']}-{usr_args['expert_data_num']}-{usr_args['seed']}",
        ckpt_name,
    )


def encode_obs(observation):
    head_cam = _prep_cam(observation["observation"]["head_camera"]["rgb"])
    left_cam = _prep_cam(observation["observation"]["left_camera"]["rgb"])
    right_cam = _prep_cam(observation["observation"]["right_camera"]["rgb"])
    obs = dict(
        head_cam=head_cam,
        left_cam=left_cam,
        right_cam=right_cam,
    )
    obs["agent_pos"] = observation["joint_action"]["vector"]
    return obs


def get_model(usr_args):
    ckpt_file = _resolve_ckpt_file(usr_args)
    if not os.path.isfile(ckpt_file):
        raise FileNotFoundError(f"DP checkpoint not found: {ckpt_file}")

    action_dim = usr_args["left_arm_dim"] + usr_args["right_arm_dim"] + 2  # 2 gripper

    load_config_path = f"./policy/DP/diffusion_policy/config/robot_dp_{action_dim}.yaml"
    with open(load_config_path, "r", encoding="utf-8") as f:
        model_training_config = yaml.safe_load(f)

    n_obs_steps = model_training_config["n_obs_steps"]
    n_action_steps = model_training_config["n_action_steps"]

    print(f"[DP] loading checkpoint: {ckpt_file}")
    return DP(ckpt_file, n_obs_steps=n_obs_steps, n_action_steps=n_action_steps)


def eval(TASK_ENV, model, observation):
    """
    TASK_ENV: Task Environment Class, you can use this class to interact with the environment
    model: The model from 'get_model()' function
    observation: The observation about the environment
    """
    obs = encode_obs(observation)
    instruction = TASK_ENV.get_instruction()

    # ======== Get Action ========
    actions = model.get_action(obs)

    for action in actions:
        TASK_ENV.take_action(action)
        observation = TASK_ENV.get_obs()
        obs = encode_obs(observation)
        model.update_obs(obs)


def reset_model(model):
    model.reset_obs()
