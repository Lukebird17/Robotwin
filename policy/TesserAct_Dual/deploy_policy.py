import os
import sys

_POLICY_DIR = os.path.dirname(os.path.abspath(__file__))
if _POLICY_DIR not in sys.path:
    sys.path.insert(0, _POLICY_DIR)

from dual_model import DualSimPolicy


def get_model(usr_args):
    return DualSimPolicy(usr_args)


def eval(TASK_ENV, model, observation):
    instruction = TASK_ENV.get_instruction()
    model.set_instruction(instruction)
    model.update_obs(observation)

    actions = model.get_action()
    for action in actions:
        TASK_ENV.take_action(action, action_type="ee")
        observation = TASK_ENV.get_obs()
        model.update_obs(observation)


def reset_model(model):
    model.reset()
