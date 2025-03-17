import torch
import numpy as np
from RL2_legged_gym.data import SimData, RobotData

def head_rotate(sim_data:SimData, robot_data:RobotData, cfg:dict):
    return torch.sum(torch.square(robot_data.dof_pos[:, 10:13]-robot_data.default_dof_pos[:, 10:13]), dim=1)

def ankle_limit(sim_data:SimData, robot_data:RobotData, cfg:dict):
    left_ankle_limit = -robot_data.dof_pos[:, 3] + 1.9 - 0.8 -0.2
    right_ankle_limit = -robot_data.dof_pos[:, 8] + 1.9 - 0.8 -0.2
    theta_left = (robot_data.dof_pos[:, 4] - left_ankle_limit).clip(min = 0.)
    theta_right = (robot_data.dof_pos[:, 9] - right_ankle_limit).clip(min = 0.)
    return theta_left + theta_right