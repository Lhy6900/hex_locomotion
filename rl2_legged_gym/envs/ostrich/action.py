import torch
import numpy as np
from RL2_legged_gym.data import SimData, RobotData

def P_control_with_ankle_limit(sim_data:SimData, robot_data:RobotData, target, kp, kd):
    joint_pos_target = target + robot_data.default_dof_pos
    torque = robot_data.p_gain * kp * (joint_pos_target - robot_data.dof_pos + robot_data.motor_offset) \
             - robot_data.d_gain * kd * robot_data.dof_vel
    torque = torque * robot_data.motor_strength
    torque = torch.clip(torque, -robot_data.dof_props["effort"], robot_data.dof_props["effort"])

    left_ankle_limit = -robot_data.dof_pos[:, 3] + 1.9 - 0.8 -0.2
    right_ankle_limit = -robot_data.dof_pos[:, 8] + 1.9 - 0.8 -0.2
    theta_left = (robot_data.dof_pos[:, 4] - left_ankle_limit).clip(min = 0.)
    theta_right = (robot_data.dof_pos[:, 9] - right_ankle_limit).clip(min = 0.)
    k = 1000.
    torque[:, 4] -= theta_left * k
    torque[:, 9] -= theta_right * k
    return torque