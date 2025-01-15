"""
@Author: Yang Xuekang
@E-mail: yangxuekang@sjtu.edu.cn
@Date  : 2025/1/14
"""
import torch
from rl2_legged_gym.data import SimData, RobotData

# TODO 差分平滑奖励
def reward_action_smoothness_1(sim_data: SimData, robot_data: RobotData, cfg: dict):
    # Penalize changes in actions
    diff = torch.square(
        robot_data.joint_pos_target[:, :robot_data.num_actuated_dof]
        - robot_data.last_joint_pos_target[:, :robot_data.num_actuated_dof]
    )

    diff = diff * (robot_data.last_actions[:, :robot_data.num_dof] != 0)  # ignore first step
    return torch.sum(diff, dim=1)


def reward_action_smoothness_2(sim_data: SimData, robot_data: RobotData, cfg: dict):
    pass
    # Penalize changes in actions
    diff = torch.square(
        robot_data.joint_pos_target[:, :robot_data.num_actuated_dof]
        - 2 * robot_data.last_joint_pos_target[:, :robot_data.num_actuated_dof]
        + robot_data.last_last_joint_pos_target[:, :robot_data.num_actuated_dof]
    )

    diff = diff * (robot_data.last_actions[:, :robot_data.num_dof] != 0)  # ignore first step
    diff = diff * (robot_data.last_last_actions[:, :robot_data.num_dof] != 0)  # ignore second step
    return torch.sum(diff, dim=1)
