"""
@Author: Yang Xuekang
@E-mail: yangxuekang@sjtu.edu.cn
@Date  : 2025/1/14
"""
import torch
from rl2_legged_gym.data import SimData, RobotData


class hex_reward:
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

    def reward_gait(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # encourage 1,3,5 2,4,6 leg movements are same
        leg_1_actions = robot_data.action[:, :3]
        leg_2_actions = robot_data.action[:, 3:6]
        leg_3_actions = robot_data.action[:, 6:9]
        leg_4_actions = robot_data.action[:, 9:12]
        leg_5_actions = robot_data.action[:, 12:15]
        leg_6_actions = robot_data.action[:, 15:]
        return torch.sum(torch.square(leg_1_actions - leg_3_actions), dim=1) + torch.sum(
            torch.square(leg_1_actions - leg_5_actions), dim=1) \
            + torch.sum(torch.square(leg_2_actions - leg_4_actions), dim=1) + torch.sum(
                torch.square(leg_2_actions - leg_6_actions), dim=1) \
            + torch.sum(torch.square(leg_6_actions - leg_4_actions), dim=1) + torch.sum(
                torch.square(leg_3_actions - leg_5_actions), dim=1)
