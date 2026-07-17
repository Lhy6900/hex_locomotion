"""
@Author: Yang Xuekang
@E-mail: yangxuekang@sjtu.edu.cn
@Date  : 2025/1/14
"""
import numpy as np
import torch
from rl2_legged_gym.data import SimData, RobotData
from rl2_legged_gym.envs.hex.useful_data import foot_contact_buffer


class hex_reward:
    def reward_action_smoothness_1(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # 一阶差分平滑奖励
        # Penalize changes in actions
        diff = torch.square(
            robot_data.action[:, :sim_data.num_actions] - robot_data.last_action[:, :sim_data.num_actions]
        )

        diff = diff * (robot_data.last_action[:, :sim_data.num_actions] != 0)  # ignore first step

        return torch.sum(diff, dim=1)

    def reward_action_smoothness_2(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # 二阶差分平滑奖励
        # Penalize changes in actions
        diff = torch.square(
            robot_data.action[:, :sim_data.num_actions]
            - 2 * robot_data.last_action[:, :sim_data.num_actions]
            + robot_data.last_last_action[:, :sim_data.num_actions]
        )

        diff = diff * (robot_data.last_action[:, :sim_data.num_actions] != 0)  # ignore first step
        diff = diff * (robot_data.last_last_action[:, :sim_data.num_actions] != 0)  # ignore second step

        return torch.sum(diff, dim=1)

    def reward_3_3_synchronize(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # encourage 1,4,5 2,3,6 leg movements are same
        leg_1_actions = robot_data.action[:, :3]
        leg_2_actions = robot_data.action[:, 3:6]
        leg_3_actions = robot_data.action[:, 6:9]
        leg_4_actions = robot_data.action[:, 9:12]
        leg_5_actions = robot_data.action[:, 12:15]
        leg_6_actions = robot_data.action[:, 15:]

        error_sum = \
            torch.sum(torch.square(leg_1_actions - leg_4_actions), dim=1) + \
            torch.sum(torch.square(leg_1_actions - leg_5_actions), dim=1) + \
            torch.sum(torch.square(leg_4_actions - leg_5_actions), dim=1) + \
            torch.sum(torch.square(leg_2_actions - leg_3_actions), dim=1) + \
            torch.sum(torch.square(leg_2_actions - leg_6_actions), dim=1) + \
            torch.sum(torch.square(leg_3_actions - leg_6_actions), dim=1)

        return error_sum
        # sigma = cfg.get("sigma", 0.25)
        # return torch.exp(-error_sum / sigma)

    def reward_joint_power_coefficient_variation(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Using the coefficient of variation to measure the power load variation of six legs, with the power of a single leg as the unit.
        r = torch.clamp(robot_data.dof_vel * robot_data.torque, min=0.0)

        leg_powers = torch.stack([
            r[:, 0:3].sum(dim=1),
            r[:, 3:6].sum(dim=1),
            r[:, 6:9].sum(dim=1),
            r[:, 9:12].sum(dim=1),
            r[:, 12:15].sum(dim=1),
            r[:, 15:18].sum(dim=1)
        ], dim=1)

        mean_power = torch.mean(leg_powers)
        std_power = torch.std(leg_powers, unbiased=True)
        cv = std_power / mean_power

        return cv

    def reward_contact_coefficient_variation(sim_data: SimData, robot_data: RobotData, cfg: dict):
        contact_filt = torch.logical_or(
            robot_data.foot_contact_buffer[:, :, :, 0],
            robot_data.foot_contact_buffer[:, :, :, 1]
        ).sum(dim=2).float()

        mean_contact = torch.mean(contact_filt)
        std_power = torch.std(contact_filt, unbiased=True)
        if mean_contact:
            cv = std_power / mean_contact
        else:
            cv = 1

        return cv

    def brisk_pace(sim_data: SimData, robot_data: RobotData, cfg: dict):
        return torch.norm(robot_data.contact_force[:, robot_data.feet_indices, 2], dim=-1)

    def reward_3_3_contact_ground(sim_data: SimData, robot_data: RobotData, cfg: dict):
        contact_filt = torch.logical_or(robot_data.last_contact[:, :, 0], robot_data.last_contact[:, :, 1])
        # 第一种情况: 索引 0, 3, 4 着地，索引 1, 2, 5 腾空
        condition1 = torch.all(contact_filt[:, [0, 3, 4]], dim=1) & ~torch.any(contact_filt[:, [1, 2, 5]], dim=1)
        # 第二种情况: 索引 1, 2, 5 着地，索引 0, 3, 4 腾空
        condition2 = torch.all(contact_filt[:, [1, 2, 5]], dim=1) & ~torch.any(contact_filt[:, [0, 3, 4]], dim=1)
        # 给予奖励
        reward = (condition1 | condition2).float()
        return reward

    def reward_3_3(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # stand still -> all foot contact ground
        contact_filt = torch.logical_or(robot_data.last_contact[:, :, 0], robot_data.last_contact[:, :, 1])
        reward_all_foot_on_ground = 1 * torch.all(contact_filt[:, :], dim=1)

        # pace -> gentle contact
        reward_3_3_contact_ground = hex_reward.reward_3_3_contact_ground(sim_data, robot_data, cfg)
        reward_3_3_brisk_pace = - 0.01 * hex_reward.brisk_pace(sim_data, robot_data, cfg)

        cmd_norm = torch.norm(robot_data.command[:, :2], dim=1)

        reward = torch.where(cmd_norm < 0.1, reward_all_foot_on_ground,
                             reward_3_3_contact_ground + reward_3_3_brisk_pace)

        return reward

    def reward_pose(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Stay close to the default pose.
        device = robot_data.dof_pos.device
        weight = cfg.get('weight', [1.0, 1.0, 1.0])
        weight = torch.tensor(weight * 6).to(device)
        return torch.exp(
            -torch.sum(torch.square(robot_data.dof_pos - robot_data.default_dof_pos) * weight, dim=1))
