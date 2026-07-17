"""
@Author: Yang Xuekang
@E-mail: yangxuekang@sjtu.edu.cn
@Date  : 2025/3/31
"""
import torch
import numpy as np
from rl2_legged_gym.data import SimData, RobotData
from rl2_legged_gym.managers.manager_term_cfg import RobotDataTerm


class FootContactBuffer:
    def init(sim_data: SimData, robot_data: RobotData):
        record_window = 100  # 保留100组历史值
        num_foot = robot_data.feet_indices.shape[0]
        contact_buffer = torch.zeros(sim_data.num_envs, num_foot, record_window, 2, device=sim_data.device,
                                     dtype=torch.bool)
        return contact_buffer

    def reset(sim_data: SimData, robot_data: RobotData, env_ids, contact_buffer):
        contact_buffer[env_ids, :, :, :] = False
        return {}

    def compute(sim_data: SimData, robot_data: RobotData, contact_buffer):
        contact_buffer = torch.concat((contact_buffer[:, :, 1:, :], robot_data.last_contact.unsqueeze(2)), dim=2)
        return contact_buffer


foot_contact_buffer = RobotDataTerm("foot_contact_buffer",
                                    FootContactBuffer.init,
                                    FootContactBuffer.compute,
                                    FootContactBuffer.reset)
