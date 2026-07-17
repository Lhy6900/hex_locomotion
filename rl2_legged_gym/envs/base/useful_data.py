import torch
import numpy as np
from rl2_legged_gym.data import SimData, RobotData
from rl2_legged_gym.managers.manager_term_cfg import RobotDataTerm

class TwoFootContact:
    def init(sim_data:SimData, robot_data:RobotData):
        num_foot = robot_data.feet_indices.shape[0]
        contact = torch.zeros(sim_data.num_envs, num_foot, 2, device=sim_data.device, dtype=torch.bool)
        return contact

    def reset(sim_data:SimData, robot_data:RobotData, env_ids, last_contact):
        last_contact[env_ids, :, :] = False
        return {}

    def compute(sim_data:SimData, robot_data:RobotData, last_contact):
        contact = (torch.norm(robot_data.contact_force[:, robot_data.feet_indices, 0:3], dim=2) > 1.).unsqueeze(-1)
        new_contact = torch.cat((last_contact[:, :, 1:], contact), dim=2)
        return new_contact

two_foot_contact = RobotDataTerm("last_contact", TwoFootContact.init, TwoFootContact.compute, TwoFootContact.reset)