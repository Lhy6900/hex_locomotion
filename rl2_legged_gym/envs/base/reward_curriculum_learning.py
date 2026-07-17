"""
@Author: Yang Xuekang
@E-mail: yangxuekang@sjtu.edu.cn
@Date  : 2024/12/18
"""

from rl2_legged_gym.data import SimData, RobotData
import torch

"""
此代码为实现课程学习的reward奖励函数（reward curriculum learning），
也就是随着机器人的性能表现，reward的计算方式会发生变化，
此处仅提供最为简单的实现，以供参考，
具体的实现请在此py自定义。
"""


class RewardWithCurriculum:
    def curriculum_tracking_lin_vel(sim_data: SimData, robot_data: RobotData, cfg: dict = {100: 0.5, 50: 0.75, 25: 1}):
        """
        This function is just an example of how to implement reward curriculum learning, before using this function,
        please implement how to get the cfg.

        @param sim_data: maybe simulation environment
        @param robot_data: data for reward computation
        @param cfg: significant, please ensure that the input cfg is a valid dictionary and that it has the correct way
         of retrieving values as the training progresses
        @return: reward with curriculum learning
        """

        # step 0. compute error
        lin_vel_error = torch.sum(
            torch.square(robot_data.command[:, :2] - robot_data.base_lin_vel[:, :2]),
            dim=1
        )
        sorted_keys = sorted(cfg.keys(), reverse=False)  # get keys

        # step 1. match sigma, depends on your method; the way to change the curriculum learning parameters is defined here.
        for key in sorted_keys:
            if torch.mean(lin_vel_error).item() < key:
                sigma = cfg[key]
                break
        else:
            sigma = cfg[sorted_keys[-1]]  # default sigma

        # step 2. compute reward using changed sigma
        return torch.exp(-lin_vel_error / sigma)
