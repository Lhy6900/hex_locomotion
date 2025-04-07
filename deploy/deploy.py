import os
import sys

current_file_path = os.path.abspath(__file__)
sys.path.append("/" + current_file_path.strip("deploy/deploy.py"))
from DreamWaQ.modules.actor_critic import ActorCriticWithSensorSimulator

import numpy as np
import torch

from controller.controller import BaseController
from config.hex_config import Config

class HexController(BaseController):
    def __init__(self, cfg: Config) -> None:
        super().__init__(cfg)
        self.obs_his = np.zeros((self.cfg.num_obs_his, self.cfg.num_obs))
        self.policy = ActorCriticWithSensorSimulator(
            num_obs=self.cfg.num_obs,
            num_privileged_obs=self.cfg.num_critic_obs,
            num_actions=self.cfg.num_actions,
            num_history=self.cfg.num_obs_his,
            activation="elu",
            actor_hidden_dims=[64, 64, 64],  # TODO 改从config读入
            # critic_hidden_dims=[64, 64, 64],  # TODO 改从config读入
            critic_hidden_dims=[1024, 512, 256],  # TODO 改从config读入
            state_estimation_type=[
                "base_force",
                "base_height",
                "base_lin_vel",
                "calf_angular_velocity",
                "calf_force",
                "calf_linear_velocity",
                "calf_position",
                "foot_angular_velocity",
                "foot_force",
                "foot_linear_velocity",
                "foot_position"
            ]
        )

        # loaded_dict = torch.load(self.cfg.model_path, map_location='mps', weights_only=True)
        loaded_dict = torch.load(self.cfg.model_path, map_location='cpu')
        self.policy.load_state_dict(loaded_dict['model_state_dict'])

        # print(sum([p.numel() for p in self.policy.sensor_simulator.parameters() if p.requires_grad]))

    def processing_observation(
            self,
            base_ang_vel,
            projected_gravity,
            gamepad_command,
            dof_pos,
            dof_vel,
            last_action
    ):
        if self.cfg.fixed_command:
            command = self.cfg.command
        else:
            command = gamepad_command

        # 相对位置
        obs_dof_pos = dof_pos - self.cfg.default_pos
        # TODO 这个地方必须CHECK 不同obs之间的顺序关系，可能shape是对的，但是顺序是错的
        obs = np.hstack(
            (
                last_action * self.cfg.obs_action_scale,
                base_ang_vel * self.cfg.obs_ang_vel_scale,
                command * self.cfg.obs_command_scale,
                obs_dof_pos * self.cfg.obs_dof_pos_scale,
                dof_vel * self.cfg.obs_dof_vel_scale,
                projected_gravity,
            )
        )

        obs = np.clip(obs, -self.cfg.clip_obs, self.cfg.clip_obs)
        self.obs_his = np.vstack((self.obs_his[1:, :], obs))

        return {'obs': obs, 'obs_history': self.obs_his}

    def processing_action(self, policy_output):
        action = policy_output
        action_scaled = action * self.cfg.action_scale
        action_scaled[[0, 3, 6, 9, 12, 15]] *= self.cfg.hip_action_scale

        # 恢复到绝对位置
        tar_dof_pos = action_scaled + self.cfg.default_pos

        return tar_dof_pos

    def load_policy(self, obs):
        obs_dict = {
            "obs": torch.as_tensor(obs["obs"], dtype=torch.float).unsqueeze(0),
            "obs_history": torch.as_tensor(obs["obs_history"], dtype=torch.float).unsqueeze(0)
        }

        action = self.policy.act_inference(obs_dict).squeeze(0)
        action = torch.clip(action, -self.cfg.clip_actions, self.cfg.clip_actions).to('cpu')
        action = action.detach().numpy()
        return action


if __name__ == '__main__':
    cfg = Config()  # 实例化Config
    con = HexController(cfg=cfg)
    con.run()
