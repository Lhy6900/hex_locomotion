from rl2_legged_gym.utils import Logger
import numpy as np
import torch
import os
import cv2


def play_policy(policy, env, video_path=None, robot_index=10, joint_index=2):
    logger = Logger(env.dt)
    stop_state_log = 1000  # number of steps before plotting states

    obs_dict = env.get_observations()  # TODO: check, is this correct on the first step?
    cmd_list = [1.0, 0, 0]
    if video_path != None:
        env.record(video_path, f"play_{cmd_list}.mp4", env.max_episode_length)
    with torch.inference_mode():
        while True:
            for i in range(64):
                # fake_img = torch.ones_like(obs_dict["depth_img"]) * -0.5
                obs_dict["obs"][i][21:24] = torch.tensor(cmd_list)
                # obs_dict["depth_img"] = fake_img
            # obs_dict["obs"][:][21:24] = torch.tensor(cmd_list)
            actions = policy.act_inference(obs_dict)
            obs_dict, rewards, dones, infos = env.step(actions.detach())

        # for i in range(2 * int(env.max_episode_length)):
        #     obs_dict["obs"][0][21:24] = torch.tensor(cmd_list)
        #     actions = policy.act_inference(obs_dict)
        #     obs_dict, rewards, dones, infos = env.step(actions.detach())
        #
        #     if i < stop_state_log:
        #         logger.log_states(
        #             {
        #                 'dof_pos': env.robot_data.dof_pos[robot_index].cpu().numpy(),
        #                 'dof_vel': env.robot_data.dof_vel[robot_index].cpu().numpy(),
        #                 'dof_torque': env.robot_data.torque[robot_index].cpu().numpy(),
        #                 'command': env.robot_data.command[robot_index].cpu().numpy(),
        #                 'base_lin_vel': env.robot_data.base_lin_vel[robot_index].cpu().numpy(),
        #                 'gravity_vec': env.robot_data.projected_gravity[robot_index].cpu().numpy(),
        #                 'base_ang_vel': env.robot_data.base_ang_vel[robot_index].cpu().numpy(),
        #                 'action': actions[robot_index].cpu().numpy(),
        #             }
        #         )
        #
        #     elif i == stop_state_log:
        #         logger.plot_states()
        #         print("plotting states")
