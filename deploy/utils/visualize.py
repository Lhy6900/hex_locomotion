#! python3
# -*- encoding: utf-8 -*-
'''
@File    :   visualize.py
@Time    :   2023/08/02 13:45:38
@Author  :   Cao Zhanxiang 
@Version :   1.0
@Contact :   caozx1110@163.com
@License :   (C)Copyright 2023
@Desc    :   None
'''
import matplotlib.pyplot as plt
import numpy as np

def plot_dof_pos(dof_pos_list, tar_dof_pos_list):
    plt.figure(figsize=(20, 15))
    
    for i in range(0, 12):
        plt.subplot(2, 2, i // 3 + 1)
        plt.plot(dof_pos_list[:, i], label=f"dof_pos_{i}")
        # plt.plot(dof_vel_list[:, i], label=f"dof_vel_{i}")
        plt.plot(tar_dof_pos_list[:, i], label=f"tar_dof_pos_{i}")
        plt.grid()
        plt.legend()
        plt.xlabel(f't/step')
        plt.title("dof's curve")
    
    plt.savefig('./data/dof_curve.png', dpi=200)
    
def plot_dof_vel(dof_vel_list):
    plt.figure(figsize=(20, 15))
    
    for i in range(0, 12):
        plt.subplot(2, 2, i // 3 + 1)
        plt.plot(dof_vel_list[:, i], label=f"dof_vel_{i}")
        plt.grid()
        plt.legend()
        plt.xlabel(f't/step')
        plt.title("dof's vel curve")
    
    plt.savefig('./data/dof_vel_curve.png', dpi=200)
    
def plot_base(base_lin_vel_list, base_ang_vel_list, base_quat_list, foot_contact_list):
    plt.figure(figsize=(20, 15))
    plt.subplot(2, 2, 1)
    for i in range(0, 3):
        plt.plot(base_lin_vel_list[:, i], label=f"base_lin_vel_{i}")
        plt.grid()
        plt.legend()
        plt.xlabel(f't/step')
        plt.title("base's lin vel curve")
    
    plt.subplot(2, 2, 2)
    for i in range(0, 3):
        plt.plot(base_ang_vel_list[:, i], label=f"base_ang_vel_{i}")
        plt.grid()
        plt.legend()
        plt.xlabel(f't/step')
        plt.title("base's ang vel curve")
    
    plt.subplot(2, 2, 3)
    for i in range(0, 3):
        plt.plot(base_quat_list[:, i], label=f"base_rot_{i}")
        plt.grid()
        plt.legend()
        plt.xlabel(f't/step')
        plt.title("base's rot curve")
    
    plt.subplot(2, 2, 4)
    for i in range(0, 4):
        plt.plot(foot_contact_list[:, i], label=f"foot_contact_{i}")
        plt.grid()
        plt.legend()
        plt.xlabel(f't/step')
        plt.title("foot's contact curve")
        
    plt.savefig('./data/base_curve.png', dpi=200)
    
    
def plot_command(command_list, base_lin_vel_list, base_ang_vel_list):
    plt.figure(figsize=(20, 15))
    plt.subplot(3, 1, 1)
    plt.plot(command_list[:, 0], label=f"command_x")
    print(command_list[:, 0].shape)
    plt.plot(base_lin_vel_list[:, 0], label=f"base_lin_vel_x")
    plt.grid()
    plt.legend()
    plt.xlabel(f't/step')
    plt.title("x's curve")
    
    plt.subplot(3, 1, 2)
    plt.plot(command_list[:, 1], label=f"command_y")
    plt.plot(base_lin_vel_list[:, 1], label=f"base_lin_vel_y")
    plt.grid()
    plt.legend()
    plt.xlabel(f't/step')
    plt.title("y's curve")
    
    plt.subplot(3, 1, 3)
    plt.plot(command_list[:, 2], label=f"command_z")
    plt.plot(base_ang_vel_list[:, 2], label=f"base_ang_vel_z")
    plt.grid()
    plt.legend()
    plt.xlabel(f't/step')
    plt.title("z's curve")
    
    plt.savefig('./data/command_curve.png', dpi=200)
    
def plot_action(action_list):
    plt.figure(figsize=(20, 15))
    
    for i in range(0, 12):
        plt.subplot(2, 2, i // 3 + 1)
        plt.plot(action_list[:, i], label=f"action_{i}")
        plt.grid()
        plt.legend()
        plt.xlabel(f't/step')
        plt.title("action's curve")
    
    plt.savefig('./data/action_curve.png', dpi=200)
    
def plot_dof_torque(torque_list):
    plt.figure(figsize=(20, 15))
    
    for i in range(0, 12):
        plt.subplot(2, 2, i // 3 + 1)
        plt.plot(torque_list[:, i], label=f"torque_{i}")
        plt.grid()
        plt.legend()
        plt.xlabel(f't/step')
        plt.title("action's curve")
    
    plt.savefig('./data/torque_curve.png', dpi=200)
    
def plot_pose_z(pose_z_list):
    plt.figure()
    
    plt.plot(pose_z_list)
    plt.grid()
    plt.legend()
    plt.xlabel(f't/step')
    plt.title("pose z's curve")
    plt.savefig('./data/pose_z.png', dpi=200)
    
def visualize_helper(logger):
    dof_pos_list = np.array(logger['dof_pos'])
    dof_vel_list = np.array(logger['dof_vel'])
    tar_dof_pos_list = np.array(logger['action'])
    # base_lin_vel_list = np.stack(
    #     [logger['base_vel_x'],
    #     logger['base_vel_y'],
    #     logger['base_vel_z']], axis=-1)
    
    base_ang_vel_list = np.stack(
        [logger['base_ang_vel'][:, 0],
        logger['base_ang_vel'][:, 1],
        logger['base_ang_vel'][:, 2]], axis=-1)
    
    base_quat_list = np.array(logger['base_quat'])
    command_list = np.stack(
        [
        0.5,
        0,
        0
        ], axis=-1
    )
    foot_contact_list = np.array(logger['foot_contact'])
    action_list = np.array(logger['action'])
    torque_list = np.array(logger['dof_torque'])
    print(dof_pos_list.shape)
    print(dof_vel_list.shape)
    print(tar_dof_pos_list.shape)
    # print(base_lin_vel_list.shape)
    print(base_ang_vel_list.shape)
    print(base_quat_list.shape)
    print(command_list.shape)
    print(foot_contact_list.shape)
    ## 1 step = 0.02, 1s = 50 step
    start_step = 0
    end_step = 100000 if len(dof_pos_list) > 100000 else len(dof_pos_list)
    plot_dof_pos(dof_pos_list[start_step:end_step], tar_dof_pos_list[start_step:end_step])
    plot_dof_vel(dof_vel_list[start_step:end_step])
    # plot_base(base_lin_vel_list[start_step:end_step], base_ang_vel_list[start_step:end_step], base_quat_list[start_step:end_step], foot_contact_list[start_step:end_step])
    # plot_command(command_list[start_step:end_step], base_lin_vel_list[start_step:end_step], base_ang_vel_list[start_step:end_step])
    plot_action(action_list[start_step:end_step])
    plot_dof_torque(torque_list[start_step:end_step])
    # plot_pose_z(pose_z_list[start_step:end_step])
    

if __name__ == '__main__':
    pass