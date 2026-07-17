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
import os

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.gridspec as gridspec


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


def hex_visualize_all(path, exp_name):
    dof_pos = np.load(path)["dof_pos"]
    dof_vel = np.load(path)["dof_vel"]
    base_quat = np.load(path)["base_quat"]
    actions = np.load(path)["action"]
    dof_torque = np.load(path)["dof_torque"]
    base_angle = np.load(path)["base_angle"]
    base_ang_vel = np.load(path)["base_ang_vel"]
    cmd = np.load(path)["cmd"]

    fig = plt.figure(figsize=(60, 120), dpi=200)

    gs_main = gridspec.GridSpec(6, 1, figure=fig, height_ratios=[3, 1, 3, 3, 2, 2], hspace=0.8)

    fig.text(0.5, 0.95, f"{exp_name}",
             ha='center', fontsize=50, fontweight='bold')

    # %% Figure 1: DOF & Actions
    gs_fig1 = gridspec.GridSpecFromSubplotSpec(3, 6, subplot_spec=gs_main[0], hspace=0.4)
    for i in range(18):
        row, col = divmod(i, 6)
        ax = fig.add_subplot(gs_fig1[row, col])
        ax.plot(actions[:, i], label=f'Action {i}', alpha=0.7)
        ax.plot(dof_pos[:, i], label=f'DOF Pos {i}', alpha=0.7)
        titles = {0: "Hip", 1: "Thigh", 2: "Calf"}
        leg_num = row * 2 + 2 if col % 6 > 2 else row * 2 + 1
        ax.set_title(f'Leg{leg_num} {titles[i % 3]}', fontsize=12)
        ax.legend(loc=0, fontsize=8)
    fig.text(0.5, 0.90, "Figure 1: DOD Position & Action Changes",
             ha='center', fontsize=30, fontweight='bold')

    # # %% Figure 2: CMD
    ax2 = fig.add_subplot(gs_main[1])
    time = np.arange(cmd.shape[0])
    ax2.plot(time, cmd[:, 0], label="X Velocity", alpha=0.7)
    ax2.plot(time, cmd[:, 1], label="Y Velocity", alpha=0.7)
    ax2.plot(time, cmd[:, 2], label="Yaw", alpha=0.7)
    ax2.set_xlabel("Time Steps")
    ax2.set_ylabel("Value")
    ax2.legend(loc=0)
    fig.text(0.5, 0.722, "Figure 2: CMD over Time",
             ha='center', fontsize=30, fontweight='bold')

    # %% Figure 3: DOF Velocity
    gs_fig3 = gridspec.GridSpecFromSubplotSpec(3, 6, subplot_spec=gs_main[2], hspace=0.4)
    for i in range(18):
        row, col = divmod(i, 6)
        ax = fig.add_subplot(gs_fig3[row, col])
        ax.plot(dof_vel[:, i], label=f'DOF Vel {i}', alpha=0.7)
        titles = {0: "Hip", 1: "Thigh", 2: "Calf"}
        leg_num = row * 2 + 2 if col % 6 > 2 else row * 2 + 1
        ax.set_title(f'Leg{leg_num} {titles[i % 3]}', fontsize=12)
        ax.legend(loc=0, fontsize=8)
    fig.text(0.5, 0.63, "Figure 3: DOF Velocity Changes",
             ha='center', fontsize=30, fontweight='bold')

    # %% Figure 4: DOF Torque
    gs_fig4 = gridspec.GridSpecFromSubplotSpec(3, 6, subplot_spec=gs_main[3], hspace=0.4)
    for i in range(18):
        row, col = divmod(i, 6)
        ax = fig.add_subplot(gs_fig4[row, col])
        ax.plot(dof_torque[:, i], label=f'DOF Torque {i}', alpha=0.7)
        titles = {0: "Hip", 1: "Thigh", 2: "Calf"}
        leg_num = row * 2 + 2 if col % 6 > 2 else row * 2 + 1
        ax.set_title(f'Leg{leg_num} {titles[i % 3]}', fontsize=12)
        ax.legend(loc=0, fontsize=8)
    fig.text(0.5, 0.47, "Figure 4: DOF Torque Changes",
             ha='center', fontsize=30, fontweight='bold')

    # %% Figure 5: Base Angle
    ax5 = fig.add_subplot(gs_main[4])
    time = np.arange(base_angle.shape[0])
    ax5.plot(time, base_angle[:, 0], label="Roll", alpha=0.7)
    ax5.plot(time, base_angle[:, 1], label="Pitch", alpha=0.7)
    ax5.plot(time, base_angle[:, 2], label="Yaw", alpha=0.7)
    ax5.set_xlabel("Time Steps")
    ax5.set_ylabel("rad")
    ax5.legend(loc=0)
    fig.text(0.5, 0.308, "Figure 5: Base Angle",
             ha='center', fontsize=30, fontweight='bold')

    # %% Figure 6: Base Angle Velocity
    ax6 = fig.add_subplot(gs_main[5])
    time = np.arange(base_ang_vel.shape[0])
    ax6.plot(time, base_ang_vel[:, 0], label="Roll", alpha=0.7)
    ax6.plot(time, base_ang_vel[:, 1], label="Pitch", alpha=0.7)
    ax6.plot(time, base_ang_vel[:, 2], label="Yaw", alpha=0.7)
    ax6.set_xlabel("Time Steps")
    ax6.set_ylabel("rad/s")
    ax6.legend(loc=0)
    fig.text(0.5, 0.18, "Figure 6: Base Angle Velocity",
             ha='center', fontsize=30, fontweight='bold')

    plt.tight_layout()
    plt.show()


def visualize_model_weights(model, step=None, save_dir=None, prefix=""):
    """
    可视化 PyTorch 模型每一层的权重分布（类似 wandb.watch）

    Args:
        model: PyTorch 的 nn.Module
        step: 当前训练步数，用于保存图像时命名
        save_dir: 如果指定，则保存所有图片到该目录下
        prefix: 图片文件名的前缀
    """
    for name, param in model.named_parameters():
        if param.requires_grad:
            data = param.detach().cpu().flatten().numpy()
            plt.figure(figsize=(6, 4))
            plt.hist(data, bins=100, alpha=0.75)
            plt.title(f"{name} | mean={data.mean():.4f}, std={data.std():.4f}")
            plt.xlabel("Weight value")
            plt.ylabel("Frequency")
            plt.grid(True)

            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                step_str = f"_step{step}" if step is not None else ""
                filename = os.path.join(save_dir, f"{prefix}{name.replace('.', '_')}{step_str}.png")
                plt.savefig(filename)
                plt.close()
            else:
                plt.show()


if __name__ == '__main__':
    # hex_visualize_all(path="/Users/yangxuekang/PycharmProjects/rl2_legged_gym/deploy/data/2025-04-03-13-26-06.npz", exp_name="model_20000_map_state_true_and_estimation_old_3_3_no_pos")
    # hex_visualize_all(path="/Users/yangxuekang/PycharmProjects/rl2_legged_gym/deploy/data/2025-04-03-13-26-06.npz", exp_name="2025-04-03-13-26-06 model_20000_map_state_true_and_estimation_old_3_3_no_pos")
    hex_visualize_all(path="/hex_deploy/data/2025-04-03-13-33-52.npz",
                      exp_name="2025-04-03-13-33-52 model_20000_map_state_true_and_estimation_old_3_3_no_pos")
    # visualize_all("/Users/yangxuekang/PycharmProjects/rl2_legged_gym/deploy/data/nianqiankp20kd0.75.npz")
    # plot_action("/Users/yangxuekang/PycharmProjects/rl2_legged_gym/deploy/data/kp20_kd0.75.npz")
