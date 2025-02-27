import numpy as np


class Config:
    is_real = False  # real robot or not
    fixed_command = False  # True 则不使用手柄，使用下面的固定命令 False 使用手柄
    command = [0, 0, 0]
    model_path = "./models/pure_ppo/model_20000.pt"

    # control params
    dt = 0.005
    decimation = 4
    # kp & kd during stand up
    stand_kp = 50.0
    stand_kd = 1.0
    # kp & kd during walking
    kp = 20.
    kd = 0.75

    lag_step = 1  # 1 is no lag

    # FL FR ML MR RL RR - Hip Thigh Calf
    # default pos -> 站立时候的默认位置，也就是isaac gym里的初始位置
    default_pos = np.array([
        0.00, 0.72, -1.4,
        0.00, 0.72, -1.4,
        0.00, 0.72, -1.4,
        0.00, 0.72, -1.4,
        0.00, 0.72, -1.4,
        0.00, 0.72, -1.4
    ])

    # obs num
    num_obs = 66  # 注意obs之间的顺序
    num_obs_his = 6
    num_critic_obs = 3 + 3  # com_displacement lin_vel, only for init
    num_actions = 18

    # obs scale
    obs_action_scale = 0.25  # changed
    obs_ang_vel_scale = 0.25
    obs_lin_vel_scale = 1.0
    obs_dof_vel_scale = 0.05
    obs_dof_pos_scale = 1.0
    obs_command_scale = np.array([2.0, 2.0, 0.25])

    # action scale
    action_scale = 0.25
    hip_action_scale = 0.5

    # clip parms
    clip_actions = 10.0
    clip_obs = 100.0

    class gamepad:
        vel_x_max = 1.0
        vel_y_max = 0.5
        vel_yaw_max = 0.5

    class sim:
        init_kp = 10.0
        init_kd = 0.
        send_recv_lag = 2  # at rl frequency
        xml_path = '../resources/robots/mini_hex_v2_20250117/mujoco/scene_miniHex_v2.xml'
        # init_pos -> 蹲着的时候的pos
        init_pos = np.array([
            0.00, 1.44, -2.8,
            0.00, 1.44, -2.8,
            0.00, 1.44, -2.8,
            0.00, 1.44, -2.8,
            0.00, 1.44, -2.8,
            0.00, 1.44, -2.8
        ])
