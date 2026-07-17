import numpy as np


class Config:
    is_real = False  # real robot or not
    fixed_command = False  # True 则不使用手柄，使用下面的固定命令 False 使用手柄
    command = [0.0, 0, 0]
    # model_path = "./models/no_visual_no_dof_vel_no_pay_load/Apr12_14-30-04_HexMini/model_20000.pt"
    # model_path = "./models/visual/Apr12_14-29-26_HexMini/model_20000.pt"
    # model_path = "./models/visual_pay_load/Apr12_14-28-59_HexMini/model_20000.pt"
    model_path = "./models/visual_58_32_32_min_0.3/Apr14_23-25-13_HexMini/model_19500.pt"
    # model_path = "./models/terrain_1.3_speed_up_2/Apr18_16-42-09_HexMini/model_36500.pt"
    # model_path = "./models/visual_58_32_32_min_0.3/Apr17_14-50-42_HexMini/model_50000.pt"
    # model_path = "/Users/yangxuekang/PycharmProjects/rl2_legged_gym/logs/aga_dof_vel_no_vision/Apr20_16-06-45_HexMini/model_20000.pt"
    # model_path = "/Users/yangxuekang/PycharmProjects/rl2_legged_gym/logs/aga_max_dof_vel_vision/Apr20_16-07-33_HexMini/model_17500.pt"
    # model_path = "/Users/yangxuekang/PycharmProjects/rl2_legged_gym/logs/aga_dof_vel_vision/Apr20_16-07-17_HexMini/model_18000.pt"


    use_depth_img = True
    # TODO please make sure that: policy dt = mujoco_dt * mujoco_decimation,
    mujoco_dt = 0.005
    mujoco_decimation = 4

    # policy dt
    policy_dt = mujoco_dt * mujoco_decimation

    # kp & kd during stand up
    stand_kp = 50.0
    stand_kd = 1.0

    # kp & kd during walking
    kp = 20.
    kd = 0.5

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
    num_obs = 63  # 注意obs之间的顺序
    num_obs_his = 6
    num_critic_obs = 3 + 3 + 187 + 127  # com_displacement lin_vel, only for init
    num_actions = 18

    # obs scale
    obs_action_scale = 1.0  # changed
    obs_ang_vel_scale = 1.0
    obs_dof_vel_scale = 1.0
    obs_dof_pos_scale = 1.0
    obs_command_scale = np.array([1.0, 1.0, 1.0])

    # action scale
    action_scale = 0.5
    hip_action_scale = 0.25

    # clip parms
    clip_actions = 10.0
    clip_obs = 100.0

    class gamepad:
        vel_x_max = 1.0
        vel_y_max = 1.0
        vel_yaw_max = 1.0

    class sim:
        init_kp = 20
        init_kd = 0.5
        send_recv_lag = 1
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
