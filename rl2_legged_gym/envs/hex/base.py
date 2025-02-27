"""
@Author: Yang Xuekang
@E-mail: yangxuekang@sjtu.edu.cn
@Date  : 2025/1/14
"""

from rl2_legged_gym import LEGGED_GYM_ROOT_DIR
from rl2_legged_gym.managers.manager_term_cfg import *
from rl2_legged_gym.data import SimData
from rl2_legged_gym.rl_env_cfg import ManagerBasedRLEnvCfg
from rl2_legged_gym.envs.hex import *
from rl2_legged_gym.utils.terrain import Terrain
from rl2_legged_gym.envs.base import *
from rl2_legged_gym.envs.hex.reward import *


class HexSimData(SimData):
    class terrain(SimData.terrain):
        # mesh_type = 'plane'
        mesh_type = 'trimesh'

    class asset(SimData.asset):
        # file = f"{LEGGED_GYM_ROOT_DIR}/resources/robots/mini_hex_v2_20250117/urdf/mini_hex_v2.urdf"
        file = f"{LEGGED_GYM_ROOT_DIR}/resources/robots/mini_hex_v2_20250117/urdf/mini_hex_v2_with_foot.urdf"
        name = "hex_mini"  # actor name
        foot_name = ["foot"]  # name of the feet bodies, used to index body state and contact force tensors
        calf_name = ["calf"]  # 为什么用calf来算接触力？因为new hex的urdf绑定上foot，isaac gym内部有bug，暂时绑定在calf上
        penalize_contacts_on = ["calf", "thigh", "hip"]  # > 0.1
        terminate_after_contacts_on = ["trunk"]  # > 1
        self_collisions = 0  # 1 to disable, 0 to enable...bitwise filter

    class init_state(SimData.init_state):
        pos = [0.0, 0.0, 0.38]  # x,y,z [m]
        rot = [0.0, 0.0, 0.0, 1.0]  # x,y,z,w [quat]
        lin_vel = [0.0, 0.0, 0.0]  # x,y,z [m/s]
        ang_vel = [0.0, 0.0, 0.0]  # x,y,z [rad/s]

        # = target angles [rad] when action = 0.0
        # legs sequence: FL FR ML MR RL RR
        default_joint_angles = {
            'joint_front_left_abad': 0.0,
            'joint_front_left_thigh_pitch': 0.72,
            'joint_front_left_calf_pitch': -1.4,

            'joint_front_right_abad': 0.0,
            'joint_front_right_thigh_pitch': 0.72,
            'joint_front_right_calf_pitch': -1.4,

            'joint_mid_left_abad': 0.0,
            'joint_mid_left_thigh_pitch': 0.72,
            'joint_mid_left_calf_pitch': -1.4,

            'joint_mid_right_abad': 0.0,
            'joint_mid_right_thigh_pitch': 0.72,
            'joint_mid_right_calf_pitch': -1.4,

            'joint_rear_left_abad': 0.0,
            'joint_rear_left_thigh_pitch': 0.72,
            'joint_rear_left_calf_pitch': -1.4,

            'joint_rear_right_abad': 0.0,
            'joint_rear_right_thigh_pitch': 0.72,
            'joint_rear_right_calf_pitch': -1.4,
        }

    decimation = 4
    num_actions = 18
    num_envs = 8192
    headless = True
    device = "cuda:1"


class Reward:
    tracking_lin_vel = RewardTerm(basic_reward.tracking_lin_vel, 1.0, {"sigma": 0.25})
    tracking_ang_vel = RewardTerm(basic_reward.tracking_ang_vel, 0.5, {"sigma": 0.25})
    lin_vel_z = RewardTerm(basic_reward.lin_vel_z, -2.0)
    ang_vel_xy = RewardTerm(basic_reward.ang_vel_xy, -0.2)
    orientation = RewardTerm(basic_reward.orientation, -0.5)
    dof_acc = RewardTerm(basic_reward.dof_acc, -2.5e-7)  # 加速度
    pos_limit = RewardTerm(basic_reward.dof_pos_limits, -5.0)
    body_height = RewardTerm(basic_reward.base_height, -2.0)
    collision = RewardTerm(basic_reward.collision, -3e-2)
    termination = RewardTerm(basic_reward.termination, -1e-7)
    gait = RewardTerm(hex_reward.reward_gait, weight=-5e-2)
    action_smoothness_1 = RewardTerm(hex_reward.reward_action_smoothness_1, -0.01)  # 一阶平滑
    action_smoothness_2 = RewardTerm(hex_reward.reward_action_smoothness_2, -0.01)  # 二阶平滑
    # TODO
    # feet_air_time = RewardTerm(basic_reward.feet_air_time, weight=0.05)
    # feet_slip = RewardTerm(basic_reward.feet_slip, weight=-0.05)


# Actor Ovservations
lin_vel = ObservationTerm(basic_obs.base_lin_vel, noise=noise.uniform_noise(min=0.5, max=0.5), scale=1.0)  # IMU 3
ang_vel = ObservationTerm(basic_obs.base_ang_vel, noise=noise.uniform_noise(min=0.5, max=0.5), scale=1.0)  # 3
proj_gravity = ObservationTerm(basic_obs.projected_gravity, noise=noise.uniform_noise(min=0.5, max=0.5), scale=1.0)  # 3
dof_pos = ObservationTerm(basic_obs.dof_pos, noise=noise.uniform_noise(min=0.5, max=0.5), scale=1.0)  # dof feedback 18
dof_vel = ObservationTerm(basic_obs.dof_vel, noise=noise.uniform_noise(min=0.5, max=0.5), scale=1.0)  # 18
actions = ObservationTerm(basic_obs.action, scale=1.0)  # actor output 18
cmd = ObservationTerm(basic_obs.command, scale=torch.tensor([1.0, 1.0, 1.0]))  # command 3
obs_his = ObservationTerm(basic_obs.obs_history, scale=1.0, cfg={"num_his": 6, "num_obs": 66})  # history 3*3+18*3+3=66

# State Estimation -> Ground Truth
# base
base_ang_vel = ObservationTerm(basic_obs.base_ang_vel, scale=1.0)
base_force = ObservationTerm(hex_obs.base_force, scale=1.0)
base_height = ObservationTerm(basic_obs.base_height, scale=1.0)
base_lin_vel = ObservationTerm(basic_obs.base_lin_vel, scale=1.0)
# calf
calf_ang_vel = ObservationTerm(hex_obs.calf_angular_velocity, scale=1.0)
calf_force = ObservationTerm(hex_obs.calf_force, scale=1.0)
calf_lin_vel = ObservationTerm(hex_obs.calf_linear_velocity, scale=1.0)
calf_position = ObservationTerm(hex_obs.calf_position, scale=1.0)
# foot
foot_ang_vel = ObservationTerm(hex_obs.foot_angular_velocity, scale=1.0)
foot_force = ObservationTerm(hex_obs.foot_force, scale=1.0)
foot_lin_vel = ObservationTerm(hex_obs.foot_linear_velocity, scale=1.0)
foot_position = ObservationTerm(hex_obs.foot_position, scale=1.0)

# Critic Observations
privileged_com_displacement = ObservationTerm(basic_obs.com_displacement)
privileged_lin_vel = ObservationTerm(basic_obs.base_lin_vel)


class Observation:
    # TODO 必须注意，一个obs group里面的顺序是按照首字母排序的
    obs = ObservationGroup(lin_vel, ang_vel, proj_gravity, dof_pos, dof_vel, actions, cmd)
    obs_history = ObservationGroup(obs_his)
    state_estimation = ObservationGroup(
        # 现在支持的状态估计量
        base_ang_vel,
        base_force,
        base_height,
        base_lin_vel,
        calf_ang_vel,
        calf_force,
        calf_lin_vel,
        calf_position,
        foot_ang_vel,
        foot_force,
        foot_lin_vel,
        foot_position
    )
    privileged_obs = ObservationGroup(privileged_com_displacement, privileged_lin_vel)

    print(
        f"obs sequence:\n\tactor observation{sorted([key for key in obs.__dict__.keys() if key != 'concatenate_terms'])}\n\t"
        f"state_estimation_obs (already supported):{sorted([key for key in state_estimation.__dict__.keys() if key != 'concatenate_terms'])}\n\t"
        f"privileged_obs:{sorted([key for key in privileged_obs.__dict__.keys() if key != 'concatenate_terms'])}")


class Event:
    random_base = EventTerm(
        basic_event.random_base_props,
        mode="startup",
        cfg={"payload": (-1.0, 1.0), "com_displacement": (-0.05, 0.05)}
    )

    random_rigid = EventTerm(
        basic_event.random_rigid_props,
        mode="startup",
        cfg={"friction": (0.3, 3.0), "restitution": (0.0, 0.2)}
    )

    reset_dof = EventTerm(basic_event.reset_dof, mode="reset", cfg={"limit": (0.9, 1.1)})
    reset_root_states = EventTerm(basic_event.reset_root_states, mode="reset", cfg={"random_vel_range": 0.5})
    random_pd = EventTerm(basic_event.random_PD_gain, mode="reset")
    random_motor = EventTerm(basic_event.random_motor_strength, mode="reset")
    random_pos = EventTerm(basic_event.random_motor_offset, mode="reset", cfg={"offset": [-0.1, 0.1]})


class Termination:
    time_out = TerminationTerm(basic_termination.time_out, time_out=True)
    random = TerminationTerm(basic_termination.random_time_out, time_out=True, cfg={"probability": 0.01})
    contact = TerminationTerm(basic_termination.contact, time_out=False, cfg={"contact_offset": 1.})
    termination_height = TerminationTerm(basic_termination.base_height, time_out=False, cfg={"terminal_height": 0.15})
    angle = TerminationTerm(basic_termination.base_rot, time_out=False)


class Action:
    num_actions = 18
    action_scale = 0.5
    hip_action_scale = 0.25
    scale = np.ones(num_actions, dtype=np.float32) * action_scale  # action scale
    scale[[0, 3, 6, 9, 12, 15]] *= hip_action_scale
    actions_scale = ActionScaleTerm(scale, 10.0)
    action_compute = ActionComputeTerm(control_type="P", kp=20.0, kd=0.75)


class Command:
    cmd = CommandTerm(vel3_command.dim, vel3_command.resample, vel3_command.fixed_reset, cfg={
        "interval": 15,
        "command_range_x": [-1, 1],
        "command_range_y": [-0.6, 0.6],
        "command_range_yaw": [-1.0, 1.0]
    })


cfg = ManagerBasedRLEnvCfg()
cfg.robot_data_terms.append(two_foot_contact)
cfg.sim_data = HexSimData()
cfg.reward = Reward()
cfg.obs = Observation()
cfg.event = Event()
cfg.termination = Termination()
cfg.action = Action()
cfg.command = Command()
cfg.terrain = Terrain(cfg.sim_data.terrain, cfg.sim_data.num_envs)
