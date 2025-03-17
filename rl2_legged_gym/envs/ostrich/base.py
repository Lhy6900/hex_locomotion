import numpy as np
import torch
from RL2_legged_gym import LEGGED_GYM_ROOT_DIR
from RL2_legged_gym.managers.manager_term_cfg import *
from RL2_legged_gym.data import SimData, RobotData
from RL2_legged_gym.rl_env_cfg import ManagerBasedRLEnvCfg
from RL2_legged_gym.envs.base import *
from RL2_legged_gym.envs.ostrich import *
from RL2_legged_gym.utils.terrain import Terrain
from RL2_legged_gym.envs.vision import depth_vision, obs_depth_img

class OstrichSimData(SimData):
    class terrain(SimData.terrain):
        mesh_type = 'trimesh'
        # terrain types: [smooth slope, rough slope, stairs up, stairs down, discrete]
        terrain_proportions = [0.2, 0.2, 0.2, 0.2, 0.2]

    class asset(SimData.asset):
        file = f"{LEGGED_GYM_ROOT_DIR}/resources/robots/ostrich_fixed/urdf/mini_ostrich.urdf"
        name = "ostrich"  # actor name
        foot_name = ["foot"] # name of the feet bodies, used to index body state and contact force tensors
        penalize_contacts_on = ["calf"]
        terminate_after_contacts_on = ["thigh","trunk","hip"]
        self_collisions = 0 # 1 to disable, 0 to enable...bitwise filter

    class init_state(SimData.init_state):
        pos = [0.0, 0.0, 0.55]  # x,y,z [m]
        rot = [0.0, 0.0, 0.0, 1.0]  # x,y,z,w [quat]
        lin_vel = [0.0, 0.0, 0.0]  # x,y,z [m/s]
        ang_vel = [0.0, 0.0, 0.0]  # x,y,z [rad/s]

        default_joint_angles = {  # = target angles [rad] when action = 0.0
            'joint_left_hip_yaw': 0.0,
            'joint_left_hip_roll': 0.0,
            'joint_left_thigh_pitch': -0.8,
            'joint_left_calf_pitch': 1.2,
            'joint_left_ankle': -0.9,
            'joint_right_hip_yaw': 0.0,
            'joint_right_hip_roll': 0.0,
            'joint_right_thigh_pitch': -0.8,
            'joint_right_calf_pitch': 1.2,
            'joint_right_ankle': -0.9,

            'joint_shoulder_yaw': 0.0,
            'joint_shoulder_pitch': 0.9,
            'joint_elbow_pitch': -0.6,
            'joint_wrist_pitch': 0.0,
        }

    decimation = 4 # more percise
    num_actions = 13
    num_envs = 4096
    headless = True
    device = "cuda:0"

class Reward:
    tracking_lin_vel = RewardTerm(basic_reward.tracking_lin_vel, 1.5, {"sigma":0.25})
    tracking_ang_vel = RewardTerm(basic_reward.tracking_ang_vel, 0.75, {"sigma":0.25})
    lin_vel_z = RewardTerm(basic_reward.lin_vel_z, -2.0)
    ang_vel_xy = RewardTerm(basic_reward.ang_vel_xy, -0.05)
    orientation = RewardTerm(basic_reward.orientation, -0.2)
    dof_acc = RewardTerm(basic_reward.dof_acc, -1e-7)
    joint_power = RewardTerm(basic_reward.joint_power, -2e-5)
    action_rate = RewardTerm(basic_reward.action_rate, -0.005)
    foot_slip = RewardTerm(basic_reward.feet_slip, weight=-0.2)
    feet_leave = RewardTerm(basic_reward.feet_leave_ground, weight=-0.5)
    feet_air_time = RewardTerm(basic_reward.feet_air_time, 5.0, {"time_offset":0.5})
    head_rotate = RewardTerm(head_rotate, weight=-2.0)
    ankle_pos_limit = RewardTerm(ankle_limit, weight=-5.0)
    pos_limit = RewardTerm(basic_reward.dof_pos_limits, weight=-5.0)

ang_vel = ObservationTerm(basic_obs.base_ang_vel, noise = noise.uniform_noise(), scale=0.25)
dof_pos = ObservationTerm(basic_obs.dof_pos, noise = noise.uniform_noise(), scale=1.0)
dof_vel = ObservationTerm(basic_obs.dof_vel, noise = noise.uniform_noise(), scale=0.05)
actions = ObservationTerm(basic_obs.action, scale=1.0)
proj_gravity = ObservationTerm(basic_obs.projected_gravity, noise = noise.uniform_noise(), scale=1.0)
lin_vel = ObservationTerm(basic_obs.base_lin_vel, scale=1.0)
height = ObservationTerm(basic_obs.base_height, scale=1.0)
cmd = ObservationTerm(basic_obs.command, scale = torch.tensor([2.0, 2.0, 0.25]))
obs_his = ObservationTerm(basic_obs.obs_history, scale = 1.0, cfg={"num_his":6,"num_obs":48})
measure_height = ObservationTerm(basic_obs.measure_height, scale=5.0)
img = ObservationTerm(obs_depth_img)
class Observation:
    obs = ObservationGroup(dof_pos, dof_vel, ang_vel, cmd, proj_gravity, actions)
    privileged_obs = ObservationGroup(lin_vel, measure_height)
    obs_history = ObservationGroup(obs_his)
    base_vel = ObservationGroup(lin_vel)
    depth_img = ObservationGroup(img)
    scan_dot = ObservationGroup(measure_height)


class Event:
    random_base = EventTerm(basic_event.random_base_props, mode="startup", cfg={"payload":(-1.0,2.5),"com_displacement":(-0.0,0.2)})
    random_rigid = EventTerm(basic_event.random_rigid_props, mode="startup", cfg={"friction":(0.3,3.0),"restitution":(0.0,0.2)})

    reset_dof = EventTerm(basic_event.reset_dof, mode="reset", cfg={"limit":(0.9, 1.1)})
    reset_root_states = EventTerm(basic_event.reset_root_states, mode="reset", cfg={"random_vel_range":0.5})
    random_pd = EventTerm(basic_event.random_PD_gain, mode="reset")
    random_motor = EventTerm(basic_event.random_motor_strength, mode="reset")
    random_pos = EventTerm(basic_event.random_motor_offset, mode="reset", cfg={"offset":[-0.1,0.1]})

    # push_vel = EventTerm(basic_event.random_changing_base_vel, mode="interval", interval={"global":15.}, cfg={"max":1.0})

class Termination:
    time_out = TerminationTerm(basic_termination.time_out,time_out=True)
    random = TerminationTerm(basic_termination.random_time_out, time_out=True, cfg={"probability":0.01})
    contact = TerminationTerm(basic_termination.contact, time_out=False, cfg={"contact_offset":1.})
    termination_height = TerminationTerm(basic_termination.base_height, time_out=False)
    angle = TerminationTerm(basic_termination.base_rot, time_out=False)

scale = np.ones(13, dtype=np.float32) * 0.25
# scale[[4,9]] *=0.5
scale[[11,12]] = 0.1
class Action:
    actions_scale = ActionScaleTerm(scale,10.0)
    action_compute = ActionComputeTerm(control_type="other", kp = 20.0, kd = 0.5, lag=6, func=P_control_with_ankle_limit)

class Command:
    cmd = CommandTerm(vel3_command.dim, vel3_command.resample, vel3_command.fixed_reset,cfg={
        "interval": 15,
        "command_range_x": [-0.8, 1.5],
        "command_range_y": [-0.0, 0.0],
        "command_range_yaw": [-0.5, 0.5]
    })

cfg = ManagerBasedRLEnvCfg()
cfg.robot_data_terms.append(two_foot_contact)
cfg.robot_data_terms.append(depth_vision)
cfg.sim_data = OstrichSimData()
cfg.reward = Reward()
cfg.obs = Observation()
cfg.event = Event()
cfg.termination = Termination()
cfg.action = Action()
cfg.command = Command()
cfg.terrain = Terrain(cfg.sim_data.terrain, cfg.sim_data.num_envs)