"""
@Author: Yang Xuekang
@E-mail: yangxuekang@sjtu.edu.cn
@Date  : 2025/2/25
"""
import torch
from isaacgym.torch_utils import quat_rotate_inverse
from rl2_legged_gym.data import SimData, RobotData


class hex_obs:

    def base_force(sim_data: SimData, robot_data: RobotData, cfg: dict):
        base_force_world = robot_data.contact_force[:, 1, :]  # make sure the index of base/trunk is '1'
        base_force_robot = quat_rotate_inverse(robot_data.base_quat, base_force_world)
        return base_force_robot

    def calf_force(sim_data: SimData, robot_data: RobotData, cfg: dict):
        calf_force_world = robot_data.contact_force[:, robot_data.calf_indices, :]
        calf_force_robot = hex_obs.quat_rotate_inverse_batch(robot_data.base_quat, calf_force_world)

        return calf_force_robot

    def foot_force(sim_data: SimData, robot_data: RobotData, cfg: dict):
        foot_force_world = robot_data.contact_force[:, robot_data.feet_indices, :]
        foot_force_robot = hex_obs.quat_rotate_inverse_batch(robot_data.base_quat, foot_force_world)

        return foot_force_robot

    def calf_linear_velocity(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # world-frame linear velocity
        rigid_body_state = robot_data.rigid_body_state.view(sim_data.num_envs, -1, 13)
        calf_lin_vel_world = rigid_body_state[:, robot_data.calf_indices, 7:10]
        base_lin_vel_world = robot_data.root_state[:, 7:10].unsqueeze(1)

        # calf related to base in world-frame
        calf2base_lin_vel_world = calf_lin_vel_world - base_lin_vel_world

        # calf related to base in robot-frame
        calf2base_lin_vel_robot = hex_obs.quat_rotate_inverse_batch(robot_data.base_quat, calf2base_lin_vel_world)

        return calf2base_lin_vel_robot

    def calf_angular_velocity(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # world-frame angular velocity
        rigid_body_state = robot_data.rigid_body_state.view(sim_data.num_envs, -1, 13)
        calf_ang_vel_world = rigid_body_state[:, robot_data.calf_indices, 10:13]
        base_ang_vel_world = robot_data.root_state[:, 10:13].unsqueeze(1)

        # calf related to base in world-frame
        calf2base_ang_vel_world = calf_ang_vel_world - base_ang_vel_world

        # calf related to base in robot-frame
        calf2base_ang_vel_robot = hex_obs.quat_rotate_inverse_batch(robot_data.base_quat, calf2base_ang_vel_world)
        return calf2base_ang_vel_robot

    def calf_position(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # robot_data.rigid_body_state[:, robot_data.feet_indices, :3] -> 小腿在世界坐标系下的位置
        # robot_data.root_state[:, :3] -> 基座在世界坐标系下的位置
        rigid_body_state = robot_data.rigid_body_state.view(sim_data.num_envs, -1, 13)
        return rigid_body_state[:, robot_data.calf_indices, :3] - robot_data.root_state[:, :3].unsqueeze(1)

    def foot_linear_velocity(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # world-frame linear velocity
        rigid_body_state = robot_data.rigid_body_state.view(sim_data.num_envs, -1, 13)
        feet_lin_vel_world = rigid_body_state[:, robot_data.feet_indices, 7:10]
        base_lin_vel_world = robot_data.root_state[:, 7:10].unsqueeze(1)

        # feet related to base in world-frame
        feet2base_lin_vel_world = feet_lin_vel_world - base_lin_vel_world

        # feet related to base in robot-frame
        feet2base_lin_vel_robot = hex_obs.quat_rotate_inverse_batch(robot_data.base_quat, feet2base_lin_vel_world)

        return feet2base_lin_vel_robot

    def foot_angular_velocity(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # world-frame angular velocity
        rigid_body_state = robot_data.rigid_body_state.view(sim_data.num_envs, -1, 13)
        feet_ang_vel_world = rigid_body_state[:, robot_data.feet_indices, 10:13]
        base_ang_vel_world = robot_data.root_state[:, 10:13].unsqueeze(1)

        # feet related to base in world-frame
        feet2base_ang_vel_world = feet_ang_vel_world - base_ang_vel_world

        # feet related to base in robot-frame
        feet2base_ang_vel_robot = hex_obs.quat_rotate_inverse_batch(robot_data.base_quat, feet2base_ang_vel_world)

        return feet2base_ang_vel_robot

    def foot_position(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # robot_data.rigid_body_state[:, robot_data.feet_indices, :3] -> 脚在世界坐标系下的位置
        # robot_data.root_state[:, :3] -> 基座在世界坐标系下的位置
        rigid_body_state = robot_data.rigid_body_state.view(sim_data.num_envs, -1, 13)
        return rigid_body_state[:, robot_data.feet_indices, :3] - robot_data.root_state[:, :3].unsqueeze(1)

    def quat_rotate_inverse_batch(q, v):
        # created by DeepSeek ^_^, verified by yangxuekang
        # q: [batch_size, 4] (原始四元数)
        # v: [batch_size, num_vec, 3] (待旋转向量)

        # 1. 四元数共轭 (逆旋转关键步骤)
        q_inv = torch.cat([-q[..., :3], q[..., 3:]], dim=-1)  # [batch_size, 4]

        # 2. 维度扩展
        batch_size, num_vec, _ = v.shape
        q_inv = q_inv.unsqueeze(1).expand(-1, num_vec, -1)  # [batch, num_vec, 4]

        # 3. 分解四元数
        w = q_inv[..., 3]  # [batch, num_vec]
        xyz = q_inv[..., :3]  # [batch, num_vec, 3]

        # 4. 分项计算
        a = v * (2.0 * w ** 2 - 1.0).unsqueeze(-1)
        b = 2.0 * w.unsqueeze(-1) * torch.cross(xyz, v, dim=-1)
        c = 2.0 * torch.einsum('bni,bni->bn', xyz, v).unsqueeze(-1) * xyz

        return a + b + c  # 注意符号调整
