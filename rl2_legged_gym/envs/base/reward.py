import torch
import numpy as np
from rl2_legged_gym.data import SimData, RobotData


def reward_curriculum_learning(func):
    def wrapper(sim_data: SimData, robot_data: RobotData, cfg: dict):
        """
        cfg，原本是一个dict，只存了1个sigma，现在应该是一个字典，存了一群sigma，案例如下：
        cfg的key是lin_vel_error的范围，value是sigma的值，我举个例子：
        {
        100: 0.5,
        50: 0.75,
        25: 1,
        }
        如果lin_vel_error在100以外，sigma=0.5，也就是误差越大，reward越小；如果在25以内，sigma=1，也就是误差越小，reward越大
        注意，以上的规律应该是自己定义的，必须更改，上面只是一个例子
        """
        # 简便起见，这里我直接赋值了
        cfg = {
            100: 0.5,
            50: 0.75,
            25: 1,
        }
        # 此处是修改的地方，在使用前务必定义reward_curriculum_learning中sigma的变化规则
        lin_vel_error = torch.sum(torch.square(robot_data.command[:, :2] - robot_data.base_lin_vel[:, :2]),
                                  dim=1)  # 为什么要在这里重新算一遍，因为：1.我不想改变原始的tracking_lin_vel这个函数 2.需要用error来决定sigma的值
        sorted_keys = sorted(cfg.keys(), reverse=False)  # 从小到大排列
        for key in sorted_keys:
            if torch.mean(lin_vel_error).item() < key:
                sigma = cfg[key]
                break
        else:
            sigma = cfg[sorted_keys[-1]]
            # 这里表示的是，如果lin_vel_error都大于最大的key，那么sigma就等于error为100时候的情况

        return func(sim_data, robot_data, sigma)

    return wrapper


class basic_reward:
    def lin_vel_z(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Penalize z axis base linear velocity
        return torch.square(robot_data.base_lin_vel[:, 2])

    def ang_vel_xy(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Penalize xy axes base angular velocity
        return torch.sum(torch.square(robot_data.base_ang_vel[:, :2]), dim=1)

    def orientation(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Penalize non flat base orientation
        return torch.sum(torch.square(robot_data.projected_gravity[:, :2]), dim=1)

    def torques(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Penalize torques
        return torch.sum(torch.square(robot_data.torque), dim=1)

    def dof_vel(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Penalize dof velocities
        return torch.sum(torch.square(robot_data.dof_vel), dim=1)

    def dof_acc(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Penalize dof accelerations
        return torch.sum(torch.square((robot_data.last_dof_vel - robot_data.dof_vel) / sim_data.dt), dim=1)

    def action_rate(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Penalize changes in actions
        return torch.sum(torch.square(robot_data.last_action - robot_data.action), dim=1)

    def collision(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Penalize collisions on selected bodies
        return torch.sum(
            1. * (torch.norm(robot_data.contact_force[:, robot_data.penalised_contact_indices, :], dim=-1) > 0.1),
            dim=1)

    def collision_force(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Penalize collisions on selected bodies
        return torch.sum(torch.norm(robot_data.contact_force[:, robot_data.penalised_contact_indices, :], dim=-1))

    def termination(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Terminal reward / penalty
        return robot_data.reset_terminated

    def dof_pos_limits(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Penalize dof positions too close to the limit
        soft_limit = cfg.get("soft_limit_offset", 0.1)
        out_of_limits = -(robot_data.dof_pos - robot_data.dof_props["lower"] - soft_limit).clip(max=0.)  # lower limit
        out_of_limits += (robot_data.dof_pos - robot_data.dof_props["upper"] + soft_limit).clip(min=0.)
        return torch.sum(out_of_limits, dim=1)

    def dof_vel_limits(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Penalize dof velocities too close to the limit
        # clip to max error = 1 rad/s per joint to avoid huge penalties
        soft_limit = cfg.get("soft_limit", 0.9)
        return torch.sum((torch.abs(robot_data.dof_vel) - robot_data.dof_props["velocity"] *
                          soft_limit).clip(min=0., max=1.), dim=1)

    def torque_limits(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # penalize torques too close to the limit
        soft_limit = cfg.get("soft_limit", 0.9)
        return torch.sum((torch.abs(robot_data.torque) - robot_data.dof_props["effort"] *
                          soft_limit).clip(min=0.), dim=1)

    # def tracking_lin_vel(sim_data:SimData, robot_data:RobotData, cfg:dict):
    #     # Tracking of linear velocity commands (xy axes)
    #     lin_vel_error = torch.sum(torch.square(robot_data.command[:, :2] - robot_data.base_lin_vel[:, :2]), dim=1)
    #     sigma = cfg.get("sigma", 0.25)
    #     return torch.exp(-lin_vel_error/sigma)

    @reward_curriculum_learning
    def tracking_lin_vel(sim_data: SimData, robot_data: RobotData, sigma: float):
        """
        这是一个reward_curriculum_learning的example,
        原始的输入为：sim_data: SimData, robot_data: RobotData, cfg: dict，
        修改为sim_data: SimData, robot_data: RobotData, sigma，
        因为reward_curriculum_learning的想法就是sigma是一个变量，随着训练的进行，sigma的值发生变化
        因此使用修饰器来动态改变sigma的值，修饰器的定义见最上方
        """
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.sum(torch.square(robot_data.command[:, :2] - robot_data.base_lin_vel[:, :2]), dim=1)
        # sigma = cfg.get("sigma", 0.25)
        return torch.exp(-lin_vel_error / sigma)

    def tracking_ang_vel(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Tracking of angular velocity commands (yaw)
        ang_vel_error = torch.square(robot_data.command[:, 2] - robot_data.base_ang_vel[:, 2])
        sigma = cfg.get("sigma", 0.25)
        return torch.exp(-ang_vel_error / sigma)

    def feet_air_time(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Reward long steps
        # Need to filter the contacts because the contact reporting of PhysX is unreliable on meshes
        time_offset = cfg.get("time_offset", 0.5)
        contact_filt = torch.logical_or(robot_data.last_contact[:, :, 0], robot_data.last_contact[:, :, 1])
        robot_data.feet_air_time[robot_data.reset_env_ids] *= 0
        first_contact = (robot_data.feet_air_time > 0.) * contact_filt
        robot_data.feet_air_time += sim_data.dt
        rew_airTime = torch.sum((robot_data.feet_air_time - time_offset) * first_contact,
                                dim=1)  # reward only on first contact with the ground
        rew_airTime *= torch.norm(robot_data.commands[:, :2], dim=1) > 0.1  # no reward for zero command
        robot_data.feet_air_time *= ~contact_filt
        return rew_airTime

    def feet_slip(sim_data: SimData, robot_data: RobotData, cfg: dict):
        contact_filt = torch.logical_or(robot_data.last_contact[:, :, 0], robot_data.last_contact[:, :, 1]).squeeze(-1)
        foot_velocities = robot_data.rigid_body_state.view(sim_data.num_envs, sim_data.num_bodies, 13)[:,
                          robot_data.feet_indices, 7:10]
        foot_velocities_square = torch.square(torch.norm(foot_velocities[:, :, 0:2], dim=2).view(sim_data.num_envs, -1))
        rew_slip = torch.sum(contact_filt * foot_velocities_square, dim=1)
        return rew_slip

    def stumble(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Penalize feet hitting vertical surfaces
        return torch.any(torch.norm(robot_data.contact_force[:, robot_data.feet_indices, :2], dim=2) > \
                         5 * torch.abs(robot_data.contact_force[:, robot_data.feet_indices, 2]), dim=1)

    def stand_still(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Penalize motion at zero commands
        return torch.sum(torch.abs(robot_data.dof_pos - robot_data.default_dof_pos), dim=1) * (
                    torch.norm(robot_data.command[:, :2], dim=1) < 0.1)

    def feet_contact_forces(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # penalize high contact forces
        num = cfg.get("max_contact_force", 100.)
        return torch.sum(
            (torch.norm(robot_data.contact_force[:, robot_data.feet_indices, :], dim=-1) - num).clip(min=0.), dim=1)

    def joint_power(sim_data: SimData, robot_data: RobotData, cfg: dict):
        r = torch.clamp(robot_data.dof_vel * robot_data.torque, min=0.0)
        r = torch.sum(r, dim=1)
        return r

    def base_height(sim_data: SimData, robot_data: RobotData, cfg: dict):
        # Penalize base height away from target
        height_target = cfg.get("height_target", 0.4)
        base_height = torch.mean(robot_data.root_state[:, 2].unsqueeze(1) - robot_data.measured_height, dim=1)
        return torch.square(base_height - height_target)

    def live(sim_data: SimData, robot_data: RobotData, cfg: dict):
        return torch.ones_like(robot_data.reset_buf)

    def feet_leave_ground(sim_data: SimData, robot_data: RobotData, cfg: dict):
        contact_filt = torch.logical_or(robot_data.last_contact[:, :, 0], robot_data.last_contact[:, :, 1]).squeeze(-1)
        leave = torch.all(contact_filt == False, dim=1)
        return leave
