from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil
import numpy as np
import warp as wp
import cv2
import torch
from RL2_legged_gym.data import SimData, RobotData
from RL2_legged_gym.managers.manager_term_cfg import RobotDataTerm

from RL2_legged_gym.utils.quat import *
from RL2_legged_gym.utils.warp_camera import WarpDepth
from .vision_config import depth_config

class DepthCamera:
    def init(sim_data:SimData, robot_data:RobotData):
        sim, gym, _, envs, actor_handles = robot_data.gym_env
        terrain = robot_data.terrain

        cam_pos = torch.zeros(sim_data.num_envs, 3, device=sim_data.device, requires_grad=False)
        cam_quat = torch.zeros(sim_data.num_envs, 4, device=sim_data.device, requires_grad=False)

        camera_props = gymapi.CameraProperties()
        camera_props.width = depth_config.size[0]
        camera_props.height = depth_config.size[1]
        camera_props.horizontal_fov = depth_config.horizontal_fov

        camera_handle = gym.create_camera_sensor(envs[0], camera_props)

        local_transform = gymapi.Transform()
        camera_position = np.copy(depth_config.position)
        camera_angle = np.copy(depth_config.angle)
        local_transform.p = gymapi.Vec3(*camera_position)
        local_transform.r = gymapi.Quat.from_euler_zyx(np.radians(camera_angle[0]),
                                                        np.radians(camera_angle[1]),
                                                        np.radians(camera_angle[2]))

        for i in range(sim_data.num_envs):
            cam_pos[i] = torch.tensor([local_transform.p.x, local_transform.p.y, local_transform.p.z],
                                       dtype=torch.float32)
            cam_quat[i] = torch.tensor([local_transform.r.x, local_transform.r.y, local_transform.r.z, local_transform.r.w],
                                        dtype=torch.float32)

        if depth_config.pipeline == "warp":
            assert sim_data.terrain.mesh_type == "trimesh", "Warp depth camera only works with trimesh terrain"
            proj = gym.get_camera_proj_matrix(sim, envs[0], camera_handle)
            intrinsics = [1/proj[0, 0], 1/proj[1, 1], depth_config.size[0]/2, depth_config.size[1]/2]
            depth_render = WarpDepth(points=terrain.vertices,
                                    indices=terrain.triangles.reshape(-1),
                                    num_env=sim_data.num_envs,
                                    height=depth_config.size[1],
                                    width=depth_config.size[0],
                                    intrinsics=intrinsics,
                                    device=sim_data.device)

        robot_data.cam_pos = cam_pos
        robot_data.cam_quat = cam_quat
        robot_data.depth_render = depth_render
        robot_data.depth_buffer = torch.zeros(sim_data.num_envs,
                                                depth_config.buffer_len,
                                                depth_config.size[1],
                                                depth_config.size[0]).to(sim_data.device)

    def compute(sim_data:SimData, robot_data:RobotData, last_pic):
        if robot_data.common_step_counter % depth_config.update_interval == 0:
            return last_pic
        terrain_offset = torch.tensor([-robot_data.terrain.cfg.border_size, -robot_data.terrain.cfg.border_size, 0]).float().to(sim_data.device)
        rigid_body_pos = robot_data.rigid_body_state.view(sim_data.num_envs, sim_data.num_bodies, 13)[:,depth_config.body_id,0:3].squeeze(1)
        rigid_body_quat = robot_data.rigid_body_state.view(sim_data.num_envs, sim_data.num_bodies, 13)[:,depth_config.body_id,3:7].squeeze(1)
        if depth_config.pipeline == 'warp':
            cam_pos_env = transform(robot_data.cam_pos, rigid_body_pos, rigid_body_quat) - terrain_offset.unsqueeze(0).repeat(sim_data.num_envs, 1)
            cam_quat_env = quat_mul(rigid_body_quat, robot_data.cam_quat)
            cam_rot_mat_env = quat_to_rotation_matrix(cam_quat_env)
            robot_data.depth_render.extrinsics = wp.array(cam_rot_mat_env.reshape(-1))
            robot_data.depth_render.cam_pos = wp.array(cam_pos_env.reshape(-1))
            robot_data.depth_render.render_pinhole()
            depth_warp = robot_data.depth_render.depths.reshape((sim_data.num_envs, robot_data.depth_render.height, robot_data.depth_render.width))

            depth_image = torch.tensor(depth_warp, device=sim_data.device)
            depth_image += depth_config.dis_noise * 2 * (torch.rand(1)-0.5)[0]
            depth_image = torch.clip(depth_image, depth_config.near_clip, depth_config.far_clip)
            depth_image = (depth_image - depth_config.near_clip) / (depth_config.far_clip - depth_config.near_clip)  - 0.5

            init_flag = robot_data.episode_length_buf <= 1
            robot_data.depth_buffer[init_flag] = torch.stack([depth_image[init_flag]] * depth_config.buffer_len, dim=1)
            robot_data.depth_buffer[~init_flag] = torch.cat([robot_data.depth_buffer[~init_flag, 1:],
                                                       depth_image[~init_flag].unsqueeze(1)],
                                                       dim=1)

        if depth_config.debug == True:
            window_name = "Depth Image"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.imshow("Depth Image", robot_data.depth_buffer[0, -1].cpu().numpy() + 0.5)
            cv2.waitKey(1)

            sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 1, 0))
            pos = transform(robot_data.cam_pos, rigid_body_pos, rigid_body_quat)
            sphere_pose = gymapi.Transform(gymapi.Vec3(pos[0,0],pos[0,1],pos[0,2]), r=None)
            end_point = torch.matmul(cam_rot_mat_env[0],torch.tensor([1.0,0,0],device=sim_data.device)) + pos
            line_pose1 = gymapi.Vec3(end_point[0,0],end_point[0,1],end_point[0,2])
            line_pose2 = gymapi.Vec3(pos[0,0],pos[0,1],pos[0,2])
            color = gymapi.Vec3(1,1,0)
            sim, gym, _, envs, actor_handles = robot_data.gym_env
            viewer = robot_data.extra_gym_info["viewer"]
            gym.clear_lines(viewer)
            gymutil.draw_lines(sphere_geom, gym, viewer, envs[0], sphere_pose)
            gymutil.draw_line(line_pose1, line_pose2, color, gym, viewer, envs[0])
        return robot_data.depth_buffer

def obs_depth_img(sim_data:SimData, robot_data:RobotData, cfg:dict):
    return robot_data.depth_buffer

depth_vision = RobotDataTerm("depth_img", DepthCamera.init, DepthCamera.compute, None)