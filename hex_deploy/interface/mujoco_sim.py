import time

import cv2
import numpy as np
import mujoco
from matplotlib import pyplot as plt
from scipy.spatial.transform import Rotation as R
from utils.logger import SimpleLogger
from config.hex_config import Config
import mujoco.viewer


class Hex:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        # 蹲着的位置
        self.init_pos = self.cfg.sim.init_pos
        # 初始的Kp & Kd
        self.kp = self.cfg.sim.init_kp
        self.kd = self.cfg.sim.init_kd
        # 初始化mujoco
        self.model = mujoco.MjModel.from_xml_path(self.cfg.sim.xml_path)
        self.model.opt.timestep = self.cfg.mujoco_dt
        self.data = mujoco.MjData(self.model)
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.cam.lookat[0] = 0
        self.viewer.cam.lookat[1] = 15
        self.viewer.cam.lookat[2] = 0.5

        # depth_img
        img_size = [32, 32]
        self.renderer = mujoco.Renderer(self.model, height=img_size[0], width=img_size[1])
        self.renderer.enable_depth_rendering()
        self.camera_id = self.model.camera('depth_camera').id
        self.near_clip = 0.2
        self.far_clip = 3.
        self.depth_img_buffer_len = 5

        # init buffers
        self.gamepad_cmd = np.zeros(3)
        self.command = np.zeros(18)
        self.tau = np.zeros(18)
        self._dof_pos = np.zeros(18)
        self._dof_vel = np.zeros(18)
        self._base_proj_vec = np.zeros(3)
        self._base_ang_vel = np.zeros(3)
        self._base_lin_vel = np.zeros(3)
        self._base_quat = np.zeros(4)
        self._depth_img_buffer = np.zeros([self.depth_img_buffer_len, img_size[0], img_size[1]]) - 0.5
        self._last_step_time = time.time()

        self.num_lag = self.cfg.sim.send_recv_lag
        self.lag_buffer = [np.array(self.init_pos) for _ in range(self.num_lag)]

        self.gravity_vec = np.array([0, 0, 1])
        self.logger = SimpleLogger()
        self.reset()  # 初始化

    def step(self):
        for _ in range(self.cfg.mujoco_decimation):
            self.data.ctrl[:] = self.compute_torque()
            mujoco.mj_step(self.model, self.data)
            self.renderer.update_scene(self.data, camera=self.camera_id)
            if self.viewer.is_running():
                with self.viewer.lock():
                    self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(self.data.time % 2)
            self.viewer.sync()
            self.log()

    def set_motor_command(self, kp, kd, command):
        self.kp = kp
        self.kd = kd
        self.command = self.lag_buffer[0]
        self.lag_buffer = self.lag_buffer[1:] + [command]

    def compute_torque(self):
        q = self.data.qpos[7:].copy()
        dq = self.data.qvel[6:].copy()
        self.tau = self.kp * (self.command - q) - self.kd * dq
        return self.tau

    def log(self):
        self.logger.log('dof_pos', self.dof_pos)
        self.logger.log('dof_vel', self.dof_vel)
        self.logger.log('base_quat', self.base_quat)
        self.logger.log('base_angle', R.from_quat(self.base_quat).as_euler('xyz', degrees=True))
        self.logger.log('base_ang_vel', self.base_ang_vel)
        self.logger.log('action', self.command)
        self.logger.log('dof_torque', self.dof_torque)
        self.logger.log('cmd', self.gamepad_cmd)

    def reset(self):
        # self.data.qpos[0:3] = np.array([0, 20, 0.10])  # 起始的x-y-z
        # self.data.qpos[3:7] = np.array([1, 0, 0, 0])
        self.data.qpos[7:] = self.init_pos  # 蹲着的关节位置
        self.data.qvel[:] = np.zeros(24)
        for i in range(100):
            self.command = self.init_pos
            self.step()

    def wake_up(self):
        self.data.qpos[0:3] = np.array([0, 20, 0.35])
        self.data.qpos[3:7] = np.array([1, 0, 0, 0])
        self.data.qpos[7:] = self.cfg.default_pos
        self.data.qvel[:] = np.zeros(24)

    @property
    def dof_pos(self) -> np.ndarray:
        self._dof_pos = self.data.qpos[7:].copy()
        return self._dof_pos.copy()

    @property
    def dof_vel(self) -> np.ndarray:
        self._dof_vel = self.data.qvel[6:].copy()
        return self._dof_vel.copy()

    @property
    def dof_torque(self) -> np.ndarray:
        return self.tau.copy()

    @property
    def base_quat(self) -> np.ndarray:
        quat = np.zeros(4)
        quat[0:3] = self.data.qpos[4:7]
        quat[3] = self.data.qpos[3]
        self._base_quat = quat
        return self._base_quat.copy()

    @property
    def base_ang_vel(self) -> np.ndarray:
        self._base_ang_vel = self.data.qvel[3:6].copy()
        return self._base_ang_vel.copy()

    @property
    def base_lin_vel(self) -> np.ndarray:
        rotation_mat_b2w = R.from_quat(self._base_quat).as_matrix()
        self._base_lin_vel = (rotation_mat_b2w.T.copy() @ self.data.qvel[0:3])
        return self._base_lin_vel.copy()

    @property
    def projected_gravity(self) -> np.ndarray:
        """return the projected gravity vector in world frame"""
        rot_mat = R.from_quat(self.base_quat).as_matrix()
        self._base_proj_vec = np.matmul(rot_mat.T, np.array([0, 0, -1]))
        return self._base_proj_vec.copy()

    @property
    def depth_img(self):
        depth_image = self.renderer.render()
        depth_image = np.clip(depth_image, self.near_clip, self.far_clip)
        depth_image = (depth_image - self.near_clip) / (self.far_clip - self.near_clip) - 0.5
        self._depth_img_buffer = np.concatenate([
            self._depth_img_buffer[1:],
            np.expand_dims(depth_image, axis=0)
        ], axis=0)

        return self._depth_img_buffer

    def stop(self):
        self.set_motor_command(0, 0, np.zeros(18))
