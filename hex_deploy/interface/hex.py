import sys
import numpy as np
import time
from config.hex_config import Config
from utils.logger import SimpleLogger
from utils.helper import change_axis
from scipy.spatial.transform import Rotation as R

sys.path.append('/home/robot/robot_controller_release/third_party/motor_sdk/lib/python')
from robot_interface import RobotInterface


class Hex:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._interface = RobotInterface(
            "/home/robot/robot_controller_release/executable/config/joint_config_mini_hex_v2.yaml"
        )
        self.kp = np.ones(18) * self.cfg.kp
        self.kd = np.ones(18) * self.cfg.kd
        self.dt = self.cfg.dt * self.cfg.decimation
        self.command = np.zeros(18)
        self.observation = np.zeros(64)  # motor:18*3, imu:10

        self.logger = SimpleLogger()
        self.gamepad_cmd = np.zeros(3)
        self._dof_pos = np.zeros(18)
        self._dof_vel = np.zeros(18)
        self._dof_torque = np.zeros(18)
        self._base_ang_vel = np.zeros(3)
        self._base_quat = np.zeros(4)

        self._last_step_time = time.time()

    def step(self):
        if np.size(self.command) == 18:
            self._interface.send_command(self.kp, self.kd, self.command, np.zeros(18), np.zeros(18))
            observation = self._interface.receive_observation()
            self.observation = observation
        else:
            print("command size is not 18")
            raise ValueError()

        self.log()
        self._nap()

    def set_motor_command(self, kp, kd, command):
        self.kp = np.ones(18) * kp
        self.kd = np.ones(18) * kd
        self.command = command

    def stop(self):
        self._interface.send_command(np.zeros(18), np.zeros(18), np.zeros(18), np.zeros(18), np.zeros(18))
        self._nap()
        self._interface.send_command(np.zeros(18), np.zeros(18), np.zeros(18), np.zeros(18), np.zeros(18))

    def log(self):
        self.logger.log('dof_pos', self.dof_pos)
        self.logger.log('dof_vel', self.dof_vel)
        self.logger.log('base_quat', self.base_quat)
        self.logger.log('base_angle', R.from_quat(self.base_quat).as_euler('xyz', degrees=True))
        self.logger.log('base_ang_vel', self.base_ang_vel)
        self.logger.log('action', self.command)
        self.logger.log('dof_torque', self.dof_torque)
        self.logger.log('cmd', self.gamepad_cmd)

    def _nap(self):
        """Sleep for the remainder of self.dt"""
        now = time.time()
        sleep_time = self.dt - (now - self._last_step_time)

        if sleep_time >= 0:
            time.sleep(sleep_time)
        else:
            print("dt is too short!")

        self._last_step_time = time.time()

    @property
    def dof_pos(self) -> np.ndarray:
        self._dof_pos = self.observation[0:54:3]
        return self._dof_pos.copy()

    @property
    def dof_vel(self) -> np.ndarray:
        self._dof_vel = self.observation[1:55:3]
        return self._dof_vel.copy()

    @property
    def dof_torque(self) -> np.ndarray:
        self._dof_torque = self.observation[2:56:3]
        return self._dof_torque.copy()

    @property
    def base_quat(self) -> np.ndarray:
        self._base_quat = self.observation[-4:]
        return self._base_quat.copy()

    @property
    def base_ang_vel(self) -> np.ndarray:
        self._base_ang_vel = np.array(self.observation[-7:-4]) / 180 * 3.14
        return self._base_ang_vel.copy()

    @property
    def projected_gravity(self) -> np.ndarray:
        """return the projected gravity vector in world frame"""
        q = self.base_quat
        gravity_x = 2 * (q[0] * q[1] + q[2] * q[3])
        gravity_y = 2 * (q[0] * q[2] - q[1] * q[3])
        gravity_z = q[0] * q[0] - q[1] * q[1] - q[2] * q[2] + q[3] * q[3]
        proj_gravity = np.array([gravity_x, gravity_y, gravity_z])
        proj_gravity = change_axis(proj_gravity)
        norm = np.linalg.norm(proj_gravity)
        if norm == 0:
            return proj_gravity
        return - proj_gravity / norm
