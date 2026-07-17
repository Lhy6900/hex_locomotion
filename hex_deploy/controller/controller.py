import sys
import threading
import warnings
from multiprocessing import Process

import numpy as np

import time
from pathlib import Path

from config.hex_config import Config
import multiprocessing as mp
import platform


class BaseController:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        if self.cfg.is_real:
            from interface.hex import Hex
        else:
            from interface.mujoco_sim import Hex

        self._robot = Hex(self.cfg)
        self.obs = np.zeros(self.cfg.num_obs)
        self.obs_his = np.zeros((self.cfg.num_obs_his, 63))
        self.policy_output = np.zeros(18)
        self.action = np.zeros(18)
        self.dt = self.cfg.policy_dt
        self.init_pos = self.cfg.sim.init_pos
        self.default_pos = self.cfg.default_pos

        if not self.cfg.fixed_command:
            self.MAC = True if platform.system() == 'Darwin' else False
            if self.MAC:
                from hex_deploy.controller.gamepad_pygame import GamepadProxy, gamepad_worker
                self.manager = mp.Manager()
                shared_state = self.manager.dict()
                # 进程通信
                shared_state.update({
                    'vel_x': 0.0,
                    'vel_y': 0.0,
                    'vel_yaw': 0.0,
                    'a_pressed': False,
                    'b_pressed': False,
                    'x_pressed': False,
                    'y_pressed': False,
                })

                self.gp = GamepadProxy(shared_state)
                self.p = Process(target=gamepad_worker, args=(shared_state,))
                self.p.start()
            else:
                try:
                    from .gamepad import Gamepad
                    self.gp = Gamepad(self.cfg.gamepad)
                    self.gp_thread = threading.Thread(target=self.gp.run_thread)
                    self.gp_thread.start()
                except:
                    self.cfg.fixed_command = True
                    warnings.warn("Gamepad Not Found, Using Fixed Default Command !")

    def load_policy(self, *args):
        raise NotImplementedError

    def processing_observation(self, *args):
        """rearrange the sequence and scale the obs"""
        raise NotImplementedError

    def processing_action(self, *args):
        """scale and check the motor_command"""
        raise NotImplementedError

    def run(self):
        """from init to standing to running to stopping"""
        self.stand_up()
        while True:
            self.step(self.cfg.kp, self.cfg.kd, self.action)
            # np.savez(f"./data/temp_log_gamepad.npz", **self._robot.logger)
            if (not self.cfg.fixed_command) and self.gp.connected and self.gp.b_pressed:
                break
            if (not self.cfg.fixed_command) and self.gp.connected and self.gp.a_pressed:
                self.stand_down()
                break
            if (not self.cfg.fixed_command) and self.gp.connected and self.gp.x_pressed and not self.cfg.is_real:
                self._robot.wake_up()

        self._robot.stop()

        print("saving data...")
        nowtime = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
        if not Path(f'./data/').exists():
            Path('./data/').mkdir()
        np.savez(f"./data/{nowtime}.npz", **self._robot.logger)

        print("logs saving over!")

        if self.MAC:
            pass
        else:
            self.gp.disable()

    def step(self, kp, kd, motor_cmd):
        self._robot.set_motor_command(kp, kd, motor_cmd)
        self._robot.step()
        self.obs = self.processing_observation(
            base_ang_vel=np.array(self._robot.base_ang_vel),
            projected_gravity=np.array(self._robot.projected_gravity),
            gamepad_command=self.get_gamepad_command(),
            dof_pos=np.array(self._robot.dof_pos),
            dof_vel=np.array(self._robot.dof_vel),
            last_action=self.policy_output,
            depth_img=self._robot.depth_img
        )
        self.policy_output = self.load_policy(self.obs)
        self.action = self.processing_action(self.policy_output)

    def stand_up(self):
        stand_time = 3
        wait_time = 3
        self._robot.set_motor_command(0.0, 0.0, np.zeros(18))
        self._robot.step()
        current_joint_angle = np.array(self._robot.dof_pos)

        for t in np.arange(0, stand_time, self.dt):
            if (not self.cfg.fixed_command) and self.gp.connected and self.gp.b_pressed:
                self._robot.stop()
                raise ValueError("Emergency Stop!")

            blend_ratio = min(t / stand_time, 1)
            action = blend_ratio * self.default_pos + (1 - blend_ratio) * current_joint_angle

            self.step(self.cfg.stand_kp, self.cfg.stand_kd, action)
            self.policy_output = np.zeros(18)

        for _ in np.arange(0, wait_time, self.dt):
            if (not self.cfg.fixed_command) and self.gp.connected and self.gp.b_pressed:
                self._robot.stop()
                raise ValueError("Emergency Stop!")

            self.step(self.cfg.stand_kp, self.cfg.stand_kd, self.default_pos)  # 稳定在default position
            self.policy_output = np.zeros(18)

    def stand_down(self):
        stand_time = 3
        self._robot.set_motor_command(0.0, 0.0, np.zeros(18))
        self._robot.step()
        current_joint_angle = np.array(self._robot.dof_pos)

        for t in np.arange(0, stand_time, self.dt):
            if (not self.cfg.fixed_command) and self.gp.connected and self.gp.b_pressed:
                self._robot.stop()
                raise Exception("Emergency Stop!")

            blend_ratio = min(t / stand_time, 1)
            action = blend_ratio * self.init_pos + (1 - blend_ratio) * current_joint_angle

            self.step(self.cfg.stand_kp, self.cfg.stand_kd, action)
            self.policy_output = np.zeros(18)

    def get_gamepad_command(self):
        if not self.cfg.fixed_command and self.gp.connected:
            self._robot.gamepad_cmd = np.array([self.gp.vel_x, self.gp.vel_y, self.gp.vel_yaw])
            return np.array([self.gp.vel_x, self.gp.vel_y, self.gp.vel_yaw])
        else:
            self._robot.gamepad_cmd = self.cfg.command
            return self.cfg.command
