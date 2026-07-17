"""
@Author: Yang Xuekang
@E-mail: yangxuekang@sjtu.edu.cn
@Date  : 2025/1/24
"""

import pygame


class GamepadPygame:
    def __init__(self, cfg=None, shared_state=None) -> None:
        self.cfg = cfg
        self.shared_state = shared_state  # 新增，进程通信

        self._vel_x = 0.
        self._vel_y = 0.
        self._vel_yaw = 0.

        self._a_pressed = False
        self._b_pressed = False
        self._x_pressed = False
        self._y_pressed = False

        self._vel_x_max = self.cfg.vel_x_max if self.cfg else 1.0
        self._vel_y_max = self.cfg.vel_y_max if self.cfg else 1.0
        self._vel_yaw_max = self.cfg.vel_yaw_max if self.cfg else 1.0

        self.enable = True
        self.connected = False

        # Initialize Pygame and the joystick
        pygame.init()
        pygame.joystick.init()

        # Check if any joystick is connected
        if pygame.joystick.get_count() > 0:
            self.joystick = pygame.joystick.Joystick(0)
            self.joystick.init()
            self.connected = True
            print(f"Connected to {self.joystick.get_name()}")
        else:
            self.connected = False
            raise Exception('No gamepad connected! commands are set to fixed command!')

    def update(self):
        pygame.event.pump()
        for event in pygame.event.get():
            if event.type == pygame.JOYBUTTONDOWN or event.type == pygame.JOYBUTTONUP:
                self._handle_button(event)
            elif event.type == pygame.JOYAXISMOTION:
                self._handle_axis(event)

            if self.shared_state is not None:
                self.shared_state['vel_x'] = self._vel_x
                self.shared_state['vel_y'] = self._vel_y
                self.shared_state['vel_yaw'] = self._vel_yaw
                self.shared_state['a_pressed'] = self._a_pressed
                self.shared_state['b_pressed'] = self._b_pressed
                self.shared_state['x_pressed'] = self._x_pressed
                self.shared_state['y_pressed'] = self._y_pressed

    def _handle_button(self, event):
        # Handle button presses/release
        if event.button == 0:  # A button
            self._a_pressed = event.type == pygame.JOYBUTTONDOWN
        elif event.button == 1:  # B button
            self._b_pressed = event.type == pygame.JOYBUTTONDOWN
        elif event.button == 2:  # X button
            self._x_pressed = event.type == pygame.JOYBUTTONDOWN
        elif event.button == 3:  # Y button
            self._y_pressed = event.type == pygame.JOYBUTTONDOWN

    def _handle_axis(self, event):
        # Handle axis movements (joystick axes)
        if event.axis == 0:  # Left joystick X axis
            self._vel_y = -1 * event.value * self._vel_y_max
        elif event.axis == 1:  # Left joystick Y axis
            self._vel_x = -1 * event.value * self._vel_x_max
        elif event.axis == 2:  # Right joystick X axis
            self._vel_yaw = -1 * event.value * self._vel_yaw_max

    def disable(self):
        self.enable = False

    def run_process(self):
        while self.enable:
            self.update()


def gamepad_worker(shared_state):
    gamepad = GamepadPygame(shared_state=shared_state)
    gamepad.run_process()


class GamepadProxy:
    def __init__(self, shared_state):
        self._state = shared_state

    def __getattr__(self, item):
        return self._state.get(item, 0 if 'vel' in item else False)

    def __setattr__(self, key, value):
        if key == '_state':
            super().__setattr__(key, value)
        else:
            self._state[key] = value

    @property
    def connected(self):
        return True  # manager.dict 默认可用
