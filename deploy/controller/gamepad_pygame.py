"""
@Author: Yang Xuekang
@E-mail: yangxuekang@sjtu.edu.cn
@Date  : 2025/1/24
"""

import pygame
import time
import warnings

from numpy.f2py.auxfuncs import throw_error


class GamepadPygame:
    def __init__(self, cfg=None) -> None:
        self.cfg = cfg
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
        if not self.connected:
            return

        # Ensure event handling happens in the main thread
        pygame.event.pump()

        # Process events
        for event in pygame.event.get():
            if event.type == pygame.JOYBUTTONDOWN or event.type == pygame.JOYBUTTONUP:
                self._handle_button(event)
            elif event.type == pygame.JOYAXISMOTION:
                self._handle_axis(event)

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
            self._vel_y =  -1 * event.value * self._vel_y_max
        elif event.axis == 1:  # Left joystick Y axis
            self._vel_x = -1 * event.value * self._vel_x_max
        elif event.axis == 2:  # Right joystick X axis
            self._vel_yaw = -1 *  event.value * self._vel_yaw_max

    def disable(self):
        self.enable = False

    @property
    def vel_x(self):
        return self._vel_x

    @property
    def vel_y(self):
        return self._vel_y

    @property
    def vel_yaw(self):
        return self._vel_yaw

    @property
    def a_pressed(self):
        return self._a_pressed

    @property
    def b_pressed(self):
        return self._b_pressed


if __name__ == '__main__':
    joy = Gamepad()

    # Main loop
    while True:
        joy.update()
        if joy.connected:
            print(joy.vel_x, joy.vel_y, joy.vel_yaw, joy.a_pressed, joy.b_pressed)
        time.sleep(0.01)
