#! python3
# -*- encoding: utf-8 -*-
'''
@File    :   joystick.py
@Time    :   2023/05/13 15:14:42
@Author  :   Cao Zhanxiang 
@Version :   1.0
@Contact :   caozx1110@163.com
@License :   (C)Copyright 2023
@Desc    :   xbox series x controller
'''

from typing import Any
from inputs import get_gamepad
import time
import warnings

class Gamepad:
    def __init__(self, cfg=None) -> None:
        self.cfg = cfg
        # self.gp = Gamepad()
        self._vel_x = 0.
        self._vel_y = 0.
        self._vel_yaw = 0.
        
        self._a_pressed = False
        self._b_pressed = False
        self._x_pressed = False
        self._y_pressed = False
        
        self._vel_x_max = self.cfg.vel_x_max
        self._vel_y_max = self.cfg.vel_y_max
        self._vel_yaw_max = self.cfg.vel_yaw_max
        
        self.enable = True
        self.connected = True
    
    def update(self):
        # print(self.vel_x, self.vel_y, self._vel_yaw)
        try:
            events = get_gamepad()
            for event in events:
                self._analysis(event)
            # temp
            # self._vel_y = 0.
            # self._vel_yaw = 0.
        except:
            self.connected = False
            warnings.warn('Gamepad is not connected!')
            
    def run_thread(self):
        while self.enable:
            self.update()
        
    def disable(self):
        self.enable = False
            
    def _analysis(self, event):
        # print(event.state)
        if event.ev_type == 'Key' and event.code == 'BTN_SOUTH':
            self._a_pressed = bool(event.state)
        elif event.ev_type == 'Key' and event.code == 'BTN_EAST':
            self._b_pressed = bool(event.state)
        elif event.ev_type == 'Key' and event.code == 'BTN_NORTH':
            self._x_pressed = bool(event.state)
        elif event.ev_type == 'Key' and event.code == 'BTN_WEST':
            self._y_pressed = bool(event.state)
        elif event.ev_type == 'Absolute' and event.code == 'ABS_X':
            self._vel_y = -0.75 * event.state / 32767 * self._vel_y_max
            pass
        elif event.ev_type == 'Absolute' and event.code == 'ABS_Y':
            self._vel_x = -0.75 * event.state / 32767 * self._vel_x_max
        elif event.ev_type == 'Absolute' and event.code == 'ABS_RX':
            self._vel_yaw = event.state / 32767 * self._vel_yaw_max
        else:
            pass
        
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
    while True:
        joy.update()
        print(joy.vel_x, joy.vel_y, joy.vel_yaw, joy.a_pressed, joy.b_pressed)
        