import os
import cv2
from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil


class VideoRecord:
    def __init__(self, env, file_path, name, step):
        self.env = env
        self.step = step
        self.file_path = file_path
        self.name = name
        if not name.endswith(".mp4"):
            name += ".mp4"
        self.video_path = os.path.join(file_path, name)
        if not os.path.exists(file_path):
            os.makedirs(file_path)
        self.tmp_path = os.path.join(file_path, "tmp.png")
        self.env.gym.write_camera_image_to_file(self.env.sim, self.env.envs[0],
                                                self.env.camera_handle, gymapi.IMAGE_COLOR,
                                                self.tmp_path)
        first_image = cv2.imread(self.tmp_path)
        height, width, layers = first_image.shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 使用 mp4 编码
        self.video = cv2.VideoWriter(self.video_path, fourcc, int(1 / env.dt), (width, height))

    def record(self):
        if self.step <= 0:
            self.video.release()
            return None
        else:
            self.env.gym.write_camera_image_to_file(self.env.sim, self.env.envs[0],
                                                    self.env.camera_handle, gymapi.IMAGE_COLOR,
                                                    self.tmp_path)
            frame = cv2.imread(self.tmp_path)
            self.video.write(frame)
            os.remove(self.tmp_path)
            self.step -= 1
            return self
