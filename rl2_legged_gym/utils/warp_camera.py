import os
import sys
import numpy as np
import torch
import warp as wp
import time

"""
使用Nvidia/warp并行化查询射线到trimesh的距离, 加速深度相机渲染
"""


@wp.kernel
def render_depth_pinhole(mesh: wp.uint64, 
         cam_pos: wp.array(dtype=float), # [num_env * 3] 相机位置
         num_env: int,
         width: int, # 图像宽度
         height: int, # 图像高度
         depths: wp.array(dtype=float), # [num_env * width * height] 深度图像结果
         intrinsics: wp.array(dtype=float), # [num_env * 4] 相机内参[fx, fy, cx, cy]
         extrinsics: wp.array(dtype=float), # [num_env * 3 * 3] 相机旋转矩阵
         ):
    tid = wp.tid()
    env_id = tid // (width * height)
    # 模拟相机采用xyz-前左上的坐标系，即成像平面为zOy平面，与通常的相机坐标系不同
    y = (tid - (env_id * width * height)) % width
    z = (tid - (env_id * width * height)) // width
    intrinsic_id = env_id * 4
    sy = - intrinsics[intrinsic_id + 0] * (float(y) - intrinsics[intrinsic_id + 2]) / float(intrinsics[intrinsic_id + 2])
    sz = - intrinsics[intrinsic_id + 1] * (float(z) - intrinsics[intrinsic_id + 3]) / float(intrinsics[intrinsic_id + 3])
    cam_pos_id = env_id * 3
    ro = wp.vec3f(cam_pos[cam_pos_id + 0], cam_pos[cam_pos_id + 1], cam_pos[cam_pos_id + 2])
    rd = wp.vec3f(1., sy, sz)
    extrinsic_id = env_id * 9
    rd = wp.vec3f(extrinsics[extrinsic_id + 0] * rd[0] + 
                    extrinsics[extrinsic_id + 1] * rd[1] + 
                    extrinsics[extrinsic_id + 2] * rd[2],
                  extrinsics[extrinsic_id + 3] * rd[0] + 
                    extrinsics[extrinsic_id + 4] * rd[1] + 
                    extrinsics[extrinsic_id + 5] * rd[2],
                  extrinsics[extrinsic_id + 6] * rd[0] + 
                    extrinsics[extrinsic_id + 7] * rd[1] + 
                    extrinsics[extrinsic_id + 8] * rd[2])
    rd = wp.normalize(rd)

    query = wp.mesh_query_ray(mesh, ro, rd, 1.0e6)
    if query.result:
        dist = query.t
        depth = dist / wp.sqrt(sy*sy + sz*sz + 1.)
    else:
        depth = 1.0e6

    depths[tid] = depth

class WarpDepth:
    def __init__(self, points=None, indices=None, 
                 num_env=1, 
                 height=90, width=120, intrinsics=[1., 0.75, 45, 60], 
                 device="cuda:0"):
        self.num_env = num_env
        self.height = height
        self.width = width
        self.device = device
        self.cam_pos = wp.array(np.zeros((num_env, 3), dtype=np.float32))
        # create wp mesh
        self.mesh = wp.Mesh(
            points=wp.array(points, dtype=wp.vec3), velocities=None, indices=wp.array(indices, dtype=int)
        )
        self.depths = wp.zeros(self.num_env * self.width * self.height, dtype=float)
        self.intrinsics = wp.array(np.array(intrinsics*self.num_env, dtype=np.float32))
        self.extrinsics = wp.array(np.zeros((num_env, 3, 3)).astype(np.float32))

    def render_pinhole(self):
        # with wp.ScopedTimer("render"):
        wp.launch(
            kernel=render_depth_pinhole,
            dim=self.num_env * self.width * self.height,
            inputs=[self.mesh.id, 
                    self.cam_pos, 
                    self.num_env,
                    self.width, 
                    self.height, 
                    self.depths, 
                    self.intrinsics,
                    self.extrinsics],
            device=self.device,
        )