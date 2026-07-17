import numpy as np
import time
import mujoco
import mujoco_viewer
from scipy.spatial.transform import Rotation as R
from config.hex_config import cfg
from utils.logger import SimpleLogger as logger
from utils.visualize import visualize_helper

if __name__ == '__main__':
    log_path = 'data/temp_log.npz'
    npdata = np.load(log_path)
    dof_pos = npdata['dof_pos']
    dof_vel = npdata['dof_vel']
    base_quat = npdata['base_quat']
    base_ang_vel = npdata['base_ang_vel']
    step = dof_pos.shape[0]
    print("timestep:", step)

    model = mujoco.MjModel.from_xml_path(cfg.sim.xml_path)
    data = mujoco.MjData(model)
    viewer = mujoco_viewer.MujocoViewer(model, data)

    rotation = R.from_euler('x', 45, degrees=True)
    init_q = np.zeros(4)

    for i in range(0, step):
        if viewer.is_alive:
            data.qpos[0:3] = np.array([0, 0, 0.4])
            data.qpos[3:7] = base_quat[i]
            data.qpos[7:] = dof_pos[i] + cfg.sim.init_pos
            data.qvel[3:6] = base_ang_vel[i]
            data.qvel[6:] = dof_vel[i]
            mujoco.mj_step(model, data)
            viewer.render()

    # visualize_helper(npdata)
