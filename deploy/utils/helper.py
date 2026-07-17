"""
@Author: Yang Xuekang
@E-mail: yangxuekang@sjtu.edu.cn
@Date  : 2025/1/1
"""

import numpy as np
from scipy.spatial.transform import Rotation as R


def change_obs_index(ori_obs, change_direction=False):
    """
    :param ori_obs: 由hex sdk采集到的观察值是前左腿、中左腿、后左腿、前右腿、中右腿、后右腿的顺序，需要改成isaac gym顺序
    :return: 顺序转换好的obs
    :param change_direction: sdk 定义的方向是否与policy一致
    ori_obs FL(0:9) ML(9:18) RL(18:27) FR(27:36) MR(36:45) RR(45:54)
    -->
    poy obs FL(0:9) FR(9:18) ML(18:27) MR(27:36) RL(36:45) RR(45:54)

    """
    isaac_gym_obs = np.zeros(18 * 3 + 10)
    isaac_gym_obs[0:9] = ori_obs[0:9]  # 1. FL -> FL
    isaac_gym_obs[9:18] = ori_obs[27:36]  # 2. ML -> FR
    isaac_gym_obs[18:27] = ori_obs[9:18]  # 3. RL -> ML
    isaac_gym_obs[27:36] = ori_obs[36:45]  # 4. FR -> MR
    isaac_gym_obs[36:45] = ori_obs[18:27]  # 5. MR -> RL
    isaac_gym_obs[45:54] = ori_obs[45:54]  # 6. RR -> RR
    isaac_gym_obs[54:] = ori_obs[54:]  # 7. imu

    if change_direction:
        return np.concatenate([isaac_gym_obs[:54] * -1, isaac_gym_obs[54:]])
    else:
        return isaac_gym_obs


def change_cmd_index(isaac_gym_cmd, change_direction=False):
    """
    :param isaac_gym_cmd: 按isaac gym 腿顺序的policy的输出
    :param change_direction: sdk 定义的方向是否与policy一致
    :return: 以hex sdk顺序定义的cmd
    poy cmd FL(0:3) FR(3:6) ML(6:9) MR(9:12) RL(12:15) RR(15:18)
    skd cmd FL(0:3) ML(6:9) RL(12:15) FR(3:6) MR(9:12) RR(15:18)
    """
    sdk_cmd = np.zeros(18)
    sdk_cmd[0:3] = isaac_gym_cmd[0:3]       # 1. FL -> FL
    sdk_cmd[3:6] = isaac_gym_cmd[6:9]       # 2. ML -> FR
    sdk_cmd[6:9] = isaac_gym_cmd[12:15]     # 3. RL -> ML
    sdk_cmd[9:12] = isaac_gym_cmd[3:6]      # 4. FR -> MR
    sdk_cmd[12:15] = isaac_gym_cmd[9:12]    # 5. MR -> RL
    sdk_cmd[15:18] = isaac_gym_cmd[15:18]   # 6. RR -> RR

    if change_direction:
        return sdk_cmd * -1
    else:
        return sdk_cmd


def change_axis(data):
    vector = data.copy()
    q = R.from_euler('z', 90, degrees=True)
    vector = q.apply(vector)
    return vector
