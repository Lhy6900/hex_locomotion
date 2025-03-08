# state_estimation_type = ["base_height", "base_lin_vel"]
state_estimation_type = [
    # "none"
    # "base_force",
    # "base_height",
    "base_lin_vel",
    # "calf_angular_velocity",
    # "calf_force",
    # "calf_linear_velocity",
    # "calf_position",
    # "foot_angular_velocity",
    # "foot_force",
    # "foot_linear_velocity",
    # "foot_position"
]
# state_estimation_type = ["base_height"]
import os
from datetime import datetime
from rl2_legged_gym.rl_env import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from rl2_legged_gym.utils.helpers import class_to_dict, update_class_from_dict, parse_sim_params, get_load_path, \
    update_cfg_from_args, get_args
from DreamWaQ.runners.on_policy_runner import OnPolicyRunner, HexOnPolicyRunner
from visualization.play_helper import play_policy
import torch

def prepare_args(env_cfg: ManagerBasedRLEnvCfg, train_cfg):
    args = get_args()
    env_cfg, train_cfg = update_cfg_from_args(env_cfg, train_cfg, args)
    if args.rl_device != env_cfg.sim_data.device:
        print("[NOTICE]Policy and sim are not on the same device. This will leads to lower training speed.")
    return args, env_cfg, train_cfg


def launch(env, args, path, train_cfg):
    log_root = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'logs', train_cfg.runner.experiment_name)
    log_dir = os.path.join(log_root, datetime.now().strftime('%b%d_%H-%M-%S') + '_' + train_cfg.runner.run_name)
    # TODO 把这个东西，在代码完成后，写到args里面

    runner = HexOnPolicyRunner(
        env,
        train_cfg,
        log_dir,
        state_estimation_type=state_estimation_type,
        device=args.rl_device
    )
    if train_cfg.runner.resume == True and path != None:
        runner.load(path)
    return runner


def play(args, path, env_cfg: ManagerBasedRLEnvCfg, train_cfg):
    env_cfg.sim_data.num_envs = min(env_cfg.sim_data.num_envs, 64)
    env_cfg.sim_data.headless = False
    env = ManagerBasedRLEnv(env_cfg)

    runner = HexOnPolicyRunner(env, train_cfg, None, device=args.rl_device,
                               state_estimation_type=state_estimation_type)  # TODO 待修改
    policy = runner.policy

    if path is not None:
        policy.load_state_dict(torch.load(path)['model_state_dict'], strict=False)
    play_policy(policy, env, video_path=os.path.join(os.path.dirname(os.path.realpath(path)), "video"))


if __name__ == '__main__':
    # change below lines for your own env
    from DreamWaQ.training_config import RunnerCfg, HexRunnerCfg
    from rl2_legged_gym.envs import base_cfg, ostrich_cfg, hex_cfg

    train_cfg = HexRunnerCfg()
    env_cfg: ManagerBasedRLEnvCfg = hex_cfg
    # path = "logs/drwamwaq_noise0.2_scale1_base_height/Feb28_12-38-35_HexMini/model_6500.pt"
    path = "logs/debug/Mar06_06-16-30_HexMini/model_500.pt"
    # change up lines for your own env

    args, env_cfg, train_cfg = prepare_args(env_cfg, train_cfg)
    if args.play:
        play(args, path, env_cfg, train_cfg)
        exit()
    else:
        env = ManagerBasedRLEnv(env_cfg)
        runner = launch(env, args, path, train_cfg)
        runner.learn(num_learning_iterations=train_cfg.runner.max_iterations)
