# This config is used for train.
# It will be the subclass in learning module config.
import numpy as np


class BasicRunnerCfg:
    class algorithm:
        # algorithmpass
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.015
        num_learning_epochs = 5
        num_mini_batches = 4  # mini batch size = num_envs*nsteps / nminibatches
        learning_rate = 1.e-3  # 5.e-4
        adaptation_module_learning_rate = 5.e-4
        num_adaptation_module_substeps = 5
        schedule = 'adaptive'  # could be adaptive, fixed
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.02
        max_grad_norm = 1.
        selective_adaptation_module_loss = False

    class policy:
        init_noise_std = 1.0
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        activation = 'elu'

    class runner:
        run_name = 'Test'
        experiment_name = 'GO_Expert'

        num_steps_per_env = 24  # per iteration
        max_iterations = 1500  # number of policy updates
        # logging
        save_interval = 500  # check for potential saves every this many iterations
        record_interval = -1
        # load and resume
        resume = False
        load_run = -1  # -1 = last run
        checkpoint = -1  # -1 = last saved model
        resume_path = None  # updated from load_run and chkpt


class RunnerCfg(BasicRunnerCfg):
    class algorithm(BasicRunnerCfg.algorithm):
        vae_learning_rate = 5.e-4
        kl_weight = 1.

    class policy:
        init_noise_std = 0.5
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        encoder_hidden_dims = [256, 128, 64]
        decoder_hidden_dims = [64, 128, 256]

        num_history = 6
        num_latent = 16
        num_estimation = 3  # vel & height
        num_height_estimation = 0
        activation = 'elu'

    class runner:
        run_name = 'Ostrich'
        experiment_name = 'DreamWaQ_V2.0'

        num_steps_per_env = 24  # per iteration
        max_iterations = 3000  # number of policy updates
        # logging
        save_interval = 500  # check for potential saves every this many iterations
        record_interval = 500
        # load and resume
        resume = False
        load_run = -1  # -1 = last run
        checkpoint = -1  # -1 = last saved model
        resume_path = None  # updated from load_run and chkpt


class HexRunnerCfg(BasicRunnerCfg):
    class algorithm(BasicRunnerCfg.algorithm):
        learning_rate = 1e-3
        state_estimator_learning_rate = 5.e-4
        vae_learning_rate = 5.e-4  # for dreamwaq series
        kl_weight = 1.
        entropy_coef = 0.0175
        value_loss_coef = 0.1
        schedule = 'adaptive'  # could be adaptive, fixed

    class policy:
        init_noise_std = 0.5
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        encoder_hidden_dims = [256, 128, 64]
        decoder_hidden_dims = [64, 128, 256]

        num_history = 6
        num_latent = 16
        num_estimation = 3  # vel & height
        num_height_estimation = 0
        activation = 'elu'

    class runner:
        run_name = 'HexMini'
        experiment_name = 'pure_ppo_noise_default_scale1_base_height_base_lin_vel_with_coulomb_friction'
        # experiment_name = 'drwamwaq_noise0.1_scale_not_1_base_height_base_lin_vel'

        num_steps_per_env = 40  # per iteration
        max_iterations = 30000  # number of policy updates
        # logging
        save_interval = 100  # check for potential saves every this many iterations
        record_interval = -1
        # load and resume
        resume = False
        load_run = -1  # -1 = last run
        checkpoint = -1  # -1 = last saved model
        resume_path = None  # updated from load_run and chkpt
