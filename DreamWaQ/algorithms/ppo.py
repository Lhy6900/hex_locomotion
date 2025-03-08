import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn import functional

from DreamWaQ.modules import ActorCritic
from DreamWaQ.storage import RolloutStorage
from DreamWaQ.storage.rollout_storage import HexRolloutStorage
from DreamWaQ.training_config import RunnerCfg


class PPO:
    def __init__(
            self,
            actor_critic: ActorCritic,
            cfg: RunnerCfg,
            device="cpu",
    ):
        self.actor_critic = actor_critic
        self.actor_critic.to(device)
        self.storage = None  # initialized later
        self.cfg = cfg
        self.device = device

        self.learning_rate = self.cfg.algorithm.learning_rate
        self.entropy_coef = self.cfg.algorithm.entropy_coef
        self.kl_weight = self.cfg.algorithm.kl_weight

        # for A2C
        self.optimizer = optim.Adam(
            self.actor_critic.parameters(), lr=self.cfg.algorithm.learning_rate
        )
        # for VAE
        self.vae_optimizer = optim.Adam(
            self.actor_critic.vae.parameters(),
            lr=self.cfg.algorithm.vae_learning_rate,
        )

        self.transition = RolloutStorage.Transition()

    def init_storage(
            self,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            privileged_obs_shape,
            obs_history_shape,
            action_shape,
            height_estimtion_shape
    ):
        self.storage = RolloutStorage(
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            privileged_obs_shape,
            obs_history_shape,
            action_shape,
            height_estimtion_shape,
            self.device,
        )

    def test_mode(self):
        self.actor_critic.eval()

    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, priviledged_obs, obs_history, base_vel, cv):
        # Compute the actions and values
        self.transition.actions = self.actor_critic.act_student(
            obs, obs_history
        ).detach()
        self.transition.values = self.actor_critic.evaluate(
            obs, priviledged_obs, base_vel
        ).detach()
        self.transition.actions_log_prob = (
            self.actor_critic.get_actions_log_prob(
                self.transition.actions
            ).detach()
        )
        self.transition.action_mean = (
            self.actor_critic.action_mean.detach()
        )
        self.transition.action_sigma = (
            self.actor_critic.action_std.detach()
        )
        # need to record obs, privileged_obs, base_vel before env.step()
        self.transition.observations = obs.detach()
        # self.transition.critic_observations = obs
        self.transition.privileged_observations = priviledged_obs.detach()
        self.transition.obs_histories = obs_history.detach()
        self.transition.base_vel = base_vel.detach()
        self.transition.cv = cv
        return self.transition.actions

    def process_env_step(self, rewards, dones, next_obs, infos):
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones.clone()
        self.transition.env_bins = None
        self.transition.next_observations = next_obs.clone()
        # Bootstrapping on time outs
        if "time_outs" in infos:
            self.transition.rewards += self.cfg.algorithm.gamma * torch.squeeze(
                self.transition.values
                * infos["time_outs"].unsqueeze(1).to(self.device),
                1,
            )

        # Record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()

    def compute_returns(
            self,
            last_critic_obs,
            last_critic_privileged_obs,
            last_base_vel,
    ):
        last_values = self.actor_critic.evaluate(
            last_critic_obs,
            last_critic_privileged_obs,
            last_base_vel,
        ).detach()
        self.storage.compute_returns(
            last_values, self.cfg.algorithm.gamma, self.cfg.algorithm.lam
        )

    def update(self, it):
        mean_value_loss = 0
        mean_entropy_loss = 0
        mean_surrogate_loss = 0
        mean_recons_loss = 0
        mean_est_loss = 0
        mean_kld_loss = 0
        mean_kl_div = 0

        generator = self.storage.mini_batch_generator(
            self.cfg.algorithm.num_mini_batches,
            self.cfg.algorithm.num_learning_epochs,
        )
        for (
                obs_batch,
                critic_obs_batch,
                privileged_obs_batch,
                obs_history_batch,
                actions_batch,
                target_values_batch,
                advantages_batch,
                returns_batch,
                old_actions_log_prob_batch,
                old_mu_batch,
                old_sigma_batch,
                env_bins_batch,
                base_vel_batch,
                dones_batch,
                next_obs_batch, cv, estimation_height_batch
        ) in generator:
            self.actor_critic.act_student(
                obs_batch, obs_history_batch
            )
            actions_log_prob_batch = (
                self.actor_critic.get_actions_log_prob(
                    actions_batch
                )
            )
            value_batch = self.actor_critic.evaluate(
                obs_batch,
                privileged_obs_batch,
                base_vel_batch,
            )
            mu_batch = self.actor_critic.action_mean
            sigma_batch = self.actor_critic.action_std
            entropy_batch = self.actor_critic.entropy

            kl = torch.sum(
                torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (
                        torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (
                        2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
            kl_mean = torch.mean(kl)

            # KL
            if self.cfg.algorithm.desired_kl != None and self.cfg.algorithm.schedule == 'adaptive':
                with torch.inference_mode():

                    if kl_mean > self.cfg.algorithm.desired_kl * 2.0:
                        self.learning_rate = max(5e-5, self.learning_rate / 1.2)
                    elif kl_mean < self.cfg.algorithm.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(5e-3, self.learning_rate * 1.2)
                    # print("Learning_rate:",self.learning_rate," KL:",kl_mean)

                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = self.learning_rate
                    for param_group in self.vae_optimizer.param_groups:
                        param_group['lr'] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio,
                                                                               1.0 - self.cfg.algorithm.clip_param,
                                                                               1.0 + self.cfg.algorithm.clip_param)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.cfg.algorithm.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.cfg.algorithm.clip_param,
                    self.cfg.algorithm.clip_param)
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = (
                    surrogate_loss
                    + self.cfg.algorithm.value_loss_coef * value_loss
                    - self.entropy_coef * entropy_batch.mean()
            )

            # Gradient step
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.actor_critic.parameters(),
                self.cfg.algorithm.max_grad_norm,
            )
            self.optimizer.step()
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy_loss += entropy_batch.mean().item()
            mean_kl_div += kl_mean.item()

            for _ in range(self.cfg.algorithm.num_adaptation_module_substeps):
                self.vae_optimizer.zero_grad()
                if self.cfg.policy.num_height_estimation != 0:
                    est_batch = torch.cat((base_vel_batch, estimation_height_batch), dim=-1)
                else:
                    est_batch = base_vel_batch
                vae_loss_dict = self.actor_critic.vae.loss_fn(
                    obs_history_batch,
                    next_obs_batch,
                    est_batch,
                    self.kl_weight,
                )
                valid = (dones_batch == 0).squeeze()
                vae_loss = torch.mean(
                    vae_loss_dict["loss"][valid]
                )

                vae_loss.backward()

                nn.utils.clip_grad_norm_(
                    self.actor_critic.vae.parameters(),
                    self.cfg.algorithm.max_grad_norm,
                )
                self.vae_optimizer.step()
                with torch.no_grad():
                    recons_loss = torch.mean(
                        vae_loss_dict["recons_loss"][valid]
                    )
                    est_loss = torch.mean(
                        vae_loss_dict["est_loss"][valid]
                    )
                    kld_loss = torch.mean(
                        vae_loss_dict["kld_loss"][valid]
                    )

                mean_recons_loss += recons_loss.item()
                mean_est_loss += est_loss.item()
                mean_kld_loss += kld_loss.item()

        num_updates = (
                self.cfg.algorithm.num_learning_epochs
                * self.cfg.algorithm.num_mini_batches
        )
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy_loss /= num_updates
        mean_recons_loss /= (
                num_updates * self.cfg.algorithm.num_adaptation_module_substeps
        )
        mean_est_loss /= (
                num_updates * self.cfg.algorithm.num_adaptation_module_substeps
        )
        mean_kld_loss /= (
                num_updates * self.cfg.algorithm.num_adaptation_module_substeps
        )
        mean_kl_div /= num_updates
        self.storage.clear()

        return (
            mean_value_loss,
            mean_surrogate_loss,
            mean_entropy_loss,
            mean_recons_loss,
            mean_est_loss,
            mean_kld_loss,
            mean_kl_div
        )


class HexPPO(PPO):
    def __init__(self, actor_critic: ActorCritic, cfg: RunnerCfg, device="cpu"):
        super().__init__(actor_critic, cfg, device)
        self.actor_critic = actor_critic
        self.actor_critic.to(device)
        self.storage = None  # initialized later
        self.cfg = cfg
        self.device = device

        # for sensor_simulator
        if self.actor_critic.state_estimation_flag:
            # 0. get all params
            all_params = list(self.actor_critic.parameters())
            # 1. get state estimator params
            sensor_simulator_params = list(self.actor_critic.sensor_simulator.parameters())
            # 2. filter
            sensor_simulator_param_ids = {id(p) for p in sensor_simulator_params}
            actor_critic_params = [p for p in all_params if id(p) not in sensor_simulator_param_ids]
            # 3. initialize optimizer
            # 3.1 A2C
            self.optimizer = optim.Adam(
                actor_critic_params,
                lr=self.cfg.algorithm.learning_rate,
            )
            # 3.2 state estimator
            if self.actor_critic.state_estimation_flag:
                self.sensor_simulator_optimizer = optim.Adam(
                    sensor_simulator_params,
                    lr=self.cfg.algorithm.state_estimator_learning_rate,
                )
        else:
            # A2C
            self.optimizer = optim.Adam(
                self.actor_critic.parameters(), lr=self.cfg.algorithm.learning_rate, weight_decay=0.01
            )

        self.transition = HexRolloutStorage.Transition()
        self.kl_weight = self.cfg.algorithm.kl_weight

    def init_storage(
            self,
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            privileged_obs_shape,
            obs_history_shape,
            action_shape,
            estimation_values_shape
    ):
        self.storage = HexRolloutStorage(
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            privileged_obs_shape,
            obs_history_shape,
            action_shape,
            estimation_values_shape,
            self.device,
        )

    def test_mode(self):
        self.actor_critic.eval()

    def train_mode(self):
        self.actor_critic.train()

    def act(self, obs, priviledged_obs, obs_history, estimation_values, cv):
        # Compute the actions and values
        self.transition.actions = self.actor_critic.get_actor_output(obs, obs_history).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.values = self.actor_critic.get_critic_output(obs, priviledged_obs, estimation_values).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        # need to record obs, privileged_obs, base_vel before env.step()
        self.transition.observations = obs.detach()
        # self.transition.critic_observations = obs
        self.transition.privileged_observations = priviledged_obs.detach()
        self.transition.obs_histories = obs_history.detach()
        self.transition.estimation_values = estimation_values.detach()
        self.transition.cv = cv
        return self.transition.actions

    def compute_returns(
            self,
            last_critic_obs,
            last_critic_privileged_obs,
            state_estimation_values,
    ):
        last_values = self.actor_critic.get_critic_output(
            last_critic_obs,
            last_critic_privileged_obs,
            state_estimation_values,
        ).detach()
        self.storage.compute_returns(
            last_values, self.cfg.algorithm.gamma, self.cfg.algorithm.lam
        )

    def update(self, it):
        mean_value_loss = 0
        mean_entropy_loss = 0
        mean_surrogate_loss = 0
        mean_recons_loss = 0  # VAE
        mean_est_loss = 0  # VAE
        mean_kld_loss = 0  # VAE
        mean_kl_div = 0
        moe_load_loss = 0  # MOE
        sensor_simulator_loss_dict = {}

        generator = self.storage.mini_batch_generator(
            self.cfg.algorithm.num_mini_batches,
            self.cfg.algorithm.num_learning_epochs,
        )
        for (
                obs_batch,
                critic_observations_batch,
                privileged_obs_batch,
                obs_history_batch,
                actions_batch,
                target_values_batch,
                advantages_batch,
                old_mu_batch,
                old_sigma_batch,
                returns_batch,
                old_actions_log_prob_batch,
                env_bins_batch,
                dones_batch,
                next_obs_batch,
                cv,
                estimation_values_batch
        ) in generator:

            self.actor_critic.get_actor_output(
                obs_batch, obs_history_batch
            )
            actions_log_prob_batch = (
                self.actor_critic.get_actions_log_prob(
                    actions_batch
                )
            )
            value_batch = self.actor_critic.get_critic_output(
                obs_batch,
                privileged_obs_batch,
                estimation_values_batch,
            )
            mu_batch = self.actor_critic.action_mean
            sigma_batch = self.actor_critic.action_std
            entropy_batch = self.actor_critic.entropy

            kl = torch.sum(
                torch.log(sigma_batch / old_sigma_batch + 1.e-5) + (
                        torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) / (
                        2.0 * torch.square(sigma_batch)) - 0.5, axis=-1)
            kl_mean = torch.mean(kl)

            # KL
            if self.cfg.algorithm.desired_kl is not None and self.cfg.algorithm.schedule == 'adaptive':
                with torch.inference_mode():

                    if kl_mean > self.cfg.algorithm.desired_kl * 2.0:
                        self.learning_rate = max(5e-5, self.learning_rate / 1.2)
                    elif kl_mean < self.cfg.algorithm.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(5e-3, self.learning_rate * 1.2)
                    # print("Learning_rate:",self.learning_rate," KL:",kl_mean)

                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = self.learning_rate

                    if self.actor_critic.state_estimation_flag:
                        for param_group in self.sensor_simulator_optimizer.param_groups:
                            param_group['lr'] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(ratio,
                                                                               1.0 - self.cfg.algorithm.clip_param,
                                                                               1.0 + self.cfg.algorithm.clip_param)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.cfg.algorithm.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.cfg.algorithm.clip_param,
                    self.cfg.algorithm.clip_param)
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = (
                    surrogate_loss * 10 # 0.002
                    + self.cfg.algorithm.value_loss_coef * value_loss # value_loss_coef = 1 0.012
                    - self.entropy_coef * entropy_batch.mean() # entropy_coef 0.0015 25 0.0375
            )

            # Gradient step
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.actor_critic.parameters(),
                self.cfg.algorithm.max_grad_norm,
            )
            self.optimizer.step()
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy_loss += entropy_batch.mean().item()
            mean_kl_div += kl_mean.item()

            # state estimation part
            if self.actor_critic.state_estimation_flag:
                for _ in range(self.cfg.algorithm.num_adaptation_module_substeps):
                    self.sensor_simulator_optimizer.zero_grad()
                    sensor_simulator_loss_dict = self.actor_critic.sensor_simulator.loss_fn(
                        obs_history=obs_history_batch,
                        next_obs=next_obs_batch,
                        ground_truth=estimation_values_batch,
                        kl_weight=self.kl_weight
                    )
                    valid = (dones_batch == 0).squeeze()
                    sensor_simulator_loss = torch.mean(
                        sensor_simulator_loss_dict["loss"][valid]
                    )
                    if "moe_load_loss" in sensor_simulator_loss_dict.keys():
                        moe_load_loss = sensor_simulator_loss_dict["moe_load_loss"]
                    else:
                        moe_load_loss = torch.tensor(0.0, device=sensor_simulator_loss.device)

                    sensor_simulator_loss += moe_load_loss

                    sensor_simulator_loss.backward()

                    nn.utils.clip_grad_norm_(
                        self.actor_critic.sensor_simulator.parameters(),
                        self.cfg.algorithm.max_grad_norm,
                    )
                    self.sensor_simulator_optimizer.step()
                    with torch.no_grad():
                        recons_loss = torch.mean(
                            sensor_simulator_loss_dict["recons_loss"][valid]
                        )
                        est_loss = torch.mean(
                            sensor_simulator_loss_dict["est_loss"][valid]
                        )
                        kld_loss = torch.mean(
                            sensor_simulator_loss_dict["kld_loss"][valid]
                        )

                    mean_recons_loss += recons_loss.item()
                    mean_est_loss += est_loss.item()
                    mean_kld_loss += kld_loss.item()

        num_updates = (
                self.cfg.algorithm.num_learning_epochs
                * self.cfg.algorithm.num_mini_batches
        )
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy_loss /= num_updates

        mean_est_loss /= (
                num_updates * self.cfg.algorithm.num_adaptation_module_substeps
        )

        mean_kl_div /= num_updates
        self.storage.clear()

        return (
            mean_value_loss,
            mean_surrogate_loss,
            mean_entropy_loss,
            mean_recons_loss,
            mean_est_loss,
            mean_kld_loss,
            mean_kl_div,
            moe_load_loss,
            sensor_simulator_loss_dict
        )
