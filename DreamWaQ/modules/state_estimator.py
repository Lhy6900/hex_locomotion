import math

import torch.nn as nn
import torch
from torch.distributions import Normal
from torch.nn import functional
from DreamWaQ.modules.cbp_linear import CBPLinear


class VAE(nn.Module):
    def __init__(
            self,
            num_obs,
            num_history,
            num_latent,
            num_est,
            activation,
            encoder_hidden_dims=[512, 256],
            decoder_hidden_dims=[512, 256, 128],
    ):
        super().__init__()
        self.num_obs = num_obs
        self.num_his = num_history
        self.num_latent = num_latent
        self.num_est = num_est

        self.encoder = encoder(
            num_history * num_obs,
            self.num_latent * 2 + self.num_est * 2,  # 4 is the front height
            activation,
            encoder_hidden_dims,
        )

        self.decoder = decoder(
            self.num_latent + self.num_est,
            num_obs,  # num_obs
            activation,
            decoder_hidden_dims,
        )

    def encode(self, obs_history):
        encoded = self.encoder(obs_history)
        latent_mu = encoded[:, :self.num_latent]
        latent_var = encoded[:, self.num_latent:self.num_latent * 2]
        est_mu = encoded[:, self.num_latent * 2:self.num_latent * 2 + self.num_est]
        est_var = encoded[:, self.num_latent * 2 + self.num_est:self.num_latent * 2 + self.num_est * 2]
        return [latent_mu, latent_var, est_mu, est_var]

    def decode(self, z, est):
        input = torch.cat([z, est], dim=1)
        output = self.decoder(input)
        return output

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        :param mu: (Tensor) Mean of the latent Gaussian
        :param logvar: (Tensor) Standard deviation of the latent Gaussian
        :return: eps * std + mu
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu

    def forward(self, obs_history):
        latent_mu, latent_var, est_mu, est_var = self.encode(obs_history)
        latent_var = torch.clip(latent_var, max=0.5)
        est_var = torch.clip(est_var, max=0.5)
        z = self.reparameterize(latent_mu, latent_var)
        est = self.reparameterize(est_mu, est_var)
        return [z, est], [latent_mu, latent_var, est_mu, est_var]

    def loss_fn(self, obs_history, obs_next, real, kld_weight=1.0):
        [z, est], [latent_mu, latent_var, est_mu, est_var] = self.forward(obs_history)

        # Body velocity estimation loss
        est_loss = functional.mse_loss(real, est, reduction="none").mean(-1).clamp(0, 1.0)
        # MSE of obs in VAE loss
        recons_obs = self.decode(z, est)
        recons_loss = functional.mse_loss(recons_obs, obs_next, reduction="none").mean(  # obs_next
            -1
        ).clamp(0, 1.0)

        # KL divergence as latent loss
        # KL in VAE = -0.5sum(1+log(σ^2)-miu^2-σ^2)
        kld_loss = -0.5 * torch.sum(
            1 + latent_var - latent_mu ** 2 - latent_var.exp(), dim=1
        )

        loss = recons_loss + 5 * est_loss + kld_weight * kld_loss
        return {
            "loss": loss,
            "recons_loss": recons_loss,
            "est_loss": est_loss,
            "kld_loss": kld_loss,
        }

    def sample(self, obs_history):
        """
        :return estimation = [z, vel]
        :dim(z) = num_latent
        :dim(vel) = 3
        """
        estimation, output = self.forward(obs_history)
        return estimation, output

    def inference(self, obs_history):
        """
        return [latent_mu, vel_mu, h_mu]
        """
        _, latent_params = self.forward(obs_history)
        latent_mu, latent_var, est_mu, est_var = latent_params
        return [latent_mu, est_mu]

    def inference_action(self, obs_history):
        """
        return reconstructed action
        """
        [z, est], [latent_mu, latent_var, est_mu, est_var] = self.forward(obs_history)
        recons_obs = self.decode(latent_mu, est_mu)
        action = recons_obs[:, -12:]
        return action


class encoder(nn.Module):
    def __init__(self, input_size, output_size, activation, hidden_dims):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation

        module = []
        module.append(nn.Linear(self.input_size, hidden_dims[0]))
        module.append(self.activation)
        for i in range(len(hidden_dims) - 1):
            module.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            module.append(self.activation)
        module.append(nn.Linear(hidden_dims[-1], self.output_size))
        self.encoder = nn.Sequential(*module)

    def forward(self, obs_history):
        RS_obs_history = obs_history.reshape(obs_history.shape[0], -1)
        return self.encoder(RS_obs_history)


class decoder(nn.Module):
    def __init__(self, input_size, output_size, activation, hidden_dims):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation

        module = []
        module.append(nn.Linear(self.input_size, hidden_dims[0]))
        module.append(self.activation)
        for i in range(len(hidden_dims) - 1):
            module.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            module.append(self.activation)
        module.append(nn.Linear(hidden_dims[-1], self.output_size))
        self.decoder = nn.Sequential(*module)

    def forward(self, input):
        return self.decoder(input)


class SensorSimulator(nn.Module):
    def __init__(
            self,
            num_obs,
            num_history,
            state_estimation_dim_dict,
            hidden_dims,
            num_latent,
            depth_img_size=None,
            use_moe=False,
            use_transformer=False,
            use_vae=False,
            use_variational_inference=False,
            diff=2
    ):
        super().__init__()
        # check configs
        if any([
            use_moe + use_vae > 1,
            use_transformer + use_vae > 1,
        ]):
            raise ValueError(
                "check use_moe, use_vae, use_transformer, transformer is only supported for moe.")

        self.num_obs = num_obs
        self.num_history = num_history - diff
        self.state_estimation_dim_dict = state_estimation_dim_dict
        self.hidden_dims = hidden_dims
        self.depth_img_size = depth_img_size
        # choose which architecture to use
        self.use_moe = use_moe
        self.use_vae = use_vae
        self.use_transformer = use_transformer
        self.use_variational_inference = use_variational_inference

        # uncertainty loss -> log_vars
        self.w_uncertainty_loss = nn.Parameter(torch.ones(len(state_estimation_dim_dict), 1), requires_grad=True)

        # moe loss buffer
        self.moe_loss = 0
        self.diff = diff
        self.softmax = torch.nn.Softmax(dim=1)

        if use_vae:
            # VAE -> Dreamwaq
            self.vae = VAE(
                num_obs=num_obs,
                num_history=num_history,
                num_latent=num_latent,
                num_est=self.total_state_estimation_dims,
                activation=nn.ELU(),
            )
        else:
            # 0. shape_converter
            self.base_shaper = nn.Linear(self.num_obs, self.hidden_dims)

            if self.use_transformer:
                # 1. use transformer_encoder as base encoder
                self.encoder = TransformerEncoderFeatureExtractor(
                    d_model=self.hidden_dims,  # dim of obs
                    num_head=4,
                    num_layers=1,
                    dim_feedforward=self.hidden_dims,
                    max_seq_len=self.num_history,
                    dropout=0.1
                )
            else:
                # 1. use mlp as base encoder
                # self.lr1 = nn.Linear(self.num_history * self.hidden_dims, self.hidden_dims)
                # self.lr2 = nn.Linear(self.hidden_dims, self.num_history * self.hidden_dims)
                # self.act = nn.ELU()
                # self.cbp_lr = CBPLinear(
                #     in_layer=self.lr1,
                #     out_layer=self.lr2,
                #     replacement_rate=1e-5,
                #     maturity_threshold=100,
                #     init="default"
                # )
                #
                # self.encoder = nn.Sequential(
                #     self.lr1,
                #     self.act,
                #     self.cbp_lr,
                #     self.lr2,
                #     self.act,
                # )

                self.encoder = nn.Sequential(
                    nn.Linear(self.num_history * self.hidden_dims, self.hidden_dims),
                    nn.ELU(),
                    nn.Linear(self.hidden_dims, self.num_history * self.hidden_dims),
                    nn.ELU()
                )
            # 2. middle level feature extraction
            if use_moe:
                self.moe = MixtureOfExperts(
                    self.hidden_dims * self.num_history,
                    num_experts=4,
                    expert_hidden_size=64,
                    expert_output_size=self.hidden_dims * self.num_history,
                    noisy_gating=True,
                    k=1
                )

            # 3. separate_dnn -> only different regression heads
            if use_variational_inference:
                self.sensor_mean_heads = nn.ModuleList(
                    [nn.Linear(self.hidden_dims * self.num_history, self.state_estimation_dim_dict[s]) for s in
                     self.state_estimation_dim_dict.keys()]
                )
                self.sensor_log_var_heads = nn.ModuleList(
                    [nn.Linear(self.hidden_dims * self.num_history, self.state_estimation_dim_dict[s]) for s in
                     self.state_estimation_dim_dict.keys()]
                )
            else:
                self.sensor_heads = nn.ModuleList(
                    [nn.Linear(self.hidden_dims * self.num_history, self.state_estimation_dim_dict[s]) for s in
                     self.state_estimation_dim_dict.keys()]
                )

        self.sensor_selector = nn.Linear(self.num_obs * self.num_history,
                                         sum(self.state_estimation_dim_dict.values()))
        self.layer_norm = nn.LayerNorm(sum(self.state_estimation_dim_dict.values()))

        if depth_img_size:
            # 3 1 1 -> shape will not change
            cnn_kernel_size = 3
            cnn_padding = 1
            cnn_stride = 1

            pooling_kernel_size = 4
            pooling_padding = 0
            pooling_stride = 4

            self.cnn = nn.Conv2d(
                in_channels=depth_img_size[0],  # depth_img_buffer length
                out_channels=1,
                kernel_size=(cnn_kernel_size, cnn_kernel_size),
                stride=(cnn_stride, cnn_stride),
                padding=(cnn_padding, cnn_padding)
            )

            # cnn_out_shape = [(H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride] + 1
            w_cnn = int(((depth_img_size[1] + 2 * cnn_padding - 1 * (cnn_kernel_size - 1) - 1) / cnn_stride) + 1)
            h_cnn = int(((depth_img_size[2] + 2 * cnn_padding - 1 * (cnn_kernel_size - 1) - 1) / cnn_stride) + 1)

            self.max_pooling = nn.MaxPool2d(
                kernel_size=(pooling_kernel_size, pooling_kernel_size),
                stride=(pooling_stride, pooling_stride),
                padding=(pooling_padding, pooling_padding)
            )

            # max_pooling_out_shape = [(H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride] + 1
            w_max_pooling = int(
                ((w_cnn + 2 * pooling_padding - 1 * (pooling_kernel_size - 1) - 1) / pooling_stride) + 1)
            h_max_pooling = int(
                ((h_cnn + 2 * pooling_padding - 1 * (pooling_kernel_size - 1) - 1) / pooling_stride) + 1)

            self.depth_img_reconstructor = nn.Linear(
                in_features=self.hidden_dims * self.num_history,
                out_features=w_max_pooling * h_max_pooling,
            )

            self.predict_max_pooling = nn.MaxPool2d(
                kernel_size=(3, 3),
                stride=(1, 1),
                padding=(1, 1)
            )

        self.criterion = nn.MSELoss(reduction="none")

    def forward(self, obs_history, depth_img_buffer, inference=False, compute_loss=False):

        if self.diff == 1:
            obs_history = torch.diff(obs_history, dim=1)
        elif self.diff == 2:
            first_order_diff = torch.diff(obs_history, dim=1)
            obs_history = torch.diff(first_order_diff, dim=1)  # second_order_diff

        # sensor selector -> generate gates
        sensor_gates = self.softmax(self.sensor_selector(obs_history.reshape(obs_history.shape[0], -1)))

        if self.use_vae:
            (z, est), (latent_mu, latent_var, est_mu, est_var) = self.vae.sample(obs_history)
            predictions = torch.cat([z, est], dim=1)
        else:
            # 0. feature shaper
            obs_history = self.base_shaper(obs_history)
            # 1. base-level feature extractor
            if self.use_transformer:
                hidden_infs = self.encoder(obs_history)
            else:
                obs_history = obs_history.reshape(obs_history.shape[0], -1)
                hidden_infs = self.encoder(obs_history)
            # 2. middle-level feature extractor
            if self.use_moe:
                hidden_infs, self.moe_loss = self.moe(hidden_infs)

            # 3. high-level feature decoder
            if self.use_variational_inference:
                # variational inference
                mean_predictions = [head(hidden_infs) for head in self.sensor_mean_heads]  # 3.1 predict mean
                mean_predictions = torch.cat(mean_predictions, dim=1)  # 注意顺序->state_estimation_type

                log_var_predictions = [head(hidden_infs) for head in self.sensor_log_var_heads]  # 3.2 predict logvar
                log_var_predictions = torch.cat(log_var_predictions, dim=1)
                log_var_predictions = torch.clip(log_var_predictions, max=0.5)  # 避免数值不稳定

                # reparameterization
                predictions = self.reparameterize(mean=mean_predictions, logvar=log_var_predictions)

            else:
                predictions = [head(hidden_infs) for head in self.sensor_heads]
                predictions = torch.cat(predictions, dim=1)

            # sensor selector -> selector sensors, hadamard product
            predictions = self.layer_norm(predictions)
            predictions = sensor_gates * predictions

        # depth image feature extraction
        if self.depth_img_size:
            depth_img_hidden = self.cnn(depth_img_buffer)
            # show_depth_maps(depth_img_hidden[10].cpu().squeeze().detach().numpy(), depth_img_hidden[10].cpu().squeeze().detach().numpy())

            depth_img_hidden = self.max_pooling(depth_img_hidden)  # B, 1, H, W

            B, C, H, W = depth_img_hidden.shape
            depth_img_reconstructed = self.depth_img_reconstructor(hidden_infs).reshape(B, C, H, W)
            depth_img_reconstructed = self.predict_max_pooling(depth_img_reconstructed) # max_pooling -> prior

            depth_img_concat = torch.cat([depth_img_hidden, depth_img_reconstructed], dim=1)

            depth_img_fusion, indices = torch.max(depth_img_concat, dim=1)  # 粗暴取max

            # show_depth_maps(depth_img_hidden[10].cpu().squeeze().detach().numpy(), depth_img_reconstructed[10].cpu().squeeze().detach().numpy())

            if compute_loss:
                return predictions, depth_img_reconstructed, depth_img_hidden
            else:
                return torch.cat([predictions, depth_img_fusion.reshape(B, -1)], dim=1)

        return predictions

    def loss_fn(self, obs_history, next_obs, ground_truth, depth_img_buffer, kl_weight):
        if self.use_vae:
            loss_dict = self.vae.loss_fn(obs_history, next_obs, ground_truth, kl_weight)
        else:
            if self.depth_img_size:
                estimations, depth_img_reconstructed, depth_img_hidden = self.forward(
                    obs_history,
                    depth_img_buffer,
                    compute_loss=True
                )
                img_recon_loss = self.criterion(depth_img_reconstructed, depth_img_hidden)
            else:
                estimations = self.forward(
                    obs_history,
                    depth_img_buffer,
                    compute_loss=True
                )
                img_recon_loss = torch.zeros_like(estimations)

            est_loss = self.criterion(estimations, ground_truth)

            # calculate loss of each tasks
            idx = 0
            sum_dim = 0
            mtl_loss_dict = {}
            mtl_uncertainty_weight_dict = {}
            loss_list = []

            for k, v in self.state_estimation_dim_dict.items():
                mtl_loss_dict[k] = est_loss[:, sum_dim:sum_dim + v].sum(dim=1).mean().item()
                base_loss = est_loss[:, sum_dim:sum_dim + v].sum(dim=1)
                loss_list.append(
                    (0.5 * torch.exp(-self.w_uncertainty_loss[idx]) * base_loss + 0.5 *
                    self.w_uncertainty_loss[idx]).unsqueeze(1)
                )

                mtl_uncertainty_weight_dict[k] = self.w_uncertainty_loss[idx].item()
                sum_dim += v
                idx += 1

            uncertainty_est_loss = torch.cat(loss_list, dim=1)

            loss_dict = {
                "loss": uncertainty_est_loss,
                "moe_load_loss": self.moe_loss,
                "recons_loss": torch.zeros_like(est_loss),
                "est_loss": est_loss,
                "kld_loss": torch.zeros_like(est_loss),
                "mtl_loss": mtl_loss_dict,
                "w_uncertainty_loss": mtl_uncertainty_weight_dict,
                "img_recon_loss": img_recon_loss
            }

        return loss_dict

    @property
    def total_state_estimation_dims(self):
        return sum(self.state_estimation_dim_dict.values())

    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        :param mean: (Tensor) Mean of the latent Gaussian
        :param logvar: (Tensor) Standard deviation of the latent Gaussian
        :return: eps * std + mu
        """
        std = torch.exp(logvar * 0.5)
        eps = torch.randn_like(std)
        return eps * std + mean


class TransformerEncoderFeatureExtractor(nn.Module):
    def __init__(self, d_model=512, num_head=4, num_layers=3, dim_feedforward=512, max_seq_len=128, dropout=0.01):
        super(TransformerEncoderFeatureExtractor, self).__init__()

        # 1. Transforemr Layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_head,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )

        # 2. Transformer Encoders
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # 3. Get PE
        self.position_encoding = self.get_positional_encoding(d_model)

    def forward(self, src):
        # 1. get shape
        batch_size, sequence_length, d_model = src.shape
        # 2. get PE
        pos_embed = self.position_encoding[:, :sequence_length, :].to(src.device)
        # 3. add PE
        src = src + pos_embed
        # 4. output
        output = self.transformer_encoder(src).view(batch_size, -1)

        return output

    def get_positional_encoding(self, d_model):
        # 1. Create the position indices (max_seq_len, d_model)
        position = torch.arange(0, 5000).unsqueeze(1).float()  # shape: (max_seq_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))  # shape: (d_model/2,)

        # 2. Calculate the sinusoidal encoding
        pe = torch.zeros(5000, d_model)  # shape: (max_seq_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)  # even indices (sin)
        pe[:, 1::2] = torch.cos(position * div_term)  # odd indices (cos)

        # 3. Add batch dimension
        pe = pe.unsqueeze(0)  # shape: (1, max_seq_len, d_model)
        return pe


class Expert(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Expert, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

        self.cbp = CBPLinear(
            in_layer=self.fc1,
            out_layer=self.fc2,
            replacement_rate=1e-5,
            maturity_threshold=100,
            init="default"
        )

        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.cbp(out)
        out = self.fc2(out)
        return out


class MixtureOfExperts(nn.Module):
    def __init__(self, hidden_dims, num_experts=4, expert_hidden_size=256, expert_output_size=256, noisy_gating=True,
                 k=2):
        super().__init__()
        self.noisy_gating = noisy_gating
        self.experts = nn.ModuleList(
            [Expert(input_size=hidden_dims, hidden_size=expert_hidden_size, output_size=expert_output_size) for
             _ in range(num_experts)]
        )

        # See paper: https://arxiv.org/abs/1701.06538 APPENDICES A, Page 13
        self.w_gate = nn.Parameter(torch.zeros(hidden_dims, num_experts), requires_grad=True)
        self.w_noise = nn.Parameter(torch.zeros(hidden_dims, num_experts), requires_grad=True)

        self.k = k
        self.num_experts = num_experts
        # used to initialize Norm(), See "_prob_in_top_k"
        self.register_buffer("mean", torch.tensor([0.0]))
        self.register_buffer("std", torch.tensor([1.0]))
        assert (k <= num_experts)

        # activation functions
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(1)

    def scv(self, x, eps=1e-10):
        # The squared coefficient of variation of a sample.
        if x.shape[0] == 1:
            return torch.tensor([0], device=x.device, dtype=x.dtype)
        return x.float().var() / (x.float().mean() ** 2 + eps)

    def _prob_in_top_k(self, clean_values, noisy_values, noise_stddev, noisy_top_values):
        """
        :param clean_values: x @ self.w_gate
        :param noisy_values: clean_logits + (noise_stddev * torch.randn_like(clean_logits))
        :param noise_stddev: self.softplus(x @ self.w_noise) + 1e-6
        :param noisy_top_values: noisy_logits.topk(k+1)
        """
        batch = clean_values.size(0)
        m = noisy_top_values.size(1)  # m = k+1
        top_values_flat = noisy_top_values.flatten()  # 展平的有噪Top+1 logits

        threshold_positions_if_in = torch.arange(batch, device=clean_values.device) * m + self.k  # 展平后第k+1(m)的索引
        threshold_if_in = torch.unsqueeze(torch.gather(top_values_flat, 0, threshold_positions_if_in), 1)  # 展平后第k+1的值
        is_in = torch.gt(noisy_values, threshold_if_in)  # 是否大于展平后第k+1的值，得到大于k+1的索引
        threshold_positions_if_out = threshold_positions_if_in - 1  # 展平后第k的索引
        threshold_if_out = torch.unsqueeze(torch.gather(top_values_flat, 0, threshold_positions_if_out), 1)  # 展平后第k的值
        normal = Normal(self.mean, self.std)
        prob_if_in = normal.cdf((clean_values - threshold_if_in) / noise_stddev)  # 求分布的概率密度函数
        prob_if_out = normal.cdf((clean_values - threshold_if_out) / noise_stddev)  # 求分布的概率密度函数
        prob = torch.where(is_in, prob_if_in, prob_if_out)
        return prob

    def noisy_top_k_gating(self, x, train):
        # x dims: [B, H], w_gate, w_noise dims: [H, E], clean_logits: [B, E]
        clean_logits = x @ self.w_gate

        if self.noisy_gating and train:
            raw_noise_stddev = x @ self.w_noise
            noise_stddev = self.softplus(raw_noise_stddev) + 1e-6
            noisy_logits = clean_logits + (noise_stddev * torch.randn_like(clean_logits))  # torch.randn_like 正态分布随机值
            logits = noisy_logits
        else:
            logits = clean_logits

        # noisy gate & calculate load loss need Top(k+1)
        # See paper: https://arxiv.org/abs/1701.06538 APPENDICES A, Page 13
        top_logits, top_indices = logits.topk(min(self.k + 1, self.num_experts), dim=1)
        top_k_logits = top_logits[:, :self.k]
        top_k_indices = top_indices[:, :self.k]
        top_k_gates = top_k_logits / (top_k_logits.sum(1, keepdim=True) + 1e-6)  # 类LayerNorm 正则

        zeros = torch.ones_like(logits, requires_grad=True) * torch.inf * (-1)
        gates = zeros.scatter(1, top_k_indices, top_k_gates)
        gates = self.softmax(gates)

        # cal load on each expert one batch
        if self.noisy_gating and self.k < self.num_experts and train:
            load = (self._prob_in_top_k(clean_logits, noisy_logits, noise_stddev, top_logits)).sum(0)
        else:
            # cal number of samples on each expert
            load = (gates > 0).sum(0)
        return gates, load

    def forward(self, hidden_infs, loss_cv_coef=1e-2):
        gates, load = self.noisy_top_k_gating(hidden_infs, self.training)
        # calculate importance loss
        importance = gates.sum(0)
        loss = loss_cv_coef * (self.scv(importance) + self.scv(load))
        # experts_out dims: [B, E, H], gates dims: [B, E]
        experts_out = torch.stack([expert(hidden_infs) for expert in self.experts]).permute(1, 0, 2)
        # gates dims: [B, E] -> [B, E, 1], then broadcast during calculation
        gates = gates.unsqueeze(dim=2)
        # hadamard product
        experts_out_through_gates = experts_out * gates
        moe_out = experts_out_through_gates.sum(dim=1)

        return moe_out, loss
