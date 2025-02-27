import math
import torch.nn as nn
import torch
import numpy as np
from torch.distributions import Normal
from torch.nn import functional


class VAE(nn.Module):
    def __init__(
            self,
            num_obs,
            num_history,
            num_latent,
            num_est,
            activation="elu",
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
            use_moe=False,
            use_transformer=False,
            use_vae=False,
            use_separate_dnn=False
    ):
        super().__init__()
        # check configs
        if any([
            use_moe + use_vae + use_separate_dnn >= 1,
            use_transformer + use_vae >= 1,
            use_transformer + use_separate_dnn >= 1
        ]):
            raise ValueError(
                "check use_moe, use_vae, use_separate_dnn, use_transformer, transformer is only supported for moe, moe, vae, separate_dnn can not be applied together")

        self.num_obs = num_obs
        self.num_history = num_history
        self.state_estimation_dim_dict = state_estimation_dim_dict
        self.hidden_dims = hidden_dims

        # TODO 这里加上moe/transformer/vae/separate_dnn的逻辑
        # shape converter
        self.base_shaper = nn.Linear(self.num_obs, self.hidden_dims)

        # mlp extraction
        self.mlp_encoder = nn.Sequential(
            nn.Linear(self.num_history * self.hidden_dims, self.hidden_dims),
            nn.ELU(),
            nn.Linear(self.hidden_dims, self.num_history * self.hidden_dims),
            nn.ELU()
        )

        # base feature extraction
        self.transformer_encoder = TransformerEncoderFeatureExtractor(
            d_model=self.hidden_dims,  # dim of obs
            num_head=4,
            num_layers=3,
            dim_feedforward=self.hidden_dims,
            max_seq_len=128,
            dropout=0.01
        )

        self.sensor_heads = nn.ModuleList(
            [nn.Linear(self.hidden_dims * self.num_history, self.state_estimation_dim_dict[s]) for s in
             self.state_estimation_dim_dict.keys()]
        )

        self.criterion = nn.MSELoss(reduction="none")

    def forward(self, obs_history):
        obs_history = self.base_shaper(obs_history)
        obs_history = obs_history.reshape(obs_history.shape[0], -1)
        hidden_infs = self.mlp_encoder(obs_history)
        # hidden_infs = self.transformer_encoder(obs_history)
        outputs = [head(hidden_infs) for head in self.sensor_heads]
        outputs = torch.cat(outputs, dim=1)  # 注意顺序->state_estimation_type
        return outputs

    def loss_fn(self, obs_history, ground_truth):
        estimations = self.forward(obs_history)
        est_loss = self.criterion(estimations, ground_truth)
        return {"est_loss": est_loss}

    @property
    def total_state_estimation_dim(self):
        return sum(self.state_estimation_dim_dict.values())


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
