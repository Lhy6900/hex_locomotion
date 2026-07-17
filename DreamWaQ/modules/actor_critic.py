import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from .cbp_linear import CBPLinear
from .state_estimator import VAE, SensorSimulator


class ActorCritic(nn.Module):
    def __init__(
            self,
            num_obs,
            num_privileged_obs,
            num_actions=12,
            num_latent=16,
            num_history=20,
            num_est=3,
            activation="elu",
            actor_hidden_dims=[512, 256, 128],
            critic_hidden_dims=[512, 256, 128],
            encoder_hidden_dims=[256, 128, 64],
            decoder_hidden_dims=[64, 128, 256],
            init_noise_std=1.0,
    ):
        super().__init__()

        self.activation = get_activation(activation)
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))

        self.vae = VAE(
            num_obs=num_obs,
            num_history=num_history,
            num_latent=num_latent,
            num_est=num_est,
            activation=self.activation,
            encoder_hidden_dims=encoder_hidden_dims,
            decoder_hidden_dims=decoder_hidden_dims,
        )

        self.actor = Actor(
            input_size=num_obs + num_latent + num_est,
            output_size=num_actions,
            activation=self.activation,
            hidden_dims=actor_hidden_dims,
        )
        """
        :input = obs + latent + estimated_vel
        :output = actions
        """

        real_vel = 3
        self.critic = Critic(
            input_size=num_obs + real_vel + num_privileged_obs,
            output_size=1,
            activation=self.activation,
            hidden_dims=critic_hidden_dims,
        )
        """
        :input = obs + real_vel + privileged_obs
        :output = reward
        """

        self.distribution = None

        # 在确定代码无误后，禁用参数验证可以略微提高性能
        Normal.set_default_validate_args = False

        self.vae.apply(init_orhtogonal)
        # self.actor.apply(init_orhtogonal)
        # self.critic.apply(init_orhtogonal)
        self.pre_std = torch.ones(1)

    # ! rollout 的时候需要随机性, 这里是 bootstrap
    def act_student(self, obs, obs_history):
        """
        :obs_dict: obs, obs_history
        :return distribution.sample()
        :其中std会在模型的训练过程中自动调整
        """
        [z, est], [latent_mu, latent_var, est_mu, est_var] = self.vae.sample(obs_history)
        latent_and_estimated = torch.cat([z, est], dim=1)
        input = torch.cat([obs, latent_and_estimated], dim=1)
        action_mean = self.actor.forward(input)
        self.update_distribution(action_mean)
        return self.distribution.sample()

    def reset(self, dones=None):
        raise NotImplementedError

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, obs_dict):
        latent_mu, est_mu = self.vae.inference(obs_dict["obs_history"])
        latent = torch.cat([latent_mu, est_mu], dim=1)
        input = torch.cat([obs_dict["obs"], latent], dim=1)
        return self.actor.forward(input)

    def act_inference_vae(self, obs_dict):
        action = self.vae.inference_action(obs_dict["obs_history"])
        return action

    def evaluate(self, obs, privileged_observations, vel):
        obs = torch.cat([obs, vel], dim=-1)
        input = torch.cat([obs, privileged_observations], dim=1)
        value = self.critic.forward(input)
        return value

    def update_distribution(self, mean):
        self.distribution = Normal(mean, mean * 0. + self.std)


class Actor(nn.Module):
    def __init__(
            self, input_size, output_size, activation, hidden_dims=[512, 256, 128]
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation

        module = [nn.Linear(self.input_size, hidden_dims[0]), self.activation]

        for i in range(len(hidden_dims) - 1):
            module.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            module.append(self.activation)
        module.append(nn.Linear(hidden_dims[-1], self.output_size))
        self.net = nn.Sequential(*module)

    def forward(self, inputs):  # input -> build-in name
        return self.net(inputs)


class Critic(nn.Module):
    def __init__(
            self, input_size, output_size, activation, hidden_dims=[512, 256, 128], depth_img_size=None,
            critic_depth_output_size=None
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation
        self.depth_img_size = depth_img_size

        module = [nn.Linear(self.input_size, hidden_dims[0]), self.activation]
        for i in range(len(hidden_dims) - 1):
            module.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            module.append(self.activation)
            module.append(nn.LayerNorm(hidden_dims[i + 1]))
        module.append(nn.Linear(hidden_dims[-1], self.output_size))
        self.net = nn.Sequential(*module)

        if depth_img_size:
            kernel_size = 5
            padding = 1
            stride = 1

            self.cnn1 = nn.Conv2d(
                in_channels=5,
                out_channels=1,
                kernel_size=(kernel_size, kernel_size),
                stride=(stride, stride),
                padding=(padding, padding)
            )

            w = int(((depth_img_size[1] + 2 * padding - 1 * (kernel_size - 1) - 1) / stride) + 1)
            h = int(((depth_img_size[2] + 2 * padding - 1 * (kernel_size - 1) - 1) / stride) + 1)

            self.depth_img_shaper = nn.Linear(
                in_features=w * h,
                out_features=critic_depth_output_size,
            )

            self.layer_norm = nn.LayerNorm(input_size)

    def forward(self, inputs, depth_img_buffer):
        if self.depth_img_size:
            B = depth_img_buffer.shape[0]
            depth_hidden = self.cnn1(depth_img_buffer).view(B, -1)
            depth_hidden = self.depth_img_shaper(depth_hidden)
            inputs_total = torch.cat((inputs, depth_hidden), dim=1)
            inputs = self.layer_norm(inputs_total)

        return self.net(inputs)


def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    elif act_name == "identity":
        return nn.Identity()
    else:
        print("invalid activation function!")
        return None


def init_orhtogonal(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight)
        m.bias.data.fill_(0.01)


def extract_from_tensor(all_states_tensor, states_to_estimate, index_dict):
    indices = [index_dict[_].split(":") for _ in states_to_estimate]

    slices = []
    for start, end in indices:
        slices.append(slice(start, end))
    states_to_estimate_tensor = all_states_tensor[:, :, [i for start, end in slices for i in range(start, end)]]

    return states_to_estimate_tensor


class CBPActor(nn.Module):
    def __init__(
            self, input_size, output_size, activation, hidden_dims=[512, 256, 128]
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.activation = activation

        self.input_layer = nn.Linear(self.input_size, hidden_dims[0])
        self.hidden_layer_1 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.hidden_layer_2 = nn.Linear(hidden_dims[1], hidden_dims[2])
        self.output_layer = nn.Linear(hidden_dims[-1], self.output_size)

        self.cbp_hidden_layer_1 = CBPLinear(
            in_layer=self.hidden_layer_1,
            out_layer=self.hidden_layer_2,
            replacement_rate=1e-3,
            maturity_threshold=100,
            init="default"
        )

        self.cbp_hidden_layer_2 = CBPLinear(
            in_layer=self.hidden_layer_2,
            out_layer=self.output_layer,
            replacement_rate=1e-3,
            maturity_threshold=100,
            init="default"
        )

    def forward(self, inputs):  # input -> build-in name
        inputs = self.input_layer(inputs)
        inputs = self.cbp_hidden_layer_1(self.activation(self.hidden_layer_1(inputs)))
        inputs = self.cbp_hidden_layer_2(self.activation(self.hidden_layer_2(inputs)))
        inputs = self.output_layer(inputs)
        return inputs


class ActorCriticWithSensorSimulator(ActorCritic):
    # 不调用父类的构造函数
    def __init__(self, num_obs, num_privileged_obs, num_actions, num_history, activation, actor_hidden_dims,
                 critic_hidden_dims, state_estimation_type, use_depth_img=False, num_latent=16, init_noise_std=1.0):
        super().__init__(num_obs, num_privileged_obs, num_latent)

        self.use_state_estimation = False  # 初始化状态估计使用标志
        self.use_depth_img = use_depth_img  # 是否使用深度图像
        self.activation = get_activation(activation)  # 获取激活函数
        # 变分推断
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))  # 初始化动作标准差
        self.distribution = None  # 初始化分布为空
        # TODO 这几个参数通过config读入
        sensor_simulator_hidden_dims = 64  # 传感器模拟器隐藏层维度
        use_moe = True  # 是否使用混合专家模型
        use_transformer = False  # 是否使用transformer
        use_vae = False  # 是否使用变分自编码器
        use_variational_inference = True  # 是否使用变分推断
        self.use_vae = use_vae  # 设置是否使用VAE
        self.diff = 2  # 差分阶数
        self.depth_img_size = [5, 32, 32]  # 深度图像尺寸
        self.critic_depth_output_size = 256  # 评论家网络深度输出大小

        if 'none' in state_estimation_type:
            state_estimation_type.remove('none')  # 移除'none'状态估计类型

        # 定义支持的状态及其维度
        self.supported_states = dict({
            "none": 0,
            "base_force": 3,
            "base_height": 1,
            "base_lin_vel": 3,
            "calf_angular_velocity": 6 * 3,
            "calf_force": 6 * 3,
            "calf_linear_velocity": 6 * 3,
            "calf_position": 6 * 3,
            "foot_angular_velocity": 6 * 3,
            "foot_force": 6 * 3,
            "foot_linear_velocity": 6 * 3,
            "foot_position": 6 * 3
        })

        # 按首字母排序支持的状态
        self.supported_states = dict(sorted(self.supported_states.items(), key=lambda x: x[0]))

        if len(state_estimation_type) > 0:
            self.use_state_estimation = True  # 启用状态估计
            # 处理状态估计
            assert all(state in self.supported_states for state in state_estimation_type)  # 确保所有状态都被支持
            print(f"Estimation: {state_estimation_type}")  # 打印使用的状态估计类型

            # 创建状态估计维度字典
            state_estimation_dim_dict = {state: self.supported_states[state] for state in state_estimation_type}
            # 按首字母排序状态估计维度字典
            self.state_estimation_dim_dict = dict(sorted(state_estimation_dim_dict.items(), key=lambda x: x[0]))

            # 初始化传感器模拟器
            self.sensor_simulator = SensorSimulator(
                num_obs=num_obs,
                num_history=num_history,
                state_estimation_dim_dict=self.state_estimation_dim_dict,
                hidden_dims=sensor_simulator_hidden_dims,
                num_latent=num_latent,
                depth_img_size=self.depth_img_size if self.use_depth_img else None,
                use_moe=use_moe,
                use_transformer=use_transformer,
                use_vae=use_vae,  # 类似 dreamwaq
                use_variational_inference=use_variational_inference,
                diff=self.diff
            )
            total_estimation_dim = self.sensor_simulator.total_state_estimation_dims  # 获取总状态估计维度
        else:
            print(f"No Estimation")  # 打印无状态估计
            total_estimation_dim = 0  # 总状态估计维度为0

        # 初始化演员网络
        self.actor = Actor(
            input_size=num_obs + total_estimation_dim + (num_latent if use_vae else 0) + (
                sensor_simulator_hidden_dims if self.use_depth_img else 0),
            output_size=num_actions,
            activation=self.activation,
            hidden_dims=actor_hidden_dims,
        )
        # 初始化评论家网络
        self.critic = Critic(
            input_size=num_obs + \
                       num_privileged_obs + \
                       total_estimation_dim + \
                       (self.critic_depth_output_size if self.use_depth_img else 0),
            output_size=1,
            depth_img_size=self.depth_img_size if self.use_depth_img else None,
            critic_depth_output_size=self.critic_depth_output_size if self.use_depth_img else None,
            activation=self.activation,
            hidden_dims=critic_hidden_dims,
        )

    def forward(self):
        pass  # 前向传播函数，待实现

    def state_estimate(self, obs_history, depth_img_buffer):
        state_estimation = self.sensor_simulator(obs_history, depth_img_buffer)  # 使用传感器模拟器进行状态估计
        return state_estimation

    def get_actor_output(self, obs, obs_history, depth_img_buffer):
        if self.use_state_estimation:
            state_estimation = self.state_estimate(obs_history=obs_history, depth_img_buffer=depth_img_buffer)  # 获取状态估计
            obs = torch.cat([obs, state_estimation], dim=1)  # 将观察和状态估计拼接

        action_mean = self.actor(obs)  # 获取动作均值
        self.update_distribution(action_mean)  # 更新分布
        return self.distribution.sample()  # 从分布中采样动作

    def get_critic_output(self, obs, privileged_obs, estimation_values, depth_img_buffer):
        if self.use_state_estimation:
            obs = torch.cat([obs, privileged_obs, estimation_values], dim=1)  # 拼接观察、特权观察和估计值
        else:
            obs = torch.cat([obs, privileged_obs], dim=1)  # 仅拼接观察和特权观察

        return self.critic(obs, depth_img_buffer)  # 返回评论家网络输出

    def act_inference(self, obs_dict):
        obs = obs_dict["obs"]  # 获取观察
        if self.use_state_estimation:
            if self.use_vae:
                latent_mu, est_mu = self.sensor_simulator.vae.inference(obs_dict["obs_history"])  # VAE推断
                latent = torch.cat([latent_mu, est_mu], dim=1)  # 拼接潜变量和估计均值
                obs = torch.cat([obs_dict["obs"], latent], dim=1)  # 拼接观察和潜变量
            else:
                state_estimation = self.sensor_simulator(
                    obs_dict["obs_history"],
                    obs_dict["depth_img"],
                    inference=False
                )  # 非VAE状态估计
                obs = torch.cat([obs, state_estimation], dim=1)  # 拼接观察和状态估计

        action_mean = self.actor(obs)  # 获取动作均值
        return action_mean

    @property
    def num_states(self):
        return sum(self.state_estimation_dim_dict.values())  # 返回状态估计的总维度

    @property
    def depth_img_sizes(self):
        return self.depth_img_size  # 返回深度图像尺寸
