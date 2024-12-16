# RL2 Legged_gym

Authors: Liyun Yan
Code base: https://github.com/leggedrobotics/legged_gym.git & https://github.com/isaac-sim/IsaacLab.git

本代码为对rsl的Legged_Gym的一次重构，结合了Nvidia的IsaacLab中的一些代码思路，旨在优化代码的可读性，拆分功能便于组内对各个模块进行改进创新。

[NOTE]: 目前是开放测试版，仅完成了Legged_gym基本功能的代码部分。鉴于目前学习部分代码并没有做相应更新，仓库中提供了一个经过小小修改能够运行的DreamWaQ以供检测代码效果。

## Key Features

1.代码的主体部分为`ManagerBasedRLEnv`，相当于旧代码中`Legged_robot`类。通过输入`ManagerBasedRLEnvCfg`格式的`cfg`，环境将自动创建并初始化整个`Isaac Gym`， 通过`step()`函数接收每个机器人的动作输入，并返回相应的观测、奖励以及一些其他信息。

2.代码将每个step中的各个事项的具体实现分散到了`Manager`中，每个`Manager`负责诸如奖励、命令、观测等不同功能。在`cfg`中将输入不同的`Manager`需要执行的函数，`Manager`将自动执行这些函数并保存结果。因此，如果需要增加新的功能，仅仅需要将用户自定的函数写入`cfg`，代码将自动执行。在代码交流时，也只需要传递相应函数的实现，而不用合并整份代码，造成不必要的冲突。

## Getting Started

### Installation [Not done yet]

1. Create a new python virtual env with python 3.6, 3.7 or 3.8 (3.8 recommended)
2. Install pytorch 1.10 with cuda-11.3:
   - `pip3 install torch==1.10.0+cu113 torchvision==0.11.1+cu113 torchaudio==0.10.0+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html`
3. Install Isaac Gym
   - Download and install Isaac Gym Preview 3 (Preview 2 will not work!) from https://developer.nvidia.com/isaac-gym
   - `cd isaacgym/python && pip install -e .`
   - Try running an example `cd examples && python 1080_balls_of_solitude.py`
   - For troubleshooting check docs `isaacgym/docs/index.html`
4. Install rl2_legged_gym
   - Clone this repository
   - ~~`cd rl2_legged_gym && pip install -e .`~~

### Usage

1.运行DreamWaQ测试版训练程序：Run `run_dreamwaq.py`.

2.RLEnv的使用：

```python
from rl2_legged_gym.rl_env import ManagerBasedRLEnv
from rl2_legged_gym.envs import base_cfg
# init the env with cfg
env = ManagerBasedRLEnv(base_cfg)
# then you can use the following code to process env step
obs_dict, rewards, dones, info = env.step(action)
```

3.创建新的cfg：请参考`rl2_legged_gym/envs/base/base.py`

## Other
### About the docstring in Python
There are several docstring formats to document python code, including [Google](https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html), [Numpy](http://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_numpy.html#example-numpy), and [Sphinx](https://sphinx-rtd-tutorial.readthedocs.io/en/latest/docstrings.html#docstrings-in-vs-code).
For now, docstring of the code use the Google style.

If you want to add more comments, it is a good idea to follow the same style.

## Contributing

代码目前还在测试中，如果有bug欢迎及时反馈！
额外补充的比较重要的函数也可以发给我，补充到代码里面便于大家使用。

