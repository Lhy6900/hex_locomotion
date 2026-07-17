import numpy as np
# ---------- Reward Manager Term ----------
class RewardTerm:
    def __init__(self, func, weight, cfg = dict()):
        """
        Args:
            func: function for computing reward. input: (sim_data, robot_data, args). return torch.Tensor
            weight: the weight of this reward term. set 0 will disable this reward.
            cfg: cfg that send to the reward function. for example, {"sigma": 0.25, "threshold": 0.5}
        """
        self.func = func
        self.weight = weight
        self.cfg = cfg

class RewardResetFunc:
    """
    overwrite the reset function in reward_manager.
    No prevention here, bugs may occur.
    Not suggested.
    You can see the necessary function's input and output in reward_manager.py
    """
    def __init__(self, func):
        self.func = func

class RewardComputeFunc:
    """
    overwrite the compute function in reward_manager.
    No prevention here, bugs may occur.
    Not suggested.
    You can see the necessary function's input and output in reward_manager.py
    """
    def __init__(self, func):
        self.func = func

# ---------- Termination Manager Term ----------
class TerminationTerm:
    def __init__(self, func, time_out = False, cfg = dict()):
        """
        Args:
            func: function for computing termination. input: (sim_data, robot_data, cfg). return torch.Tensor
            time_out: This signal is set to true if the environment has ended naturally.
            cfg: cfg that send to the reward function. for example, {"sigma": 0.25, "threshold": 0.5}
        """
        self.func = func
        self.time_out = time_out
        self.cfg = cfg

# ---------- Action Manager Term ----------
class ActionScaleTerm:
    def __init__(self, scale, clip = 100.0):
        """
        Args:
            scale: [np.array]/[list] or [int]/[float]. int/float will be extended into tensor as sim_data.num_action.
            clip: same as scale. Asymmetric clip is not supported now.
        """
        self.scale = scale
        self.clip = clip

class ActionComputeTerm:
    def __init__(self, control_type, kp = 0.0, kd = 0.0, lag = 1, func = None):
        """
        Args:
            control_type: "P", "T", "other"
            kp,kd: needed when "P"
            lag: length of lag buffer, lagtime = length * SimData.dt / decimation
            func: needed when "other". input: (sim_data, robot_data, action_scaled, kp, kd). return torques: torch.Tensor
        """
        self.control_type = control_type
        self.kp = kp
        self.kd = kd
        self.lag = lag
        self.func = func

# ---------- Observation Term ----------
class ObservationTerm:
    """
    Term for computing obs.
    process: compute -> noise -> clip -> scale -> concatenate
    """
    def __init__(self, func, noise = None, clip = 100.0, scale = 1.0, cfg = dict()):
        """
        Args:
            func: computer obs. input: (sim_data, robot_data, cfg), return torch.Tensor in shape [num_env, *]
            noise: a callable class, processing all input obs.
            clip: [int/float/torch.Tensor] clip obs.
            scale: [int/float/torch.Tensor] scale obs.
        """
        self.func = func
        self.scale = scale
        self.noise = noise # call to noise obs
        self.clip = clip
        self.cfg = cfg

class ObservationGroup:
    """
    ObservationGroup named 'obs' and 'privileged_obs' must existed.
    Their dims will be properties of RLEnv.
    """
    def __init__(self, *args, concatenate_terms: bool = True):
        """
        Args:
            func1, func2, func3... ,
            concatenate_terms: The output is Tensor if true. Otherwise dict.
        """
        self.concatenate_terms = concatenate_terms
        term: ObservationTerm
        for term in args:
            setattr(self, term.func.__name__, term)

# ---------- Event Manager Term ----------
class EventTerm:
    """
    Event that triggered during simulation.
    such as domain random, special reset, apply force...
    """
    def __init__(self, func, mode, interval = {"global":15}, cfg = dict()):
        """
        Args:
            func: event func.
                input: (sim_data, robot_data, cfg) for interval-global, startup
                input: (sim_data, robot_data, env_ids, cfg) for interval_local
                input: (sim_data, robot_data, env_ids, cfg), return [dict] for reset
            mode: "startup", "reset", "interval", "decimation"
            interval: [dict]{"global":[int], "local":[int]}.
        """
        self.func = func # for interval: global for all env, local will input env_ids
        self.mode = mode # "startup", "reset", "interval", "decimation"
        self.interval = interval # "global"/"local". "local" means func will be used when a robot survived to local interval.
        self.cfg = cfg

# ---------- Command Manager Term -----------
class CommandTerm:
    def __init__(self, dim, func, reset, cfg = dict()):
        """
        Args:
            dim: dim of command
            func: compute command.
                input: (sim_data, robot_data, command, cfg), return command.
                The reason of input this command is to tell func which is the last command you return. Necessary when multi-command.
            reset: reset func.
        """
        self.dim = dim
        self.func = func # every dt, keep or resample
        self.reset = reset # reset extras, can apply curriculum
        self.cfg = cfg

# ---------- Robot Data Term -----------
class RobotDataTerm:
    """
    Auto compute data during simulation.
    Often used when more than one manager need this data.
    
    Init when robot_data is inited and before managers' initialization.
    Compute immediately after basic data is compute, before all managers' computing.
    Reset first too.
    """
    def __init__(self, name, init, compute=None, reset=None):
        """
        Args:
            name: name of this term in RobotData.
            init: init func. input: (sim_data, robot_data)
            compute: compute func. input (sim_data, robot_data, value), return new_value.
            reset: reset func. input(sim_data, robot_data, env_ids, value), return [dict].
        """
        self.name = name
        self.init = init
        self.compute = compute # only data from sim is refreshed
        self.reset = reset