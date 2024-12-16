from dataclasses import MISSING
from rl2_legged_gym.data import SimData, RobotData
from rl2_legged_gym.managers.manager_term_cfg import *

class ManagerBasedRLEnvCfg:
    """Config file for simulation environment.
    
    Atrribute:
        :attr:`sim_data` (:cls:`SimData`): config for simulation settings, model-specific settings
        :attr:`robot_data_terms` (List of :cls:`RobotDataTerm`): used to calculate some user custom data
        :attr:`print_manager` (bool): whether to print the info of managers when initializing, default is True
        :attr:`reward` (self-defined class): consists of attributes (:cls:`RewardTerm`) to set the reward function
        :attr:`termination` (self-defined class): consists of attributes (:cls:`TerminationTerm`) to set the termination conditions of robots
        :attr:`command` (self-defined class): consists of attributes (:cls:`CommandTerm`), every term will update its command and should not be conflict with each other
        :attr:`event` (self-defined class): consists of attributes (:cls:`EventTerm`), each term represents a custom operation to all of or part of specific robots
        :attr:`obs` (self-defined class): consists of attributes (:cls:`ObservationGroup`)
        :attr:`action` (self-defined class): consists of attributes (:cls:`ActionSacleTerm` or :cls:`ActionComputeTerm`)
        :attr:`curriculum`: TODO
        :attr:`terrain` (:cls:`Terrain`)

    .. note::
        You can find predefined basic reward/observation/event/termination under `../base/` directory.
        If you have any useful tricks/terms, add them and pull a request!
    """
    sim_data = SimData()
    robot_data_terms = []
    print_manager = True
    reward = None
    termination = None
    command = None
    event = None
    obs = None
    action = None
    curriculum = None
    terrain = None