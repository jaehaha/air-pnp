from .config import EnvConfig, add_config_args, config_from_args, load_config
from .robots import ROBOTS, RobotConfig, get_robot


def __getattr__(name):                     # PickPlaceEnv (MuJoCo) on first use: sim.config / sim.robots import without it
    if name == "PickPlaceEnv":
        from .env import PickPlaceEnv
        return PickPlaceEnv
    raise AttributeError(f"module 'sim' has no attribute {name!r}")
