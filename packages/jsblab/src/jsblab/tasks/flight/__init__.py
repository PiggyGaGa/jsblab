"""Flight tasks registered through the copied mjlab registry."""

from copy import deepcopy

from jsblab.managers import RecorderTermCfg
from jsblab.tasks.registry import register_jsblab_task

from .config import c172p_cfg, track_rl_cfg
from .mdp import FlightEvaluationRecorder

for task_id, random_turn, experiment in (
    ("Jsblab-Heading-C172P", False, "c172p_track"),
    ("Jsblab-Turn-C172P", True, "c172p_turn"),
):
    train_cfg = c172p_cfg(random_turn=random_turn)
    play_cfg = deepcopy(train_cfg)
    play_cfg.scene.num_envs = 16
    play_cfg.recorders = {"evaluation": RecorderTermCfg(func=FlightEvaluationRecorder)}
    register_jsblab_task(task_id, train_cfg, play_cfg, track_rl_cfg(experiment))
