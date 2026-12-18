"""Register C172P basic-control variants through the copied mjlab registry."""

from copy import deepcopy

from jsblab.managers import RecorderTermCfg
from jsblab.tasks.basic_control.mdp import FlightEvaluationRecorder
from jsblab.tasks.registry import register_jsblab_task

from .env_cfgs import c172p_cfg
from .rl_cfg import track_rl_cfg

for task_id, train_cfg, experiment in (
    ("Jsblab-Heading-C172P", c172p_cfg(), "c172p_track"),
    ("Jsblab-Turn-C172P", c172p_cfg(random_turn=True), "c172p_turn"),
    ("Jsblab-Heading-Trim-C172P", c172p_cfg(trimmed=True), "c172p_track_trim"),
):
    play_cfg = deepcopy(train_cfg)
    play_cfg.scene.num_envs = 16
    play_cfg.recorders = {"evaluation": RecorderTermCfg(func=FlightEvaluationRecorder)}
    register_jsblab_task(task_id, train_cfg, play_cfg, track_rl_cfg(experiment))
