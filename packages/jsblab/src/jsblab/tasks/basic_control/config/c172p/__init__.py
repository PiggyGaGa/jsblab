"""Register independent train and play environments following mjlab (ENV-020)."""

from jsblab.tasks.basic_control.basic_control_env_cfg import track_terminations
from jsblab.tasks.registry import register_jsblab_task

from .env_cfgs import c172p_cfg, cruise_cfg, randomized_start_cfg
from .rl_cfg import track_rl_cfg

register_jsblab_task(
    task_id="Jsblab-Heading-C172P",
    env_cfg=c172p_cfg(terminations=track_terminations(altitude_limit_ft=1000.0)),
    play_env_cfg=c172p_cfg(
        play=True, terminations=track_terminations(altitude_limit_ft=1000.0)
    ),
    rl_cfg=track_rl_cfg("c172p_track"),
)

register_jsblab_task(
    task_id="Jsblab-Turn-C172P",
    env_cfg=c172p_cfg(
        random_turn=True, terminations=track_terminations(altitude_limit_ft=1000.0)
    ),
    play_env_cfg=c172p_cfg(
        play=True,
        random_turn=True,
        terminations=track_terminations(altitude_limit_ft=1000.0),
    ),
    rl_cfg=track_rl_cfg("c172p_turn"),
)

register_jsblab_task(
    task_id="Jsblab-Heading-Trim-C172P",
    env_cfg=c172p_cfg(
        trimmed=True, terminations=track_terminations(altitude_limit_ft=1000.0)
    ),
    play_env_cfg=c172p_cfg(
        play=True,
        trimmed=True,
        terminations=track_terminations(altitude_limit_ft=1000.0),
    ),
    rl_cfg=track_rl_cfg("c172p_track_trim"),
)

register_jsblab_task(
    task_id="Jsblab-Heading-Random-C172P",
    env_cfg=randomized_start_cfg(
        terminations=track_terminations(altitude_limit_ft=1000.0)
    ),
    play_env_cfg=randomized_start_cfg(
        play=True, terminations=track_terminations(altitude_limit_ft=1000.0)
    ),
    rl_cfg=track_rl_cfg("c172p_track_random"),
)

register_jsblab_task(
    task_id="Jsblab-Cruise-C172P",
    env_cfg=cruise_cfg(terminations=track_terminations(altitude_limit_ft=1000.0)),
    play_env_cfg=cruise_cfg(
        play=True, terminations=track_terminations(altitude_limit_ft=1000.0)
    ),
    rl_cfg=track_rl_cfg("c172p_cruise"),
    post_train_eval_steps=1500,
)
