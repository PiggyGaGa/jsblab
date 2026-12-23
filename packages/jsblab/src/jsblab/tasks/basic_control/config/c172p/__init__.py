"""Register independent train and play environments following mjlab (ENV-020)."""

from jsblab.rl.feedback_policy import CascadedFlightPolicyCfg, FeedbackObservationCfg
from jsblab.tasks.basic_control.basic_control_env_cfg import track_terminations
from jsblab.tasks.registry import register_jsblab_task

from .env_cfgs import (
    attitude_control_cfg,
    c172p_cfg,
    cruise_cfg,
    joint_cruise_cfg,
    randomized_start_cfg,
)
from .rl_cfg import (
    CONTROL_OBSERVATION_STD,
    CRUISE_OBSERVATION_STD,
    conditioned_control_rl_cfg,
    track_rl_cfg,
)

register_jsblab_task(
    task_id="Jsblab-Heading-C172P",
    env_cfg=c172p_cfg(terminations=track_terminations(altitude_limit_ft=1000.0)),
    play_env_cfg=c172p_cfg(
        play=True, terminations=track_terminations(altitude_limit_ft=1000.0)
    ),
    rl_cfg=track_rl_cfg("c172p_track"),
    baseline_policy_cfg=CascadedFlightPolicyCfg(),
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
    baseline_policy_cfg=CascadedFlightPolicyCfg(),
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
    baseline_policy_cfg=CascadedFlightPolicyCfg(),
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
    baseline_policy_cfg=CascadedFlightPolicyCfg(),
)

register_jsblab_task(
    task_id="Jsblab-Cruise-C172P",
    env_cfg=cruise_cfg(terminations=track_terminations(altitude_limit_ft=1000.0)),
    play_env_cfg=cruise_cfg(
        play=True, terminations=track_terminations(altitude_limit_ft=1000.0)
    ),
    rl_cfg=track_rl_cfg("c172p_cruise"),
    post_train_eval_steps=1500,
    baseline_policy_cfg=CascadedFlightPolicyCfg(
        observations=FeedbackObservationCfg(speed_error_m_s=12), throttle="throttle"
    ),
)

register_jsblab_task(
    task_id="Jsblab-Control-C172P",
    env_cfg=attitude_control_cfg(),
    play_env_cfg=attitude_control_cfg(play=True),
    rl_cfg=conditioned_control_rl_cfg(
        "c172p_control", observation_std=CONTROL_OBSERVATION_STD
    ),
    post_train_eval_steps=300,
    baseline_policy_cfg=CascadedFlightPolicyCfg(
        observations=FeedbackObservationCfg(speed_error_m_s=12),
        vertical_mode="pitch",
        throttle="throttle",
    ),
)

register_jsblab_task(
    task_id="Jsblab-Cruise-Joint-C172P",
    env_cfg=joint_cruise_cfg(terminations=track_terminations(altitude_limit_ft=1000.0)),
    play_env_cfg=joint_cruise_cfg(
        play=True, terminations=track_terminations(altitude_limit_ft=1000.0)
    ),
    rl_cfg=conditioned_control_rl_cfg(
        "c172p_cruise_joint", observation_std=CRUISE_OBSERVATION_STD
    ),
    post_train_eval_steps=1500,
    baseline_policy_cfg=CascadedFlightPolicyCfg(
        observations=FeedbackObservationCfg(speed_error_m_s=12), throttle="throttle"
    ),
)
