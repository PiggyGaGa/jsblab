"""APP-010, VAL-005, TST-363: compare matched flight policy/baseline reports."""

import argparse
import json
from pathlib import Path


def compare(policy, baseline):
    for field in ("task_id", "backend_model_id", "num_envs", "steps", "seed"):
        if policy[field] != baseline[field]:
            raise ValueError(f"Evaluation settings differ: {field}")
    policy_metrics, baseline_metrics = policy["task_metrics"], baseline["task_metrics"]
    checks = {
        "no_simulation_faults": policy["faulted_transitions"] == 0,
        "no_observation_faults": policy["observation_faults"] == 0,
        "baseline_no_simulation_faults": baseline["faulted_transitions"] == 0,
        "baseline_no_observation_faults": baseline["observation_faults"] == 0,
        "higher_mean_reward": policy["mean_reward"] > baseline["mean_reward"],
        "higher_tolerance_fraction": policy_metrics["fraction_within_150_ft_and_8_deg"]
        > baseline_metrics["fraction_within_150_ft_and_8_deg"],
        "no_more_altitude_terminations": policy_metrics["altitude_terminations"]
        <= baseline_metrics["altitude_terminations"],
    }
    return {"checks": checks, "passed": all(checks.values())}


def compare_tracking(
    policy, baseline, *, min_joint=None, min_sustained=None, no_task_terminations=False
):
    """Compare any configured tracking channels under matched evaluation settings."""
    for field in (
        "task_id",
        "backend_model_id",
        "num_envs",
        "steps",
        "seed",
        "episode_length_s",
        "device",
        "control_dt",
        "terminations_enabled",
        "physics_mode",
    ):
        if policy[field] != baseline[field]:
            raise ValueError(f"Evaluation settings differ: {field}")
    if policy.get("clip_actions") != baseline.get("clip_actions"):
        raise ValueError("Evaluation settings differ: clip_actions")
    learned = policy["task_metrics"]["tracking"]
    reference = baseline["task_metrics"]["tracking"]
    for field in ("samples", "stability_s", "window_s"):
        if learned[field] != reference[field]:
            raise ValueError(f"Tracking settings differ: {field}")
    if learned["channels"].keys() != reference["channels"].keys():
        raise ValueError("Tracking channels differ.")
    channels = {}
    for name, channel in learned["channels"].items():
        other = reference["channels"][name]
        if channel["tolerance"] != other["tolerance"]:
            raise ValueError(f"Tracking tolerance differs: {name}")
        channels[name] = {
            "policy": channel,
            "baseline": other,
            "mae_delta": channel["mae"] - other["mae"],
            "fraction_in_band_delta": channel["fraction_in_band"]
            - other["fraction_in_band"],
        }
    checks = {
        "policy_no_faults": policy["faulted_transitions"]
        == policy["observation_faults"]
        == 0,
        "baseline_no_faults": baseline["faulted_transitions"]
        == baseline["observation_faults"]
        == 0,
    }
    if min_joint is not None:
        checks["minimum_joint_fraction"] = (
            learned["joint_fraction_in_band"] >= min_joint
        )
    if min_sustained is not None:
        fraction = learned["fraction_of_rows_with_sustained_hold"]
        checks["minimum_sustained_fraction"] = (
            fraction is not None and fraction >= min_sustained
        )
    terminations = policy["task_metrics"]["termination_counts"]
    if no_task_terminations:
        checks["no_task_terminations"] = all(
            count == 0
            for name, count in terminations.items()
            if name != "episode_limit"
        )
    return {
        "channels": channels,
        "policy": learned,
        "baseline": reference,
        "policy_terminations": terminations,
        "baseline_terminations": baseline["task_metrics"]["termination_counts"],
        "joint_fraction_delta": learned["joint_fraction_in_band"]
        - reference["joint_fraction_in_band"],
        "checks": checks,
        "passed": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("legacy", "tracking"), default="legacy")
    parser.add_argument("--min-joint", type=float)
    parser.add_argument("--min-sustained", type=float)
    parser.add_argument("--no-task-terminations", action="store_true")
    args = parser.parse_args()
    if any(
        value is not None and not 0 <= value <= 1
        for value in (args.min_joint, args.min_sustained)
    ):
        parser.error("Tracking fraction thresholds must be between zero and one.")
    policy, baseline = (
        json.loads(args.policy.read_text()),
        json.loads(args.baseline.read_text()),
    )
    if args.mode == "tracking":
        report = compare_tracking(
            policy,
            baseline,
            min_joint=args.min_joint,
            min_sustained=args.min_sustained,
            no_task_terminations=args.no_task_terminations,
        )
    else:
        report = compare(policy, baseline)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise SystemExit("Tracking improvement criteria failed; see the report.")


if __name__ == "__main__":
    main()
