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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(
        json.loads(args.policy.read_text()), json.loads(args.baseline.read_text())
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise SystemExit("Tracking improvement criteria failed; see the report.")


if __name__ == "__main__":
    main()
