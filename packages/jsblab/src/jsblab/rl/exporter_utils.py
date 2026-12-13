"""Shared utilities for ONNX policy export across RL tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jsblab.envs import ManagerBasedRlEnv


def list_to_csv_str(
    arr, *, decimals: int = 3, delimiter: str = ",", sub_delimiter: str = ";"
) -> str:
    """Convert list to CSV string with specified decimal precision.

    Elements that are themselves sequences (e.g. a per-dimension scale or a
    [min, max] clip range) are joined with `sub_delimiter` instead of being
    `str()`-formatted, which would otherwise embed a second, ambiguous set of
    commas inside the top-level comma-delimited string.
    """
    fmt = f"{{:.{decimals}f}}"

    def format_scalar(x) -> str:
        return fmt.format(x) if isinstance(x, (int, float)) else str(x)

    def format_entry(x) -> str:
        if isinstance(x, (list, tuple)):
            return sub_delimiter.join(format_scalar(v) for v in x)
        return format_scalar(x)

    return delimiter.join(format_entry(x) for x in arr)


def get_base_metadata(
    env: ManagerBasedRlEnv, run_path: str
) -> dict[str, list | str | float]:
    """Get base metadata common to all RL policy exports.

    Args:
      env: The RL environment.
      run_path: W&B run path or other identifier.

    Returns:
      Dictionary of metadata fields that are common across all tasks.
    """
    return {
        "run_name": run_path,
        "backend_model_id": env.sim.model_id,
        "task_id": getattr(env, "task_id", ""),
        "control_dt": env.step_dt,
    }


def attach_metadata_to_onnx(
    onnx_path: str, metadata: dict[str, list | str | float]
) -> None:
    """Attach metadata to an ONNX model file.

    Args:
      onnx_path: Path to the ONNX model file.
      metadata: Dictionary of metadata key-value pairs to attach.
    """
    import onnx

    model = onnx.load(onnx_path)

    for k, v in metadata.items():
        entry = onnx.StringStringEntryProto()
        entry.key = k
        entry.value = list_to_csv_str(v) if isinstance(v, list) else str(v)
        model.metadata_props.append(entry)

    onnx.save(model, onnx_path)
