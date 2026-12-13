"""Strict SI initial/trim-result ingestion; no online trim solver (BKE-026)."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from ..dynamics.state import FlightState
from ..math.rotation import from_euler, normalize_quaternion


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError(f"Nonstandard JSON number: {value}")


def read_json(path):
    raw = Path(path).read_bytes()
    return json.loads(
        raw.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_nonfinite
    ), hashlib.sha256(raw).hexdigest()


def state_from_euler(position_ned, velocity_body, euler, omega_body, layout, systems):
    """SI/radians initialization; all named nonzero memory slices are required."""
    state = layout.new_state(
        position_ned.shape[0], device=position_ned.device, dtype=position_ned.dtype
    )
    values = (
        (state.position_ned, position_ned),
        (state.velocity_body, velocity_body),
        (state.quaternion, from_euler(euler)),
        (state.omega_body, omega_body),
    )
    for target, value in values:
        if (
            value.shape != target.shape
            or value.device != target.device
            or value.dtype != target.dtype
        ):
            raise ValueError(
                "Initial state fields must share [N,...], device and dtype"
            )
        target.copy_(value)
    _systems(state, layout, systems)
    if not bool(torch.isfinite(state.data).all()):
        raise ValueError("Initial state must be finite")
    return state


def _systems(state, layout, systems):
    expected = {name for name, size in layout.specification if size}
    if set(systems) != expected:
        raise ValueError(f"Initial systems must specify exactly {sorted(expected)}")
    for name in expected:
        target = layout.view(state.systems, name)
        value = systems[name]
        if (
            value.shape != target.shape
            or value.device != target.device
            or value.dtype != target.dtype
        ):
            raise ValueError(f"Initial systems[{name}] shape/device/dtype mismatch")
        target.copy_(value)


@dataclass
class InitialStateRecord:
    state: FlightState
    model_id: str
    provenance: dict
    source_digest: str

    @classmethod
    def from_file(
        cls, path, *, layout, model_id, num_envs, device="cpu", dtype=torch.float32
    ):
        record, digest = read_json(path)
        expected = {"format", "coordinates", "model_id", "provenance", "state"}
        if not isinstance(record, dict) or set(record) != expected:
            raise ValueError("Initial-state record fields mismatch")
        if (
            record["format"] != "jsbsim-torch/initial-state-v1"
            or record["coordinates"] != "fixed-ned-frd/wxyz/si"
        ):
            raise ValueError("Initial-state format/coordinate convention mismatch")
        if record["model_id"] != model_id:
            raise ValueError("Initial-state model identity mismatch")
        provenance = record["provenance"]
        if (
            not isinstance(provenance, dict)
            or set(provenance) != {"source", "sha256", "license", "upstream_commit"}
            or not all(isinstance(v, str) and v.strip() for v in provenance.values())
        ):
            raise ValueError(
                "Initial-state provenance requires source, sha256, license and upstream_commit"
            )
        if len(provenance["sha256"]) != 64 or any(
            c not in "0123456789abcdef" for c in provenance["sha256"]
        ):
            raise ValueError(
                "Initial-state source SHA-256 must be 64 lowercase hexadecimal digits"
            )
        fields = record["state"]
        if not isinstance(fields, dict) or set(fields) != {
            "position_ned",
            "velocity_body",
            "quaternion",
            "omega_body",
            "systems",
        }:
            raise ValueError("Initial-state data fields mismatch")
        state = layout.new_state(num_envs, device=device, dtype=dtype)

        def expand(value, width):
            data = torch.tensor(value, device=device, dtype=dtype)
            if data.shape == (1, width):
                data = data.expand(num_envs, width)
            if data.shape != (num_envs, width) or not bool(torch.isfinite(data).all()):
                raise ValueError(f"Initial data requires finite [1 or N,{width}]")
            return data

        for key, target in (
            ("position_ned", state.position_ned),
            ("velocity_body", state.velocity_body),
            ("quaternion", state.quaternion),
            ("omega_body", state.omega_body),
        ):
            target.copy_(expand(fields[key], target.shape[1]))
        if not isinstance(fields["systems"], dict):
            raise ValueError("Initial systems must be a named mapping")
        widths = dict(layout.specification)
        if set(fields["systems"]) != {k for k, width in widths.items() if width}:
            raise ValueError("Initial-state system names differ from model layout")
        _systems(
            state,
            layout,
            {k: expand(v, widths[k]) for k, v in fields["systems"].items()},
        )
        norm = torch.linalg.vector_norm(state.quaternion, dim=-1)
        eps = 64 * torch.finfo(dtype).eps
        if not torch.allclose(norm, torch.ones_like(norm), atol=eps, rtol=eps):
            raise ValueError(
                "Offline initial-state quaternions must already be normalized"
            )
        state.data[:, 6:10] = normalize_quaternion(state.quaternion)
        return cls(state, model_id, dict(provenance), digest)
