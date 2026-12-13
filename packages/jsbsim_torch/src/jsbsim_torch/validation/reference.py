"""Opt-in native-module data comparison (SCP-002, VAL-002, TST-313).

No native bindings are imported. Reference generation is a separate offline
tool, and comparisons run only when the user invokes this module explicitly.
"""

import argparse
import hashlib
import json
import math
import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import torch

from ..dynamics import FlightState, MassProperties, ModelOutput, Wrench
from ..dynamics.atmosphere import StandardAtmosphere
from ..dynamics.rigid_body import derivative
from ..math import Table1D, Table2D, rotation, units
from ..models import FunctionGraph

BASELINE = {
    "repository": "https://github.com/JSBSim-Team/jsbsim",
    "version": "1.3.3",
    "tag": "v1.3.3",
    "commit": "66f7fafc07fe13e7ede9db20873030fed2881713",
}
SCOPE = {
    "aircraft_loaded": False,
    "planet_rotation": False,
    "contacts": False,
    "dry_standard_atmosphere": True,
}
_ROOT_KEYS = {
    "schema_version",
    "upstream",
    "generator",
    "scope",
    "rotations",
    "table1d",
    "table2d",
    "functions",
    "atmosphere",
    "accelerations",
}


def _keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{name}: expected fields {sorted(expected)}")


def _number(value, name):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name}: finite number required")


def _array(value, shape, name):
    if not shape:
        _number(value, name)
        return
    if not isinstance(value, list) or len(value) != shape[0]:
        raise ValueError(f"{name}: expected array shape {shape}")
    for index, child in enumerate(value):
        _array(child, shape[1:], f"{name}[{index}]")


def _cases(value, name):
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name}: nonempty case list required")


def validate_reference(payload):
    """Reject empty/partial/stale/nonfinite baselines before any comparison."""
    _keys(payload, _ROOT_KEYS, "reference")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("Unsupported native reference schema version")
    if payload["upstream"] != BASELINE:
        raise ValueError("Reference is not the pinned JSBSim migration baseline")
    if payload["scope"] != SCOPE or any(
        type(x) is not bool for x in payload["scope"].values()
    ):
        raise ValueError("Reference physical assumptions differ from the local backend")
    generator = payload["generator"]
    if (
        not isinstance(generator, dict)
        or generator.get("name") != "jsbsim-native-reference"
    ):
        raise ValueError("Reference must identify the native module exporter")
    for key in ("exporter_sha256", "source_archive_sha256"):
        if not isinstance(generator.get(key), str) or not re.fullmatch(
            r"[0-9a-f]{64}", generator[key]
        ):
            raise ValueError(f"Missing/invalid generator provenance: {key}")
    if not isinstance(generator.get("native_version"), str) or not generator[
        "native_version"
    ].startswith("1.3.3 "):
        raise ValueError("Native library version does not match 1.3.3")
    if (
        not isinstance(generator.get("compiler"), str)
        or not generator["compiler"].strip()
    ):
        raise ValueError("Native compiler provenance missing")

    _cases(payload["rotations"], "rotations")
    for case in payload["rotations"]:
        shapes = {
            "euler_rad": (3,),
            "omega_rad_s": (3,),
            "quaternion_wxyz": (4,),
            "body_to_ned": (3, 3),
            "quaternion_dot": (4,),
        }
        _keys(case, shapes, "rotation")
        for name, shape in shapes.items():
            _array(case[name], shape, name)
        norm = math.sqrt(sum(x * x for x in case["quaternion_wxyz"]))
        if not math.isclose(norm, 1.0, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("Native quaternion must have unit norm")

    for name, dimensions in (("table1d", 1), ("table2d", 2)):
        table = payload[name]
        fields = {"rows", "values", "queries", "expected"} | (
            {"columns"} if dimensions == 2 else set()
        )
        _keys(table, fields, name)
        axes = ("rows", "columns") if dimensions == 2 else ("rows",)
        for axis in axes:
            _cases(table[axis], f"{name}.{axis}")
            _array(table[axis], (len(table[axis]),), axis)
            if any(a >= b for a, b in zip(table[axis], table[axis][1:])):
                raise ValueError(f"{name}.{axis}: breakpoints must strictly increase")
        shape = (
            (len(table["rows"]),)
            if dimensions == 1
            else (len(table["rows"]), len(table["columns"]))
        )
        _array(table["values"], shape, f"{name}.values")
        _cases(table["queries"], f"{name}.queries")
        query_shape = (
            (len(table["queries"]),) if dimensions == 1 else (len(table["queries"]), 2)
        )
        _array(table["queries"], query_shape, f"{name}.queries")
        _array(table["expected"], (len(table["queries"]),), f"{name}.expected")

    function = payload["functions"]
    _keys(function, {"xml", "samples"}, "functions")
    if not isinstance(function["xml"], str) or not function["xml"].strip():
        raise ValueError("Function XML source is missing")
    _cases(function["samples"], "functions.samples")
    for sample in function["samples"]:
        _keys(sample, {"properties", "expected"}, "function sample")
        for name in ("properties", "expected"):
            if not isinstance(sample[name], dict) or not sample[name]:
                raise ValueError(f"Function {name} must be a nonempty property mapping")
            for key, value in sample[name].items():
                if not isinstance(key, str) or not key:
                    raise ValueError("Function property names must be nonempty strings")
                _number(value, key)
        if set(sample["properties"]) != set(
            function["samples"][0]["properties"]
        ) or set(sample["expected"]) != set(function["samples"][0]["expected"]):
            raise ValueError(
                "Function cases must use the same property/output topology"
            )

    _cases(payload["atmosphere"], "atmosphere")
    fields = {
        "altitude_m",
        "temperature_rankine",
        "pressure_psf",
        "density_slug_ft3",
        "sound_speed_fps",
    }
    for sample in payload["atmosphere"]:
        _keys(sample, fields, "atmosphere")
        for field in fields:
            _number(sample[field], field)
            if field != "altitude_m" and sample[field] <= 0:
                raise ValueError(f"Atmosphere {field} must be positive")
        if not -500 <= sample["altitude_m"] <= 80000:
            raise ValueError(
                "Native atmosphere case outside the declared comparison envelope"
            )

    _cases(payload["accelerations"], "accelerations")
    shapes = {
        "euler_rad": (3,),
        "mass_slug": (),
        "inertia_slug_ft2": (3, 3),
        "velocity_fps": (3,),
        "omega_rad_s": (3,),
        "force_lbf": (3,),
        "moment_lbf_ft": (3,),
        "gravity_fps2": (3,),
        "velocity_dot_fps2": (3,),
        "omega_dot_rad_s2": (3,),
    }
    for sample in payload["accelerations"]:
        _keys(sample, shapes, "accelerations")
        for name, shape in shapes.items():
            _array(sample[name], shape, name)
        if sample["mass_slug"] <= 0:
            raise ValueError("Native mass must be positive")
    return payload


def parse_reference(contents):
    def reject_constant(value):
        raise ValueError(f"Nonstandard JSON number: {value}")

    def unique_fields(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError(f"Duplicate reference field: {name}")
            result[name] = value
        return result

    return validate_reference(
        json.loads(
            contents, parse_constant=reject_constant, object_pairs_hook=unique_fields
        )
    )


def load_reference(path):
    return parse_reference(Path(path).read_bytes())


def comparison_metric(name, actual, expected, *, atol, rtol):
    if actual.shape != expected.shape or actual.numel() == 0:
        raise ValueError(f"{name}: matching nonempty comparison shapes required")
    if actual.device != expected.device or actual.dtype != expected.dtype:
        raise ValueError(f"{name}: device and dtype mismatch")
    if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
        raise ValueError("Comparison tolerances must be finite and nonnegative")
    error = (actual - expected).abs()
    finite = torch.isfinite(actual) & torch.isfinite(expected) & torch.isfinite(error)
    within = finite & (error <= atol + rtol * expected.abs())
    safe = torch.where(finite, error, 0.0)
    nonzero = finite & (expected != 0)
    relative = torch.where(
        nonzero, safe / torch.where(nonzero, expected.abs(), 1.0), 0.0
    )
    failures = (~within).flatten().nonzero(as_tuple=False).flatten()
    return {
        "name": name,
        "shape": list(actual.shape),
        "elements": actual.numel(),
        "atol": atol,
        "rtol": rtol,
        "passed": bool(within.all()),
        "failed_elements": int(failures.numel()),
        "nonfinite_elements": int((~finite).sum().item()),
        "max_abs_error": float(safe.max().item()) if bool(finite.any()) else None,
        "max_relative_error_nonzero_reference": (
            float(relative.max().item())
            if bool(nonzero.any()) and bool(torch.isfinite(relative).all())
            else None
        ),
        "first_failed_flat_indices": failures[:8].cpu().tolist(),
    }


@torch.no_grad()
def compare_reference(payload, *, device="cpu", dtype=torch.float64):
    validate_reference(payload)
    if dtype not in (torch.float32, torch.float64):
        raise TypeError("Comparison dtype must be float32/float64")
    device = torch.empty(0, device=device).device
    make = lambda value: torch.tensor(value, device=device, dtype=dtype)
    metrics = []
    atol, rtol = (2e-11, 2e-11) if dtype == torch.float64 else (3e-6, 3e-6)

    def check(name, actual, expected, absolute=None, relative=None):
        metrics.append(
            comparison_metric(
                name,
                actual,
                expected,
                atol=atol if absolute is None else absolute,
                rtol=rtol if relative is None else relative,
            )
        )

    rotations = payload["rotations"]
    q = rotation.from_euler(make([c["euler_rad"] for c in rotations]))
    native_q = make([c["quaternion_wxyz"] for c in rotations])
    relative_q = rotation.multiply(
        rotation.conjugate(rotation.normalize_quaternion(native_q)),
        rotation.normalize_quaternion(q),
    )
    angle = 2 * torch.atan2(
        torch.linalg.vector_norm(relative_q[:, 1:], dim=-1), relative_q[:, 0].abs()
    )
    check("rotation.angle_rad", angle, torch.zeros_like(angle), relative=0.0)
    check(
        "rotation.body_to_ned",
        rotation.to_matrix(q),
        make([c["body_to_ned"] for c in rotations]),
    )
    check(
        "rotation.quaternion_dot",
        rotation.quaternion_derivative(q, make([c["omega_rad_s"] for c in rotations])),
        make([c["quaternion_dot"] for c in rotations]),
    )

    one, two = payload["table1d"], payload["table2d"]
    check(
        "table1d",
        Table1D(make(one["rows"]), make(one["values"]))(make(one["queries"])),
        make(one["expected"]),
    )
    query = make(two["queries"])
    check(
        "table2d",
        Table2D(make(two["rows"]), make(two["columns"]), make(two["values"]))(
            query[:, 0], query[:, 1]
        ),
        make(two["expected"]),
    )

    function = payload["functions"]
    graph = FunctionGraph.from_xml(function["xml"], device=device, dtype=dtype)
    properties = {
        name: make([c["properties"][name] for c in function["samples"]])
        for name in function["samples"][0]["properties"]
    }
    values = graph.evaluate(properties, make([0.0] * len(function["samples"])))
    if set(values) != set(function["samples"][0]["expected"]):
        raise ValueError("Native function output names do not match XML topology")
    for name, value in values.items():
        check(
            f"function.{name}",
            value,
            make([c["expected"][name] for c in function["samples"]]),
        )

    samples = payload["atmosphere"]
    atmosphere = StandardAtmosphere(device=device, dtype=dtype, profile="jsbsim")
    result = atmosphere(make([s["altitude_m"] for s in samples]))
    if not bool(result.valid.all()):
        raise ValueError(
            "Atmosphere cases cannot be represented in the selected configuration"
        )
    factor_p = units.LBF_TO_N / units.FT_TO_M**2
    factor_rho = units.SLUG_TO_KG / units.FT_TO_M**3
    for name, actual, field, factor in (
        ("temperature_K", result.temperature, "temperature_rankine", 1 / 1.8),
        ("pressure_Pa", result.pressure, "pressure_psf", factor_p),
        ("density_kg_m3", result.density, "density_slug_ft3", factor_rho),
        ("sound_speed_m_s", result.speed_of_sound, "sound_speed_fps", units.FT_TO_M),
    ):
        check(
            f"atmosphere.{name}",
            actual,
            make([s[field] * factor for s in samples]),
            absolute=2e-9 if dtype == torch.float64 else 3e-5,
            relative=5e-10 if dtype == torch.float64 else 2e-5,
        )

    samples = payload["accelerations"]
    state = FlightState.zeros(len(samples), device=device, dtype=dtype)
    state.velocity_body[:] = make([s["velocity_fps"] for s in samples]) * units.FT_TO_M
    state.omega_body[:] = make([s["omega_rad_s"] for s in samples])
    state.quaternion[:] = rotation.from_euler(make([s["euler_rad"] for s in samples]))
    props = MassProperties(
        make([s["mass_slug"] for s in samples]) * units.SLUG_TO_KG,
        torch.zeros_like(state.position_ned),
        make([s["inertia_slug_ft2"] for s in samples])
        * units.SLUG_TO_KG
        * units.FT_TO_M**2,
    )
    output = ModelOutput(
        Wrench(
            make([s["force_lbf"] for s in samples]) * units.LBF_TO_N,
            make([s["moment_lbf_ft"] for s in samples])
            * units.LBF_TO_N
            * units.FT_TO_M,
        ),
        state.systems,
    )
    derived = derivative(
        state, props, output, make([s["gravity_fps2"] for s in samples]) * units.FT_TO_M
    )
    check(
        "accelerations.velocity_dot_m_s2",
        derived[:, 3:6],
        make([s["velocity_dot_fps2"] for s in samples]) * units.FT_TO_M,
    )
    check(
        "accelerations.omega_dot_rad_s2",
        derived[:, 10:13],
        make([s["omega_dot_rad_s2"] for s in samples]),
    )
    return {
        "schema_version": 1,
        "passed": all(m["passed"] for m in metrics),
        "upstream": dict(BASELINE),
        "scope": dict(SCOPE),
        "device": str(device),
        "dtype": str(dtype),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_runtime": torch.version.cuda,
        "hardware": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor(),
        "comparison_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare a pinned native module reference; user execution only"
    )
    parser.add_argument("reference", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.reference.resolve():
        parser.error("Reference input and comparison report must use different paths")
    report = {
        "schema_version": 1,
        "passed": False,
        "reference_path": str(args.reference.resolve()),
        "requested_device": args.device,
        "requested_dtype": args.dtype,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
    }
    try:
        reference_bytes = args.reference.read_bytes()
        report["reference_sha256"] = hashlib.sha256(reference_bytes).hexdigest()
        payload = parse_reference(reference_bytes)
        report["native_generator"] = payload["generator"]
        report.update(
            compare_reference(
                payload, device=args.device, dtype=getattr(torch, args.dtype)
            )
        )
        package = Path(__file__).resolve().parents[1]
        digest = hashlib.sha256()
        for path in sorted(package.rglob("*.py")):
            digest.update(path.relative_to(package).as_posix().encode("utf-8") + b"\0")
            digest.update(path.read_bytes() + b"\0")
        report["backend_source_sha256"] = digest.hexdigest()
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
        report.update({"passed": False, "error": str(error)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for metric in report.get("metrics", []):
        print(
            f"{'PASS' if metric['passed'] else 'FAIL'} {metric['name']}: max_abs_error={metric['max_abs_error']}"
        )
    print(f"{'PASS' if report['passed'] else 'FAIL'}: report={args.output}")
    if "error" in report:
        print(report["error"])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
