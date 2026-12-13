"""User-run verification with logs, environment/source records and strict status.

TST-329 / CHG-023/026/035. Does not build JSBSim, run benchmarks or start training.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import time
import traceback
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

GENERIC_MODULES = (
    "random_streams",
    "wind",
    "auxiliary",
    "shaft",
    "systems",
    "sampled_simulation",
    "parameters",
    "model_assembly",
    "initialization",
    "terrain",
    "contact",
    "contact_simulation",
    "fuel",
    "dynamic_mass",
    "fuel_simulation",
    "fuel_assembly",
)


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, value):
        self.console.write(value)
        self.log.write(value)
        return len(value)

    def flush(self):
        self.console.flush()
        self.log.flush()


def test_ids(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from test_ids(item)
        else:
            yield item.id()


def source_record(repo, package):
    paths = set((package / "src/jsbsim_torch").rglob("*.py"))
    paths.update((package / "tests").rglob("*.py"))
    paths.add(Path(__file__).resolve())
    paths.update(
        path
        for path in (
            repo / "uv.lock",
            repo / "pyproject.toml",
            package / "pyproject.toml",
            repo / "docs/examples/generic-model.json",
        )
        if path.is_file()
    )
    entries = {
        str(path.relative_to(repo)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }
    digest = hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {"sha256": digest, "files": entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("all", "generic"),
        default="all",
        help="all includes existing regression; generic selects generic extension modules",
    )
    parser.add_argument(
        "--module",
        nargs="+",
        choices=GENERIC_MODULES,
        help="select specific generic modules instead of a suite",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu (default), cuda, or cuda:N; no implicit GPU fallback",
    )
    parser.add_argument(
        "--output-dir", help="default: outputs/backend-tests/verify-<suite>-<device>"
    )
    args = parser.parse_args()
    if args.device != "cpu" and not re.fullmatch(r"cuda(?::[0-9]+)?", args.device):
        parser.error("device must be cpu, cuda, or cuda:N")
    if args.module and len(set(args.module)) != len(args.module):
        parser.error("duplicate module selections are not allowed")
    package = Path(__file__).resolve().parents[1]
    repo = Path(__file__).resolve().parents[3]
    label = "modules" if args.module else args.suite
    output = Path(
        args.output_dir
        or repo
        / f"outputs/backend-tests/verify-{label}-{args.device.replace(':', '-')}"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "format": "jsbsim-torch/verification-v1",
        "status": "infrastructure_error",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "entry_argv": sys.argv,
        "requested_device": args.device,
        "suite": label,
        "selected_modules": args.module,
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "tests_run": 0,
        "failures": [],
        "errors": [],
        "skipped": [],
    }
    exit_code = 2
    started = time.perf_counter()
    with (output / "tests.log").open("w", encoding="utf-8") as log:
        tee = Tee(sys.stderr, log)
        with redirect_stdout(tee), redirect_stderr(tee):
            try:
                import torch

                device = torch.device(args.device)
                if device.type == "cuda":
                    if not torch.cuda.is_available():
                        raise RuntimeError(
                            "CUDA was requested but is unavailable; no tests were skipped or run on CPU"
                        )
                    index = 0 if device.index is None else device.index
                    torch.cuda.set_device(index)
                    device = torch.device("cuda", index)
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    report["cuda_device_name"] = torch.cuda.get_device_name(device)
                os.environ["JSBSIM_TORCH_TEST_DEVICE"] = str(device)
                report.update(
                    device=str(device),
                    torch=str(torch.__version__),
                    torch_cuda_build=torch.version.cuda,
                    torch_threads=torch.get_num_threads(),
                    sources=source_record(repo, package),
                )
                try:
                    report["package_version"] = importlib.metadata.version(
                        "jsbsim-torch"
                    )
                except importlib.metadata.PackageNotFoundError:
                    report["package_version"] = None
                loader = unittest.TestLoader()
                tests = package / "tests"
                if args.module or args.suite == "generic":
                    modules = args.module or GENERIC_MODULES
                    suite = unittest.TestSuite(
                        loader.discover(str(tests), pattern=f"test_{module}.py")
                        for module in modules
                    )
                else:
                    suite = loader.discover(str(tests), pattern="test_*.py")
                report["test_ids"] = list(test_ids(suite))
                if not report["test_ids"]:
                    raise RuntimeError(
                        "No tests discovered; refusing to report success"
                    )
                result = unittest.TextTestRunner(stream=tee, verbosity=2).run(suite)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    report["cuda_peak_allocated_bytes"] = (
                        torch.cuda.max_memory_allocated(device)
                    )
                report.update(
                    tests_run=result.testsRun,
                    failures=[t.id() for t, _ in result.failures],
                    errors=[t.id() for t, _ in result.errors],
                    skipped=[
                        {"test": t.id(), "reason": reason}
                        for t, reason in result.skipped
                    ],
                    expected_failures=[t.id() for t, _ in result.expectedFailures],
                    unexpected_successes=[t.id() for t in result.unexpectedSuccesses],
                )
                passed = (
                    result.wasSuccessful()
                    and result.testsRun == len(report["test_ids"]) > 0
                    and not result.skipped
                    and not result.expectedFailures
                )
                report["status"] = "passed" if passed else "failed"
                exit_code = 0 if passed else 1
                sources_after = source_record(repo, package)
                report["sources_unchanged"] = (
                    sources_after["sha256"] == report["sources"]["sha256"]
                )
                if not report["sources_unchanged"]:
                    report["sources_after"] = sources_after
                    raise RuntimeError(
                        "Source files changed during verification; result provenance is not stable"
                    )
            except KeyboardInterrupt:
                report["status"] = "interrupted"
                exit_code = 130
                traceback.print_exc()
            except Exception as error:
                report["status"] = "infrastructure_error"
                exit_code = 2
                report["infrastructure_error"] = f"{type(error).__name__}: {error}"
                traceback.print_exc()
        tee.flush()
    report["elapsed_seconds"] = time.perf_counter() - started
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["process_peak_rss_bytes"] = (
            peak if sys.platform == "darwin" else peak * 1024
        )
    except ImportError:
        report["process_peak_rss_bytes"] = None
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"Verification {report['status']}: {report['tests_run']} tests; report: {output / 'summary.json'}"
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
