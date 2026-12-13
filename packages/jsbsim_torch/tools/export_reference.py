"""TST-312/357: user-invoked native module and optional C172P trace generation.

Only stdlib is used here. The C++ program calls native JSBSim modules directly;
it does not calculate reference outputs using Torch or duplicate their equations.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

COMMIT = "66f7fafc07fe13e7ede9db20873030fed2881713"
TAG = "v1.3.3"


def run(command, log, *, stdout=None):
    log.write(("\n$ " + " ".join(map(str, command)) + "\n").encode("utf-8"))
    log.flush()
    return subprocess.run(
        [str(part) for part in command],
        check=True,
        stdout=log if stdout is None else stdout,
        stderr=log,
    )


def extract_archive(archive_path, destination):
    """The pinned archive has no links; validate all names before extraction."""
    with tarfile.open(archive_path, "r:") as archive:
        members = archive.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            if (
                path.is_absolute()
                or ".." in path.parts
                or not (member.isfile() or member.isdir())
            ):
                raise ValueError(f"Unexpected archive entry: {member.name}")
        archive.extractall(destination, members=members)


def generate(args):
    if shutil.which("git") is None or shutil.which("cmake") is None:
        raise ValueError(
            "Native reference export requires system git, CMake >=3.18 and a C++17 compiler"
        )
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    source = args.source.resolve()
    if args.work_root.resolve().is_relative_to(
        source
    ) or args.output.resolve().is_relative_to(source):
        raise ValueError(
            "Output and build directories must be outside the reference checkout"
        )
    actual = subprocess.run(
        ["git", "-C", str(source), "rev-parse", f"{TAG}^{{commit}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if actual != COMMIT:
        raise ValueError(
            f"Local {TAG} resolves to {actual}; required baseline is {COMMIT}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.work_root.mkdir(parents=True, exist_ok=True)
    # A fresh build prevents accidentally reusing a library from a different HEAD.
    # Keep artifacts and log for inspection; never modify or clean user's checkout.
    work = Path(
        tempfile.mkdtemp(prefix="native-reference-", dir=args.work_root)
    ).resolve()
    log_path = work / "build.log"
    print(f"Reference build directory: {work}", flush=True)
    print(f"Native source/build/export log: {log_path}", flush=True)
    with log_path.open("wb") as log:
        archive_path = work / "baseline.tar"
        with archive_path.open("wb") as stream:
            run(
                ["git", "-C", source, "archive", "--format=tar", COMMIT],
                log,
                stdout=stream,
            )
        snapshot = work / "source"
        snapshot.mkdir()
        extract_archive(archive_path, snapshot)
        helper = work / "exporter"
        shutil.copytree(Path(__file__).resolve().with_name("native_reference"), helper)
        digest = hashlib.sha256()
        for name in ("CMakeLists.txt", "export.cpp"):
            digest.update(
                name.encode("utf-8") + b"\0" + (helper / name).read_bytes() + b"\0"
            )
        exporter_hash = digest.hexdigest()
        build = work / "build"
        run(
            [
                "cmake",
                "-S",
                helper,
                "-B",
                build,
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DJSBSIM_SOURCE_DIR={snapshot}",
                f"-DREFERENCE_COMMIT={COMMIT}",
                f"-DEXPORTER_SHA256={exporter_hash}",
            ],
            log,
        )
        run(
            [
                "cmake",
                "--build",
                build,
                "--config",
                "Release",
                "--target",
                "jsbsim_native_reference",
                "--parallel",
                args.jobs,
            ],
            log,
        )
        raw = work / "native.json"
        executable = build / "bin" / "jsbsim_native_reference"
        command = [executable, raw]
        if args.aircraft == "c172p":
            command.append(snapshot)
        run(command, log)
        payload = json.loads(raw.read_text(encoding="utf-8"))
        if (
            payload["upstream"]["commit"] != COMMIT
            or payload["generator"]["exporter_sha256"] != exporter_hash
        ):
            raise ValueError(
                "Native executable provenance differs from the prepared source"
            )
        payload["generator"].update(
            {
                "source_archive_sha256": hashlib.sha256(
                    archive_path.read_bytes()
                ).hexdigest(),
                "executable_sha256": hashlib.sha256(
                    executable.read_bytes()
                ).hexdigest(),
                "cmake_cache_sha256": hashlib.sha256(
                    (build / "CMakeCache.txt").read_bytes()
                ).hexdigest(),
                "build_directory": str(build),
                "build_type": "Release",
                "jobs": args.jobs,
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "build_log": str(log_path),
                "source_checkout": str(source),
            }
        )
        if args.aircraft == "c172p":
            paths = (
                "aircraft/c172p/c172p.xml",
                "engine/eng_io320.xml",
                "engine/prop_75in2f.xml",
            )
            payload["c172p"]["sources"] = {
                path: hashlib.sha256((snapshot / path).read_bytes()).hexdigest()
                for path in paths
            }
        contents = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        # Atomic replacement keeps partial/failed export output out of the baseline.
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=args.output.parent,
            prefix=".native-reference-",
            delete=False,
        ) as staged:
            staged.write(contents)
            staged_path = Path(staged.name)
        try:
            staged_path.replace(args.output)
        finally:
            staged_path.unlink(missing_ok=True)
    print(f"Exported native baseline: {args.output}")
    print(
        "No Torch comparison has been run; use jsbsim_torch.validation.reference separately."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("thirdparty/jsbsim"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/native-reference/jsbsim-1.3.3.json"),
    )
    parser.add_argument(
        "--work-root", type=Path, default=Path("outputs/native-reference/builds")
    )
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--aircraft",
        choices=("c172p",),
        help="also generate a short powered C172P trace",
    )
    args = parser.parse_args()
    try:
        generate(args)
    except (
        OSError,
        ValueError,
        KeyError,
        subprocess.CalledProcessError,
        tarfile.TarError,
    ) as error:
        parser.exit(
            1,
            f"Native reference export failed: {error}\nSee the printed build.log if a build directory was created.\n",
        )


if __name__ == "__main__":
    main()
