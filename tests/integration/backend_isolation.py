"""TST-109 isolated installation and runtime check for jsbsim-torch."""

import importlib.metadata
import importlib.util
import platform
import sys
import unittest
from pathlib import Path

import jsbsim_torch
import torch
from jsbsim_torch.models import simulation_from_file


class BackendIsolationTests(unittest.TestCase):
    def test_standalone_model_load_advance_and_partial_reset(self):
        self.assertIsNone(importlib.util.find_spec("jsblab"))
        self.assertIsNone(importlib.util.find_spec("rsl_rl"))
        repo = Path(__file__).resolve().parents[2]
        distribution = importlib.metadata.distribution("jsbsim-torch")
        package_entry = "jsbsim_torch/__init__.py"
        self.assertIn(
            package_entry, {path.as_posix() for path in distribution.files or ()}
        )
        package_file = Path(jsbsim_torch.__file__).resolve()
        installed_file = Path(distribution.locate_file(package_entry)).resolve()
        self.assertEqual(package_file, installed_file)
        self.assertFalse(package_file.is_relative_to((repo / ".venv").resolve()))
        self.assertFalse(
            package_file.is_relative_to((repo / "packages/jsbsim_torch/src").resolve())
        )

        model_path = repo / "docs/examples/generic-model.json"
        runtime = simulation_from_file(model_path, 2, device="cpu", dtype=torch.float64)
        sim = runtime.simulation
        initial = sim.read_initial_state()
        applied = runtime.step(torch.tensor([[1.0], [0.5]], dtype=torch.float64))
        torch.testing.assert_close(
            applied.fault_codes, torch.zeros(2, dtype=torch.long)
        )
        before_reset = sim.read_state()
        self.assertTrue((before_reset.velocity_body[:, 0] > 0).all())

        runtime.reset(torch.tensor([1]))
        state = sim.read_state()
        torch.testing.assert_close(state.data[0], before_reset.data[0])
        torch.testing.assert_close(state.data[1], initial.data[1])
        torch.testing.assert_close(sim.physics_steps, torch.tensor([1, 0]))
        torch.testing.assert_close(runtime.episodes, torch.tensor([0, 1]))


if __name__ == "__main__":
    print(
        f"Python {platform.python_version()} | Torch {torch.__version__} | "
        f"jsbsim-torch {importlib.metadata.version('jsbsim-torch')} | device cpu",
        flush=True,
    )
    print(
        f"Interpreter prefix {sys.prefix} | backend import {jsbsim_torch.__file__}",
        flush=True,
    )
    unittest.main()
