"""TST-328: complete initial memory, frames, attribution and model identity."""

import copy
import hashlib
import json
import math
import tempfile
from pathlib import Path

import torch
from generic_fixtures import force_spec
from jsbsim_torch.models import InitialStateRecord, build_simulation, state_from_euler
from jsbsim_torch.sim import StateLayout
from support import TensorTest


def initial_record():
    return {
        "format": "jsbsim-torch/initial-state-v1",
        "coordinates": "fixed-ned-frd/wxyz/si",
        "model_id": "synthetic-initial-v1",
        "provenance": {
            "source": "synthetic fixture",
            "sha256": "a" * 64,
            "license": "Synthetic test data",
            "upstream_commit": "not-applicable",
        },
        "state": {
            "position_ned": [[1.0, 2.0, 3.0]],
            "velocity_body": [[4.0, 5.0, 6.0]],
            "quaternion": [[1.0, 0.0, 0.0, 0.0]],
            "omega_body": [[0.0, 0.0, 0.1]],
            "systems": {"memory": [[0.25, -0.5]]},
        },
    }


class InitializationTests(TensorTest):
    def load(self, record, *, n=2, dtype=torch.float64):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "initial.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            return InitialStateRecord.from_file(
                path,
                layout=StateLayout({"memory": 2, "stateless": 0}),
                model_id="synthetic-initial-v1",
                num_envs=n,
                device=self.device,
                dtype=dtype,
            )

    def test_shared_record_broadcast_digest_and_attribution(self):
        record = initial_record()
        loaded = self.load(record)
        self.close(loaded.state.position_ned, [[1.0, 2.0, 3.0]] * 2)
        self.close(loaded.state.velocity_body, [[4.0, 5.0, 6.0]] * 2)
        self.close(loaded.state.systems, [[0.25, -0.5]] * 2)
        self.assertEqual(
            loaded.source_digest,
            hashlib.sha256(json.dumps(record).encode()).hexdigest(),
        )
        self.assertEqual(loaded.provenance, record["provenance"])
        record["state"]["position_ned"][0][0] = 99.0
        self.close(loaded.state.position_ned, [[1.0, 2.0, 3.0]] * 2)

    def test_per_environment_fields_and_float32(self):
        record = initial_record()
        record["state"]["position_ned"] = [[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]]
        record["state"]["systems"]["memory"] = [[1.0, 2.0], [3.0, 4.0]]
        state = self.load(record, dtype=torch.float32).state
        self.close(state.position_ned, [[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]])
        self.close(state.systems, [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(state.data.dtype, torch.float32)

    def test_euler_constructor_known_attitude_and_input_ownership(self):
        layout = StateLayout({"memory": 2, "stateless": 0})
        position, systems = (
            self.tensor([[1.0, 2.0, 3.0]]),
            {"memory": self.tensor([[0.25, -0.5]])},
        )
        state = state_from_euler(
            position,
            self.tensor([[4.0, 5.0, 6.0]]),
            self.tensor([[0.0, 0.0, math.pi / 2]]),
            self.tensor([[0.0, 0.0, 0.1]]),
            layout,
            systems,
        )
        self.close(state.quaternion, [[math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]])
        position.zero_()
        systems["memory"].zero_()
        self.close(state.position_ned, [[1.0, 2.0, 3.0]])
        self.close(state.systems, [[0.25, -0.5]])

    def test_all_nonzero_named_memory_is_required_and_zero_width_is_not_data(self):
        for change in ("missing", "extra", "zero_width", "shape"):
            record = initial_record()
            if change == "missing":
                record["state"]["systems"] = {}
            elif change == "extra":
                record["state"]["systems"]["unknown"] = [[0.0]]
            elif change == "zero_width":
                record["state"]["systems"]["stateless"] = [[]]
            else:
                record["state"]["systems"]["memory"] = [[0.0]]
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load(record)

    def test_wrong_format_frames_model_and_provenance_are_rejected(self):
        candidates = []
        for field, value in (
            ("format", "native-jsbsim"),
            ("coordinates", "ecef/feet"),
            ("model_id", "other-model"),
        ):
            record = initial_record()
            record[field] = value
            candidates.append(record)
        for field, value in (
            ("sha256", "bad"),
            ("license", ""),
            ("upstream_commit", ""),
        ):
            record = initial_record()
            record["provenance"][field] = value
            candidates.append(record)
        for record in candidates:
            with self.subTest(record=record), self.assertRaises(ValueError):
                self.load(record)

    def test_degenerate_nonunit_and_nonfinite_initial_data_are_rejected(self):
        for quaternion in (
            [0.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [torch.nan, 0.0, 0.0, 0.0],
        ):
            record = initial_record()
            record["state"]["quaternion"] = [quaternion]
            with self.subTest(quaternion=quaternion), self.assertRaises(ValueError):
                self.load(record)
        record = initial_record()
        record["state"]["velocity_body"][0][0] = torch.inf
        with self.assertRaises(ValueError):
            self.load(record)

    def test_duplicate_json_keys_and_unknown_state_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.json"
            path.write_text('{"format":"a","format":"b"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                InitialStateRecord.from_file(
                    path,
                    layout=StateLayout({}),
                    model_id="x",
                    num_envs=1,
                    device=self.device,
                )
        record = initial_record()
        record["state"]["unknown"] = [[1.0]]
        with self.assertRaises(ValueError):
            self.load(record)

    def test_assembly_consumes_matching_offline_state_without_claiming_trim(self):
        spec = force_spec()
        blueprint = build_simulation(spec, 2, device=self.device, dtype=torch.float64)
        record = initial_record()
        record["model_id"] = blueprint.model.model_id
        record["state"]["systems"] = {"force_state": [[0.5]]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            runtime = build_simulation(
                copy.deepcopy(spec),
                2,
                device=self.device,
                dtype=torch.float64,
                initial_file=path,
            )
            self.close(
                runtime.simulation.read_state().position_ned, [[1.0, 2.0, 3.0]] * 2
            )
            self.close(runtime.simulation.read_state().systems, [[0.5]] * 2)
            self.close(runtime.simulation.physics_steps, [0, 0], atol=0, rtol=0)
            with self.assertRaises(ValueError):
                build_simulation(
                    spec,
                    2,
                    device=self.device,
                    dtype=torch.float64,
                    initial_state=runtime.simulation.read_state(),
                    initial_file=path,
                )
