"""TST-326: complete-candidate validation, reset boundary and transactionality."""

import torch
from jsbsim_torch.sim import BatchedParameters
from support import TensorTest


class ParameterTests(TensorTest):
    def integers(self, values):
        return torch.tensor(values, device=self.device, dtype=torch.long)

    def parameters(self):
        store = BatchedParameters(
            {"lower": self.tensor([[0.0], [0.0]]), "upper": self.tensor([[1.0], [2.0]])}
        )

        def bounds(values):
            if not bool((values["lower"] <= values["upper"]).all()):
                raise ValueError("Invalid coupled bounds")

        store.add_validator(bounds)
        return store

    def test_selected_update_changes_live_view_only_on_reset_rows(self):
        store = self.parameters()
        view = store.views["upper"]
        store.update(
            {"upper": self.tensor([[4.0]])},
            self.integers([1]),
            physics_steps=self.integers([9, 0]),
            fault_codes=self.integers([0, 0]),
        )
        self.close(view, [[1.0], [4.0]])
        self.close(store.views["lower"], [[0.0], [0.0]])
        with self.assertRaises(TypeError):
            store.views["new"] = self.tensor([[0.0], [0.0]])

    def test_coupled_candidate_is_validated_together(self):
        store = self.parameters()
        store.update(
            {"lower": self.tensor([[3.0]]), "upper": self.tensor([[4.0]])},
            self.integers([0]),
            physics_steps=self.integers([0, 0]),
            fault_codes=self.integers([0, 0]),
        )
        self.close(store.views["lower"], [[3.0], [0.0]])
        self.close(store.views["upper"], [[4.0], [2.0]])

    def test_invalid_candidate_and_unknown_field_do_not_partially_commit(self):
        store = self.parameters()
        before = store.state_dict()
        for updates in (
            {"lower": self.tensor([[3.0]])},
            {"upper": self.tensor([[4.0]]), "unknown": self.tensor([[0.0]])},
            {"upper": self.tensor([[torch.nan]])},
        ):
            with (
                self.subTest(updates=updates),
                self.assertRaises((ValueError, KeyError)),
            ):
                store.update(
                    updates,
                    self.integers([0]),
                    physics_steps=self.integers([0, 0]),
                    fault_codes=self.integers([0, 0]),
                )
            for name in before:
                self.close(store.views[name], before[name], atol=0, rtol=0)

    def test_running_faulted_duplicate_and_out_of_range_rows_are_rejected(self):
        store = self.parameters()
        for ids, ticks, faults in (
            ([0], [1, 0], [0, 0]),
            ([0], [0, 0], [2, 0]),
            ([0, 0], [0, 0], [0, 0]),
            ([-1], [0, 0], [0, 0]),
            ([2], [0, 0], [0, 0]),
        ):
            with (
                self.subTest(ids=ids, ticks=ticks, faults=faults),
                self.assertRaises(ValueError),
            ):
                store.update(
                    {"upper": self.tensor([[4.0]] * len(ids))},
                    self.integers(ids),
                    physics_steps=self.integers(ticks),
                    fault_codes=self.integers(faults),
                )
        self.close(store.views["upper"], [[1.0], [2.0]])

    def test_snapshot_replay_and_invalid_load_are_transactional(self):
        store = self.parameters()
        saved = store.state_dict()
        store.update(
            {"upper": self.tensor([[4.0]])},
            self.integers([1]),
            physics_steps=self.integers([0, 0]),
            fault_codes=self.integers([0, 0]),
        )
        live = store.views["upper"]
        store.load_state_dict(saved)
        self.close(live, [[1.0], [2.0]])
        bad = store.state_dict()
        bad["lower"][1] = 9.0
        with self.assertRaises(ValueError):
            store.load_state_dict(bad)
        self.close(live, [[1.0], [2.0]])
        saved["upper"].zero_()
        self.close(store.views["upper"], [[1.0], [2.0]])

    def test_input_ownership_shape_dtype_and_finiteness(self):
        source = self.tensor([[1.0], [2.0]])
        store = BatchedParameters({"gain": source})
        source.zero_()
        self.close(store.views["gain"], [[1.0], [2.0]])
        for bad in (self.tensor([[3.0]], torch.float32), self.tensor([[3.0, 4.0]])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                store.update(
                    {"gain": bad},
                    self.integers([0]),
                    physics_steps=self.integers([0, 0]),
                    fault_codes=self.integers([0, 0]),
                )
        with self.assertRaises(ValueError):
            BatchedParameters({"gain": self.tensor([[torch.inf]])})
