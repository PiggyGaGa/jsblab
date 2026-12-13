"""TST-320: independent counter streams, known answers and distribution checks."""

import math

import torch
from jsbsim_torch.sim import CounterRandom
from support import TensorTest


def reference_words(seed, identity, counter, stream=0, episode=0, block=0):
    """Scalar unsigned arithmetic oracle, separate from tensor limb arithmetic."""
    mask = (1 << 32) - 1
    words = [counter & mask, counter >> 32, block, identity]
    key = [(seed & mask) ^ stream, (seed >> 32) ^ episode]
    for _ in range(10):
        first, second = 0xD2511F53 * words[0], 0xCD9E8D57 * words[2]
        words = [
            (second >> 32) ^ words[1] ^ key[0],
            second & mask,
            (first >> 32) ^ words[3] ^ key[1],
            first & mask,
        ]
        key = [(key[0] + 0x9E3779B9) & mask, (key[1] + 0xBB67AE85) & mask]
    return words


class RandomStreamTests(TensorTest):
    def integers(self, values):
        return torch.tensor(values, device=self.device, dtype=torch.long)

    def test_published_philox_zero_known_answer(self):
        # Random123 v1.14.0 tests/kat_vectors, philox4x32 10, zero counter/key:
        # https://github.com/DEShawResearch/random123/blob/v1.14.0/tests/kat_vectors
        words = [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]
        stream = CounterRandom(0, self.integers([0]))
        expected = (self.tensor([words]) + 0.5) / (1 << 32)
        self.close(
            stream.uniform(self.integers([0]), 4, dtype=torch.float64),
            expected,
            atol=0,
            rtol=0,
        )

    def test_high_words_and_multiple_blocks_match_unsigned_oracle(self):
        seed = (1 << 62) + 123
        identities, counters, episodes = (
            [0, (1 << 32) - 1, 19],
            [0, (1 << 32) + 5, (1 << 62) + 17],
            [0, 1, 27],
        )
        rng = CounterRandom(seed, self.integers(identities))
        expected = []
        for identity, counter, episode in zip(identities, counters, episodes):
            words = sum(
                (
                    reference_words(seed, identity, counter, 71, episode, block)
                    for block in range(3)
                ),
                [],
            )[:9]
            expected.append([(word + 0.5) / (1 << 32) for word in words])
        actual = rng.uniform(
            self.integers(counters),
            9,
            stream=71,
            episode=self.integers(episodes),
            dtype=torch.float64,
        )
        self.close(actual, expected, atol=0, rtol=0)

    def test_reorder_single_batch_and_width_prefix_are_stable(self):
        ids, counters = self.integers([42, 3, 90]), self.integers([7, 11, 9])
        rng = CounterRandom(19, ids)
        original = rng.uniform(counters, 7, dtype=torch.float64)
        self.close(
            rng.uniform(counters, 3, dtype=torch.float64),
            original[:, :3],
            atol=0,
            rtol=0,
        )
        order = self.integers([2, 0, 1])
        self.close(
            CounterRandom(19, ids[order]).uniform(
                counters[order], 7, dtype=torch.float64
            ),
            original[order],
            atol=0,
            rtol=0,
        )
        for index in range(3):
            single = CounterRandom(19, ids[index : index + 1]).uniform(
                counters[index : index + 1], 7, dtype=torch.float64
            )
            self.close(single, original[index : index + 1], atol=0, rtol=0)

    def test_episode_and_stream_changes_do_not_advance_other_rows(self):
        rng = CounterRandom(31, self.integers([1, 2]))
        counters, episodes = self.integers([4, 4]), self.integers([0, 0])
        before = rng.normal(counters, 8, episode=episodes, dtype=torch.float64)
        episodes[1] += 1
        after = rng.normal(counters, 8, episode=episodes, dtype=torch.float64)
        self.close(after[:1], before[:1], atol=0, rtol=0)
        self.assertFalse(torch.equal(after[1], before[1]))
        self.assertFalse(
            torch.equal(rng.normal(counters, 8, stream=1, dtype=torch.float64), before)
        )
        episodes.zero_()
        self.close(
            rng.normal(counters, 8, episode=episodes, dtype=torch.float64),
            before,
            atol=0,
            rtol=0,
        )

    def test_owned_identity_record_and_reconstruction(self):
        ids = self.integers([7, 9])
        rng = CounterRandom(8, ids)
        ids.zero_()
        saved = rng.state_dict()
        restored = CounterRandom.from_state_dict(saved)
        saved["identities"].zero_()
        counters = self.integers([0, 0])
        self.close(
            restored.uniform(counters, 4), rng.uniform(counters, 4), atol=0, rtol=0
        )
        rng.identities.fill_(88)
        self.close(rng.identities, self.integers([7, 9]), atol=0, rtol=0)

    def test_uniform_normal_moments_and_open_interval(self):
        # Broad deterministic 6+ sigma sanity bounds; not a full RNG certification.
        rng = CounterRandom(
            123, torch.arange(4096, device=self.device, dtype=torch.long)
        )
        counter = torch.zeros(4096, device=self.device, dtype=torch.long)
        uniform = rng.uniform(counter, 8, stream=1, dtype=torch.float64)
        normal = rng.normal(counter, 8, stream=2, dtype=torch.float64)
        self.assertTrue(bool(((uniform > 0) & (uniform < 1)).all()))
        self.assertLess(abs(float(uniform.mean()) - 0.5), 0.02)
        self.assertLess(abs(float(uniform.var(unbiased=False)) - 1 / 12), 0.01)
        self.assertLess(abs(float(normal.mean())), 0.04)
        self.assertLess(abs(float(normal.var(unbiased=False)) - 1), 0.06)
        self.assertTrue(bool(torch.isfinite(normal).all()))
        self.assertTrue(math.isfinite(float(normal.square().mean())))

    def test_invalid_values_are_row_local_and_contracts_raise(self):
        rng = CounterRandom(0, self.integers([0, 1, 2]))
        result = rng.uniform(
            self.integers([0, -1, 0]), 3, episode=self.integers([0, 0, 1 << 32])
        )
        self.assertTrue(bool(torch.isfinite(result[0]).all()))
        self.assertTrue(bool(torch.isnan(result[1:]).all()))
        for seed, ids in (
            (-1, [0]),
            (True, [0]),
            (0, [1, 1]),
            (0, [-1]),
            (0, [1 << 32]),
        ):
            with self.subTest(seed=seed, ids=ids), self.assertRaises(ValueError):
                CounterRandom(seed, self.integers(ids))
        with self.assertRaises(ValueError):
            rng.uniform(self.tensor([0.0, 0.0, 0.0]), 3)
        with self.assertRaises(ValueError):
            rng.uniform(self.integers([0, 0, 0]), 0)
        with self.assertRaises(ValueError):
            rng.normal(self.integers([0, 0, 0]), 3, stream=-1)

    def test_float32_is_finite_open_and_does_not_touch_global_rng(self):
        state_before = torch.random.get_rng_state().clone()
        rng = CounterRandom(12, self.integers([0, 1]))
        values = rng.uniform(self.integers([0, 1]), 17, dtype=torch.float32)
        self.assertEqual(values.dtype, torch.float32)
        self.assertTrue(bool(((values > 0) & (values < 1)).all()))
        self.assertTrue(
            bool(torch.isfinite(rng.normal(self.integers([0, 1]), 17)).all())
        )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state_before))
