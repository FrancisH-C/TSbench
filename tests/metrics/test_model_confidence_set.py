"""Tests for the model confidence set."""

import numpy as np
import pandas as pd
import pytest

from TSbench.metrics import ModelConfidenceSetResult, model_confidence_set
from TSbench.metrics.comparison import _bootstrap_indices, _model_confidence_set

# Losses of 4 models at 16 times, and bootstrap samples given by a formula, on
# which arch.bootstrap.MCS of the Python package arch 9.0.0 gives the
# p-values of P_VALUES (see test_matches_arch).
LOSSES = np.array([
    [0.64, 1.85, 0.36, 1.08], [1.29, 0.11, 0.61, 1.52], [0.56, 2.77, 0.37, 2.42],
    [0.92, 2.66, 0.34, 3.9], [0.01, 1.45, 0.7, 1.14], [0.51, 0.41, 0.3, 1.25],
    [0.17, 0.79, 3.0, 0.97], [0.96, 0.13, 1.96, 0.9], [0.0, 0.19, 1.4, 1.06],
    [1.19, 1.94, 0.35, 2.13], [1.37, 0.61, 4.29, 0.97], [1.21, 0.1, 0.3, 4.85],
    [0.05, 0.17, 1.23, 2.3], [0.54, 1.31, 0.41, 1.61], [2.1, 0.42, 6.21, 1.31],
    [0.71, 0.81, 0.67, 0.9],
])
_b, _t = np.meshgrid(np.arange(40), np.arange(16), indexing="ij")
INDICES = (3 * _b + 5 * _t + (_b * _t) % 7) % 16
P_VALUES = {
    # (model, MCS p-value) in the order of elimination
    "range": [(3, 0.0), (2, 0.05), (1, 0.275), (0, 1.0)],
    "max": [(3, 0.0), (2, 0.125), (1, 0.275), (0, 1.0)],
}


def _mcs_p_values(steps):
    return [
        (model, p) for (model, _), p in zip(
            steps, np.maximum.accumulate([p for _, p in steps]), strict=True
        )
    ]


class TestModelConfidenceSet:
    @pytest.mark.parametrize("statistic", ["range", "max"])
    def test_matches_arch(self, statistic):
        steps = _model_confidence_set(LOSSES, INDICES, statistic)
        result = _mcs_p_values(steps)
        assert [model for model, _ in result] == [m for m, _ in P_VALUES[statistic]]
        np.testing.assert_allclose(
            [p for _, p in result], [p for _, p in P_VALUES[statistic]], atol=1e-12
        )

    def test_result(self):
        losses = pd.DataFrame(LOSSES, columns=["a", "b", "c", "d"])
        result = model_confidence_set(losses, alpha=0.2, reps=200, seed=1)
        assert isinstance(result, ModelConfidenceSetResult)
        p_values = result.p_values
        assert sorted(p_values.index) == ["a", "b", "c", "d"]
        assert p_values.index.name == "model"
        # MCS p-values never decrease along the eliminations, the last is 1
        assert (np.diff(p_values.to_numpy()) >= 0).all()
        assert p_values.iloc[-1] == 1
        assert result.included == [m for m in "abcd" if p_values[m] >= 0.2]

    def test_models_are_numbered_without_names(self):
        result = model_confidence_set(LOSSES, reps=100, seed=1)
        assert sorted(result.p_values.index) == [0, 1, 2, 3]

    def test_the_seed_reproduces_the_set(self):
        first = model_confidence_set(LOSSES, reps=100, seed=4)
        second = model_confidence_set(LOSSES, reps=100, seed=np.random.default_rng(4))
        pd.testing.assert_series_equal(first.p_values, second.p_values)
        assert first.included == second.included

    @pytest.mark.parametrize("statistic", ["range", "max"])
    @pytest.mark.parametrize("bootstrap", ["stationary", "circular", "moving block"])
    def test_a_much_worse_model_is_left_out(self, statistic, bootstrap):
        rg = np.random.default_rng(6)
        loss = rg.standard_normal(200) ** 2
        # models 0 and 1 have the same mean loss, model 2 a larger one
        losses = np.column_stack([loss, loss[::-1], rg.standard_normal(200) ** 2 + 2])
        result = model_confidence_set(
            losses, statistic=statistic, bootstrap=bootstrap, reps=300, seed=7
        )
        assert result.p_values.index[0] == 2
        assert result.p_values[2] < 0.01
        assert result.included == [0, 1]

    def test_equally_accurate_models_are_kept(self):
        """Every model is in the set with probability about 1 - alpha."""
        rg = np.random.default_rng(8)
        kept = [
            len(model_confidence_set(
                rg.standard_normal((100, 3)) ** 2, alpha=0.1, reps=200, seed=rg
            ).included) == 3
            for _ in range(200)
        ]
        assert np.mean(kept) == pytest.approx(0.9, abs=0.07)

    def test_a_model_shifted_by_a_constant_is_left_out(self):
        rg = np.random.default_rng(9)
        losses = rg.standard_normal((50, 1)) ** 2 + [0, 0.1]
        result = model_confidence_set(losses, reps=100, seed=1)
        assert result.p_values[1] == 0
        assert result.included == [0]

    def test_identical_models(self):
        rg = np.random.default_rng(10)
        losses = np.repeat(rg.standard_normal((50, 1)) ** 2, 2, axis=1)
        assert len(model_confidence_set(losses, reps=100, seed=1).included) == 2
        with pytest.warns(RuntimeWarning, match="variance"):
            model_confidence_set(losses, statistic="max", reps=100, seed=1)

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"losses": np.ones((10, 1))}, "shape"),
            ({"losses": np.ones(10)}, "shape"),
            ({"losses": np.full((10, 2), np.nan)}, "finite"),
            ({"alpha": 0}, "alpha"),
            ({"alpha": 1.5}, "alpha"),
            ({"statistic": "T_R"}, "statistic"),
            ({"reps": 0}, "reps"),
            ({"block_size": 0}, "block_size"),
            ({"block_size": 17}, "block_size"),
            ({"bootstrap": "iid"}, "bootstrap"),
        ],
    )
    def test_invalid_arguments(self, kwargs, match):
        kwargs = {"losses": LOSSES, **kwargs}
        with pytest.raises(ValueError, match=match):
            model_confidence_set(**kwargs)


class TestBootstrap:
    @pytest.mark.parametrize("bootstrap", ["stationary", "circular", "moving block"])
    def test_shape_and_range(self, bootstrap):
        indices = _bootstrap_indices(
            23, 50, 4, bootstrap, np.random.default_rng(0)
        )
        assert indices.shape == (50, 23)
        assert indices.min() >= 0 and indices.max() < 23

    def test_circular_blocks(self):
        indices = _bootstrap_indices(10, 20, 4, "circular", np.random.default_rng(1))
        for row in indices:
            for start in (0, 4, 8):
                block = row[start:start + 4]
                np.testing.assert_array_equal(
                    block, (block[0] + np.arange(len(block))) % 10
                )

    def test_moving_blocks_do_not_wrap(self):
        indices = _bootstrap_indices(
            10, 20, 4, "moving block", np.random.default_rng(2)
        )
        for row in indices:
            for start in (0, 4, 8):
                block = row[start:start + 4]
                np.testing.assert_array_equal(block, block[0] + np.arange(len(block)))

    def test_stationary_blocks_have_the_mean_length(self):
        indices = _bootstrap_indices(
            1000, 50, 5, "stationary", np.random.default_rng(3)
        )
        # a time that does not follow the previous one starts a block
        follows = np.diff(indices, axis=1) % 1000 == 1
        assert 1 / (1 - follows.mean()) == pytest.approx(5, rel=0.05)
