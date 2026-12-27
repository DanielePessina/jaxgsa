"""Sampling contract of ``jaxgsa.sobol``: budget keywords, repr, and entry-point types."""

from __future__ import annotations

import numpy as np
import pytest

import jaxgsa
from jaxgsa.benchmarks import ishigami


def test_sample_needs_exactly_one_of_n_samples_and_base_n():
    with pytest.raises(ValueError, match="n_samples.*base_n"):
        jaxgsa.sobol.sample(ishigami.PROBLEM, verbose=False)
    with pytest.raises(ValueError, match="n_samples.*base_n"):
        jaxgsa.sobol.sample(ishigami.PROBLEM, 1024, base_n=128, verbose=False)


def test_base_n_alone_sets_the_design():
    samples = jaxgsa.sobol.sample(ishigami.PROBLEM, base_n=64, seed=0, verbose=False)
    assert samples.base_n == 64


def test_a_seed_without_scrambling_is_refused():
    with pytest.raises(ValueError, match="seed has no effect with scramble=False"):
        jaxgsa.sobol.sample(ishigami.PROBLEM, 1024, scramble=False, seed=1, verbose=False)


def test_entry_points_refuse_a_problem_with_a_pointer_to_given_data_methods():
    Y = np.zeros(8)
    for function in (jaxgsa.sobol.analyze, jaxgsa.sobol.indices):
        with pytest.raises(TypeError, match=r"SobolSamples.*not a Problem.*jaxgsa\.rank"):
            function(ishigami.PROBLEM, Y)  # type: ignore[arg-type]
