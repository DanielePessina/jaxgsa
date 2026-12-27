"""The eFAST kernel against NumPy's Fourier transform."""

import numpy as np
import pytest


def reference(Y, d, omega, harmonics, low):
    n = len(Y) // d
    curves = Y.reshape(d, n, -1)
    power = np.abs(np.fft.fft(curves - curves.mean(1, keepdims=True), axis=1)) ** 2
    total = power[:, 1:].sum(1)
    own = 2 * power[:, omega * np.arange(1, harmonics + 1)].sum(1)
    return own / total, 1 - 2 * power[:, 1 : low + 1].sum(1) / total


def plan(n, harmonics=4):
    omega = (n - 1) // (2 * harmonics)
    return {"omega": omega, "harmonics": harmonics, "low": omega // 2}


def curves(n, d, s, seed=0):
    rng = np.random.default_rng(seed)
    t = np.tile(np.arange(n) / n, d)[:, None]
    wave = np.sin(2 * np.pi * plan(n)["omega"] * t) + np.cos(2 * np.pi * 2 * t)
    return wave * np.arange(1, s + 1) + 0.3 * rng.normal(size=(n * d, s)) + 5


@pytest.mark.parametrize("n", [65, 97, 128, 200, 257, 1000, 1009, 1024, 4096])
@pytest.mark.parametrize(("d", "s"), [(1, 1), (3, 1), (2, 7), (9, 1)])
def test_curves_of_any_length(rust, n, d, s):
    Y = curves(n, d, s)
    S1, ST, flat = rust.efast(Y, d, **plan(n))
    np.testing.assert_allclose((S1, ST), reference(Y, d, **plan(n)), atol=1e-12)
    assert not flat.any()


def test_many_outputs(rust):
    Y = curves(130, 3, 500)
    np.testing.assert_allclose(rust.efast(Y, 3, **plan(130))[:2], reference(Y, 3, **plan(130)), atol=1e-12)


@pytest.mark.parametrize("harmonics", [1, 2, 6])
def test_other_numbers_of_harmonics(rust, harmonics):
    Y, own = curves(300, 2, 2), plan(300, harmonics)
    np.testing.assert_allclose(rust.efast(Y, 2, **own)[:2], reference(Y, 2, **own), atol=1e-12)


@pytest.mark.parametrize("scale", [1e-300, 1e-150, 1e150, 3e307])
def test_extreme_scales(rust, scale):
    Y = curves(200, 2, 2) - 5
    got, want = rust.efast(Y * scale, 2, **plan(200)), rust.efast(Y, 2, **plan(200))
    np.testing.assert_allclose(got[:2], want[:2], atol=1e-11)


def test_a_far_offset(rust):
    Y = curves(200, 2, 2)
    np.testing.assert_allclose(rust.efast(Y + 1e8, 2, **plan(200))[:2], rust.efast(Y, 2, **plan(200))[:2], atol=1e-6)


def test_flat_and_bad_curves_touch_no_other(rust):
    Y = curves(200, 3, 3)
    want = np.array(rust.efast(Y, 3, **plan(200))[:2])
    Y[:200, 0], Y[210, 1], Y[410, 2] = 0.1, np.nan, np.inf
    S1, ST, flat = rust.efast(Y, 3, **plan(200))
    want[:, [0, 1, 2], [0, 1, 2]] = np.nan
    np.testing.assert_allclose((S1, ST), want, atol=1e-12)
    assert flat[0, 0] and flat.sum() == 1


def test_a_spread_below_the_type_of_the_outputs_is_no_variance(rust):
    Y = (curves(200, 2, 1) - 5) * 1e-40
    assert rust.efast(Y.astype(np.float32), 2, **plan(200))[2].all()
    assert not rust.efast(Y, 2, **plan(200))[2].any()
