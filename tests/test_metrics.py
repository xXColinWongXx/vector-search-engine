import math

import numpy as np
import pytest

from vectorsearch.metrics import squared_l2


def reference_squared_l2(a, b):
    return math.fsum((float(x) - float(y)) ** 2 for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1.0, 2.0, 3.0], [4.0, 6.0, 8.0], 50.0),
        ([0.0, 0.0], [3.0, 4.0], 25.0),
        ([-1.0, -2.0], [1.0, 2.0], 20.0),
        ([-3.5], [1.5], 25.0),
        ([2.5, -1.0, 7.0], [2.5, -1.0, 7.0], 0.0),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_known_values(a, b, expected, dtype):
    result = squared_l2(np.array(a, dtype=dtype), np.array(b, dtype=dtype))
    assert type(result) is float
    assert result == expected


def test_mixed_dtypes():
    a = np.array([0.1, 0.2], dtype=np.float32)
    b = np.array([0.3, -0.4], dtype=np.float64)
    expected = reference_squared_l2(a, b)
    assert squared_l2(a, b) == pytest.approx(expected, rel=1e-15)
    assert squared_l2(b, a) == squared_l2(a, b)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_matches_reference_on_random_vectors(dtype):
    rng = np.random.default_rng(12345)
    a = rng.standard_normal(128).astype(dtype)
    b = rng.standard_normal(128).astype(dtype)
    expected = reference_squared_l2(a, b)
    assert squared_l2(a, b) == pytest.approx(expected, rel=1e-12)
    assert squared_l2(b, a) == squared_l2(a, b)


def test_does_not_mutate_inputs():
    a = np.array([1.0, -2.0, 3.0], dtype=np.float32)
    b = np.array([0.5, 4.0, -1.0], dtype=np.float64)
    a_before, b_before = a.copy(), b.copy()
    squared_l2(a, b)
    np.testing.assert_array_equal(a, a_before)
    np.testing.assert_array_equal(b, b_before)
    assert a.dtype == np.float32
    assert b.dtype == np.float64


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([3e38], [-3e38]),
        ([2e19], [0.0]),
    ],
)
def test_float32_values_that_overflow_in_float32(a, b):
    a32 = np.array(a, dtype=np.float32)
    b32 = np.array(b, dtype=np.float32)
    expected = (float(a32[0]) - float(b32[0])) ** 2
    assert squared_l2(a32, b32) == expected


def test_large_float64_distance_within_range():
    a = np.array([1e150, 0.0])
    b = np.array([0.0, -1e150])
    assert squared_l2(a, b) == pytest.approx(2e300, rel=1e-15)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([1e200], [-1e200]),
        ([1.5e308], [-1.5e308]),
        ([5e153, 5e153, 5e153], [-5e153, -5e153, -5e153]),
    ],
)
def test_float64_overflow_raises(a, b):
    with pytest.raises(OverflowError):
        squared_l2(np.array(a), np.array(b))


@pytest.mark.parametrize(
    "value",
    [
        [1.0, 2.0],
        (1.0, 2.0),
        1.0,
        np.float64(1.0),
    ],
)
def test_rejects_non_arrays(value):
    vector = np.array([1.0, 2.0])
    with pytest.raises(TypeError):
        squared_l2(value, vector)
    with pytest.raises(TypeError):
        squared_l2(vector, value)


@pytest.mark.parametrize(
    "dtype", [np.int64, np.float16, np.complex128, np.bool_, np.object_]
)
def test_rejects_unsupported_dtypes(dtype):
    vector = np.array([1.0, 0.0])
    with pytest.raises(TypeError):
        squared_l2(vector.astype(dtype), vector)
    with pytest.raises(TypeError):
        squared_l2(vector, vector.astype(dtype))


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (np.array(1.0), np.array(2.0)),
        (np.ones((1, 3)), np.ones((1, 3))),
        (np.ones(3), np.ones((1, 3))),
        (np.ones(3), np.ones(4)),
        (np.ones(0), np.ones(0)),
        (np.ones(0), np.ones(3)),
    ],
    ids=["zero-d", "two-d", "one-d-vs-two-d", "length-mismatch", "empty", "one-empty"],
)
def test_rejects_invalid_shapes(a, b):
    with pytest.raises(ValueError):
        squared_l2(a, b)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rejects_non_finite_values(bad_value, dtype):
    valid = np.array([1.0, 2.0], dtype=dtype)
    invalid = np.array([1.0, bad_value], dtype=dtype)
    with pytest.raises(ValueError):
        squared_l2(invalid, valid)
    with pytest.raises(ValueError):
        squared_l2(valid, invalid)
