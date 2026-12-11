import math

import numpy as np
import pytest

from vectorsearch.metrics import cosine_distance, negative_inner_product, squared_l2

METRICS = [squared_l2, cosine_distance, negative_inner_product]


def reference_squared_l2(a, b):
    return math.fsum((float(x) - float(y)) ** 2 for x, y in zip(a, b, strict=True))


def reference_cosine_distance(a, b):
    dot = math.fsum(float(x) * float(y) for x, y in zip(a, b, strict=True))
    a_norm = math.sqrt(math.fsum(float(x) ** 2 for x in a))
    b_norm = math.sqrt(math.fsum(float(y) ** 2 for y in b))
    return 1.0 - dot / (a_norm * b_norm)


def reference_negative_inner_product(a, b):
    return -math.fsum(float(x) * float(y) for x, y in zip(a, b, strict=True))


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


@pytest.mark.parametrize("metric", METRICS)
def test_does_not_mutate_inputs(metric):
    a = np.array([1.0, -2.0, 3.0], dtype=np.float32)
    b = np.array([0.5, 4.0, -1.0], dtype=np.float64)
    a_before, b_before = a.copy(), b.copy()
    metric(a, b)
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
@pytest.mark.parametrize("metric", METRICS)
def test_rejects_non_arrays(metric, value):
    vector = np.array([1.0, 2.0])
    with pytest.raises(TypeError):
        metric(value, vector)
    with pytest.raises(TypeError):
        metric(vector, value)


@pytest.mark.parametrize(
    "dtype", [np.int64, np.float16, np.complex128, np.bool_, np.object_]
)
@pytest.mark.parametrize("metric", METRICS)
def test_rejects_unsupported_dtypes(metric, dtype):
    vector = np.array([1.0, 0.0])
    with pytest.raises(TypeError):
        metric(vector.astype(dtype), vector)
    with pytest.raises(TypeError):
        metric(vector, vector.astype(dtype))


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
@pytest.mark.parametrize("metric", METRICS)
def test_rejects_invalid_shapes(metric, a, b):
    with pytest.raises(ValueError):
        metric(a, b)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("metric", METRICS)
def test_rejects_non_finite_values(metric, bad_value, dtype):
    valid = np.array([1.0, 2.0], dtype=dtype)
    invalid = np.array([1.0, bad_value], dtype=dtype)
    with pytest.raises(ValueError):
        metric(invalid, valid)
    with pytest.raises(ValueError):
        metric(valid, invalid)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 0.0),
        ([1.0, 2.0, 3.0], [3.0, 6.0, 9.0], 0.0),
        ([1.0, -2.0, 3.0], [-2.0, 4.0, -6.0], 2.0),
        ([1.0, 0.0], [0.0, 5.0], 1.0),
        ([1.0, 2.0], [-2.0, 1.0], 1.0),
        ([1.0, 0.0], [1.0, 1.0], 1.0 - 1.0 / math.sqrt(2.0)),
        ([3.0, 4.0], [4.0, 3.0], 0.04),
        ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], 1.0 - 32.0 / math.sqrt(14.0 * 77.0)),
        ([-2.5], [4.0], 2.0),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cosine_known_values(a, b, expected, dtype):
    result = cosine_distance(np.array(a, dtype=dtype), np.array(b, dtype=dtype))
    assert type(result) is float
    assert result == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize(
    ("a_dtype", "b_dtype"),
    [
        (np.float32, np.float32),
        (np.float64, np.float64),
        (np.float32, np.float64),
    ],
)
def test_cosine_matches_reference_on_random_vectors(a_dtype, b_dtype):
    rng = np.random.default_rng(12345)
    a = rng.standard_normal(128).astype(a_dtype)
    b = rng.standard_normal(128).astype(b_dtype)
    expected = reference_cosine_distance(a, b)
    assert cosine_distance(a, b) == pytest.approx(expected, abs=1e-12)
    assert cosine_distance(b, a) == cosine_distance(a, b)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1e308, 1e308], [1e308, 1e308], 0.0),
        ([1e308, 1e308], [1e308, -1e308], 1.0),
        ([1e300, 1e300], [1e300, 0.0], 1.0 - 1.0 / math.sqrt(2.0)),
        ([1e300, 1e-300], [1e-300, 1e300], 1.0),
        ([5e-324, 5e-324], [5e-324, 0.0], 1.0 - 1.0 / math.sqrt(2.0)),
        ([1e-300, -1e-300], [-1e-300, 1e-300], 2.0),
        ([1e300, 1e300], [1e-300, 1e-300], 0.0),
    ],
)
def test_cosine_extreme_float64_values(a, b, expected):
    assert cosine_distance(np.array(a), np.array(b)) == pytest.approx(
        expected, abs=1e-15
    )


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([3e38, 3e38], [3e38, 0.0], 1.0 - 1.0 / math.sqrt(2.0)),
        ([1e-45, 1e-45], [1e-45, 0.0], 1.0 - 1.0 / math.sqrt(2.0)),
    ],
)
def test_cosine_extreme_float32_values(a, b, expected):
    a32 = np.array(a, dtype=np.float32)
    b32 = np.array(b, dtype=np.float32)
    assert cosine_distance(a32, b32) == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([0.0, 0.0], [1.0, 2.0]),
        ([1.0, 2.0], [0.0, 0.0]),
        ([0.0, 0.0], [0.0, 0.0]),
        ([-0.0, 0.0], [1.0, 2.0]),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cosine_rejects_zero_vectors(a, b, dtype):
    with pytest.raises(ValueError):
        cosine_distance(np.array(a, dtype=dtype), np.array(b, dtype=dtype))


def test_cosine_output_range():
    rng = np.random.default_rng(2024)
    for _ in range(200):
        a = rng.standard_normal(16) * 10.0 ** rng.integers(-150, 150)
        scale = rng.uniform(0.1, 10.0)
        b = rng.standard_normal(16)
        for other in (a * scale, -a * scale, b):
            assert 0.0 <= cosine_distance(a, other) <= 2.0


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], -32.0),
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], -14.0),
        ([1.0, 0.0], [0.0, 5.0], 0.0),
        ([1.0, -2.0], [-1.0, 2.0], 5.0),
        ([0.0, 0.0], [1.0, 2.0], 0.0),
        ([0.0, 0.0], [0.0, 0.0], 0.0),
        ([-1.0, -2.0], [-3.0, 4.0], 5.0),
        ([-1.5], [2.0], 3.0),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_negative_inner_product_known_values(a, b, expected, dtype):
    result = negative_inner_product(np.array(a, dtype=dtype), np.array(b, dtype=dtype))
    assert type(result) is float
    assert result == expected


@pytest.mark.parametrize(
    ("a_dtype", "b_dtype"),
    [
        (np.float32, np.float32),
        (np.float64, np.float64),
        (np.float32, np.float64),
    ],
)
def test_negative_inner_product_matches_reference_on_random_vectors(a_dtype, b_dtype):
    rng = np.random.default_rng(12345)
    a = rng.standard_normal(128).astype(a_dtype)
    b = rng.standard_normal(128).astype(b_dtype)
    expected = reference_negative_inner_product(a, b)
    assert negative_inner_product(a, b) == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert negative_inner_product(b, a) == negative_inner_product(a, b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([3e38], [3e38]),
        ([3e38, 3e38], [3e38, -3e38]),
    ],
)
def test_negative_inner_product_float32_values_that_overflow_in_float32(a, b):
    a32 = np.array(a, dtype=np.float32)
    b32 = np.array(b, dtype=np.float32)
    expected = reference_negative_inner_product(a32, b32)
    assert negative_inner_product(a32, b32) == expected


def test_negative_inner_product_large_float64_within_range():
    a = np.array([1e150, 1e150])
    b = np.array([1e150, -2e150])
    assert negative_inner_product(a, b) == pytest.approx(1e300, rel=1e-15)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([1e200], [1e200]),
        ([1e200], [-1e200]),
        ([1e154, 1e154], [1e154, 1e154]),
        ([1e200, 1e200], [1e200, -1e200]),
    ],
)
def test_negative_inner_product_float64_overflow_raises(a, b):
    with pytest.raises(OverflowError):
        negative_inner_product(np.array(a), np.array(b))


def test_negative_inner_product_ranks_larger_inner_products_first():
    query = np.array([1.0, 2.0])
    candidates = [
        np.array([0.0, -1.0]),
        np.array([4.0, 0.0]),
        np.array([1.0, 1.0]),
        np.array([2.0, 2.0]),
    ]
    ranked = sorted(
        candidates, key=lambda vector: negative_inner_product(query, vector)
    )
    expected = sorted(candidates, key=lambda vector: -float(np.dot(query, vector)))
    assert [vector.tolist() for vector in ranked] == [
        [2.0, 2.0],
        [4.0, 0.0],
        [1.0, 1.0],
        [0.0, -1.0],
    ]
    assert [vector.tolist() for vector in ranked] == [
        vector.tolist() for vector in expected
    ]
