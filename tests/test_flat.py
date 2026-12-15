import numpy as np
import pytest

from vectorsearch.flat import FlatIndex

MAX_ID = 2**63 - 1


@pytest.mark.parametrize("metric", ["l2", "cosine", "ip"])
def test_new_index_is_empty(metric):
    index = FlatIndex(3, metric)
    assert index.dimension == 3
    assert index.metric == metric
    assert len(index) == 0
    assert index._vectors.shape == (0, 3)
    assert index._vectors.dtype == np.float32
    assert index._ids.shape == (0,)
    assert index._ids.dtype == np.int64


def test_default_metric_is_l2():
    assert FlatIndex(3).metric == "l2"


@pytest.mark.parametrize("dimension", [True, np.True_, 2.0, "3", None])
def test_rejects_invalid_dimension_types(dimension):
    with pytest.raises(TypeError):
        FlatIndex(dimension)


@pytest.mark.parametrize("dimension", [0, -1])
def test_rejects_nonpositive_dimensions(dimension):
    with pytest.raises(ValueError):
        FlatIndex(dimension)


@pytest.mark.parametrize("metric", ["euclidean", "L2", "", None])
def test_rejects_unsupported_metrics(metric):
    with pytest.raises(ValueError):
        FlatIndex(3, metric)


@pytest.mark.parametrize("attribute", ["dimension", "metric"])
def test_properties_are_read_only(attribute):
    with pytest.raises(AttributeError):
        setattr(FlatIndex(3), attribute, 5)


def test_batches_preserve_insertion_order():
    index = FlatIndex(2)
    first = np.array([[5.0, 6.0], [1.0, 2.0]], dtype=np.float32)
    second = np.array([[3.0, 4.0]], dtype=np.float32)
    index.add(first, ids=[20, 10])
    assert len(index) == 2
    index.add(second, ids=[15])
    assert len(index) == 3
    np.testing.assert_array_equal(index._vectors, np.vstack([first, second]))
    assert index._ids.tolist() == [20, 10, 15]


def test_automatic_ids_continue_across_batches():
    index = FlatIndex(2)
    index.add(np.ones((2, 2)))
    index.add(np.ones((3, 2)))
    assert index._ids.tolist() == [0, 1, 2, 3, 4]
    assert index._ids.dtype == np.int64


@pytest.mark.parametrize(
    ("count", "ids", "expected"),
    [
        (2, None, [10, 11]),
        (2, [7, 3], [7, 3]),
        (0, None, []),
        (0, [], []),
    ],
)
def test_add_returns_assigned_ids(count, ids, expected):
    index = FlatIndex(2)
    index.add(np.ones((1, 2)), ids=[9])
    result = index.add(np.ones((count, 2)), ids=ids)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int64
    assert result.tolist() == expected


def test_returned_ids_are_independent_of_index():
    index = FlatIndex(2)
    result = index.add(np.ones((2, 2)))
    result[:] = 50
    assert index._ids.tolist() == [0, 1]


def test_automatic_ids_follow_largest_id():
    index = FlatIndex(2)
    index.add(np.ones((1, 2)))
    index.add(np.ones((2, 2)), ids=[100, 50])
    index.add(np.ones((2, 2)))
    index.add(np.ones((1, 2)), ids=[7])
    index.add(np.ones((1, 2)))
    assert index._ids.tolist() == [0, 100, 50, 101, 102, 7, 103]


def test_automatic_ids_can_reach_maximum_then_exhaust():
    index = FlatIndex(2)
    index.add(np.ones((1, 2)), ids=[MAX_ID - 2])
    with pytest.raises(OverflowError):
        index.add(np.ones((3, 2)))
    index.add(np.ones((2, 2)))
    assert index._ids.tolist() == [MAX_ID - 2, MAX_ID - 1, MAX_ID]
    with pytest.raises(OverflowError):
        index.add(np.ones((1, 2)))
    index.add(np.empty((0, 2)))
    index.add(np.ones((1, 2)), ids=[0])
    assert index._ids.tolist() == [MAX_ID - 2, MAX_ID - 1, MAX_ID, 0]


@pytest.mark.parametrize(
    "ids",
    [
        [3, 1],
        (3, 1),
        range(3, 1, -1),
        np.array([3, 1], dtype=np.int32),
        np.array([3, 1], dtype=np.uint64),
        [np.int64(3), 1],
    ],
)
def test_accepts_integer_id_sequences(ids):
    index = FlatIndex(2)
    index.add(np.ones((2, 2)), ids=ids)
    assert index._ids.tolist() == [int(vector_id) for vector_id in ids]


@pytest.mark.parametrize(
    "ids",
    [
        [0, True],
        np.array([True, False]),
        [0, 1.0],
        np.array([0.0, 1.0]),
        [0, "1"],
        [0, None],
        np.array([[0], [1]]),
        "01",
        b"01",
        {0, 1},
        5,
    ],
)
def test_rejects_invalid_id_types(ids):
    index = FlatIndex(2)
    with pytest.raises(TypeError):
        index.add(np.ones((2, 2)), ids=ids)
    assert len(index) == 0


@pytest.mark.parametrize(
    "ids",
    [
        [0, -1],
        [0, MAX_ID + 1],
        np.array([0, MAX_ID + 1], dtype=np.uint64),
        [],
        [0],
        [0, 1, 2],
        [4, 4],
    ],
)
def test_rejects_invalid_id_values(ids):
    index = FlatIndex(2)
    with pytest.raises(ValueError):
        index.add(np.ones((2, 2)), ids=ids)
    assert len(index) == 0


@pytest.mark.parametrize("vectors", [[[1.0, 2.0]], ((1.0, 2.0),), 1.0, None])
def test_rejects_non_array_vectors(vectors):
    with pytest.raises(TypeError):
        FlatIndex(2).add(vectors)


@pytest.mark.parametrize(
    "dtype", [np.int64, np.float16, np.complex128, np.bool_, np.object_]
)
def test_rejects_unsupported_vector_dtypes(dtype):
    with pytest.raises(TypeError):
        FlatIndex(2).add(np.ones((1, 2), dtype=dtype))


@pytest.mark.parametrize("shape", [(), (2,), (1, 1, 2), (1, 3), (0,), (0, 3)])
def test_rejects_invalid_vector_shapes(shape):
    with pytest.raises(ValueError):
        FlatIndex(2).add(np.ones(shape))


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rejects_nonfinite_vectors(bad_value, dtype):
    with pytest.raises(ValueError):
        FlatIndex(2).add(np.array([[1.0, 2.0], [3.0, bad_value]], dtype=dtype))


def test_float64_vectors_are_stored_as_float32():
    vectors = np.array([[0.1, 1.0 + 1e-12], [-1e-60, 3e38]])
    index = FlatIndex(2)
    index.add(vectors)
    assert index._vectors.dtype == np.float32
    np.testing.assert_array_equal(index._vectors, vectors.astype(np.float32))


@pytest.mark.parametrize("value", [1e39, -1e39])
def test_rejects_float32_overflow(value):
    index = FlatIndex(2)
    with pytest.raises(OverflowError):
        index.add(np.array([[1.0, 2.0], [3.0, value]]))
    assert len(index) == 0


@pytest.mark.parametrize("zero_row", [[0.0, 0.0], [-0.0, 0.0], [1e-60, -1e-60]])
def test_zero_vectors_are_rejected_only_for_cosine(zero_row):
    vectors = np.array([[1.0, 0.0], zero_row])
    cosine = FlatIndex(2, "cosine")
    with pytest.raises(ValueError):
        cosine.add(vectors)
    assert len(cosine) == 0
    for metric in ("l2", "ip"):
        index = FlatIndex(2, metric)
        index.add(vectors)
        assert len(index) == 2


def test_cosine_vectors_are_stored_without_normalization():
    vectors = np.array([[3.0, 4.0], [0.0, 2.0]], dtype=np.float32)
    index = FlatIndex(2, "cosine")
    index.add(vectors)
    np.testing.assert_array_equal(index._vectors, vectors)


def test_identical_vectors_can_have_different_ids():
    index = FlatIndex(2)
    index.add(np.ones((2, 2)), ids=[1, 2])
    index.add(np.ones((1, 2)), ids=[3])
    np.testing.assert_array_equal(index._vectors, np.ones((3, 2)))
    assert index._ids.tolist() == [1, 2, 3]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_stored_data_is_independent_of_inputs(dtype):
    vectors = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=dtype)
    ids = np.array([5, 6], dtype=np.int64)
    index = FlatIndex(2)
    index.add(vectors, ids=ids)
    np.testing.assert_array_equal(vectors, [[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(ids, [5, 6])
    vectors[:] = 0.0
    ids[:] = 0
    np.testing.assert_array_equal(index._vectors, [[1.0, 2.0], [3.0, 4.0]])
    assert index._ids.tolist() == [5, 6]


@pytest.mark.parametrize(
    ("vectors", "ids", "error"),
    [
        (np.array([[1.0, 2.0], [np.nan, 1.0]]), [100, 101], ValueError),
        (np.array([[1.0, 2.0], [1e39, 1.0]]), [100, 101], OverflowError),
        (np.array([[1.0, 2.0], [0.0, 0.0]]), None, ValueError),
        (np.ones((2, 2)), [100, 4], ValueError),
        (np.ones((2, 2)), [100, 100], ValueError),
        (np.ones((2, 2)), [100, -1], ValueError),
        (np.ones((2, 2)), [100, "101"], TypeError),
        (np.ones((2, 2)), [100], ValueError),
    ],
)
def test_failed_insertion_leaves_index_unchanged(vectors, ids, error):
    index = FlatIndex(2, "cosine")
    index.add(np.array([[1.0, 2.0], [3.0, 4.0]]), ids=[4, 2])
    with pytest.raises(error):
        index.add(vectors, ids=ids)
    assert len(index) == 2
    np.testing.assert_array_equal(index._vectors, [[1.0, 2.0], [3.0, 4.0]])
    assert index._ids.tolist() == [4, 2]
    index.add(np.ones((1, 2)))
    assert index._ids.tolist() == [4, 2, 5]


@pytest.mark.parametrize("metric", ["l2", "cosine", "ip"])
@pytest.mark.parametrize("ids", [None, []])
def test_empty_batch_does_not_change_index(metric, ids):
    index = FlatIndex(2, metric)
    index.add(np.empty((0, 2)), ids=ids)
    assert len(index) == 0
    index.add(np.ones((1, 2)))
    index.add(np.empty((0, 2)), ids=ids)
    index.add(np.ones((1, 2)))
    assert index._ids.tolist() == [0, 1]


def test_empty_batch_rejects_nonempty_ids():
    with pytest.raises(ValueError):
        FlatIndex(2).add(np.empty((0, 2)), ids=[1])
