import numpy as np

_SUPPORTED_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))


def _validate_vectors(a: np.ndarray, b: np.ndarray) -> None:
    for vector in (a, b):
        if not isinstance(vector, np.ndarray):
            raise TypeError(f"expected a NumPy array, got {type(vector).__name__}")
        if vector.dtype not in _SUPPORTED_DTYPES:
            raise TypeError(f"expected float32 or float64 dtype, got {vector.dtype}")
    for vector in (a, b):
        if vector.ndim != 1:
            raise ValueError(f"expected a one-dimensional array, got {vector.ndim}-D")
        if vector.size == 0:
            raise ValueError("vectors must not be empty")
        if not np.isfinite(vector).all():
            raise ValueError("vectors must not contain NaN or infinity")
    if a.shape != b.shape:
        raise ValueError(f"dimension mismatch: {a.shape[0]} != {b.shape[0]}")


def squared_l2(a: np.ndarray, b: np.ndarray) -> float:
    _validate_vectors(a, b)
    with np.errstate(over="ignore"):
        diff = np.subtract(a, b, dtype=np.float64)
        distance = float(np.dot(diff, diff))
    if not np.isfinite(distance):
        raise OverflowError("squared L2 distance exceeds the float64 range")
    return distance


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    _validate_vectors(a, b)
    a_max = np.max(np.abs(a))
    b_max = np.max(np.abs(b))
    if a_max == 0 or b_max == 0:
        raise ValueError("vectors must have a nonzero norm")
    a_scaled = np.divide(a, a_max, dtype=np.float64)
    b_scaled = np.divide(b, b_max, dtype=np.float64)
    similarity = np.dot(a_scaled, b_scaled) / np.sqrt(
        np.dot(a_scaled, a_scaled) * np.dot(b_scaled, b_scaled)
    )
    return float(1.0 - np.clip(similarity, -1.0, 1.0))


def negative_inner_product(a: np.ndarray, b: np.ndarray) -> float:
    _validate_vectors(a, b)
    product = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
    if not np.isfinite(product):
        raise OverflowError("inner product exceeds the float64 range")
    return -product
