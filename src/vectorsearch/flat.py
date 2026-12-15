from collections.abc import Sequence

import numpy as np

_METRICS = ("l2", "cosine", "ip")
_MAX_ID = np.iinfo(np.int64).max


class FlatIndex:
    def __init__(self, dimension: int, metric: str = "l2") -> None:
        if isinstance(dimension, bool) or not isinstance(dimension, (int, np.integer)):
            raise TypeError(
                f"dimension must be an integer, got {type(dimension).__name__}"
            )
        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}")
        if metric not in _METRICS:
            raise ValueError(f"metric must be one of {_METRICS}, got {metric!r}")
        self._dimension = int(dimension)
        self._metric = metric
        self._vectors = np.empty((0, self._dimension), dtype=np.float32)
        self._ids = np.empty(0, dtype=np.int64)
        self._next_id = 0

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def metric(self) -> str:
        return self._metric

    def __len__(self) -> int:
        return len(self._ids)

    def add(
        self, vectors: np.ndarray, ids: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        new_vectors = self._prepare_vectors(vectors)
        new_ids = self._prepare_ids(ids, len(new_vectors))
        if len(new_vectors) == 0:
            return new_ids
        all_vectors = np.concatenate((self._vectors, new_vectors))
        all_ids = np.concatenate((self._ids, new_ids))
        self._vectors = all_vectors
        self._ids = all_ids
        self._next_id = max(self._next_id, int(new_ids.max()) + 1)
        return new_ids

    def _prepare_vectors(self, vectors: np.ndarray) -> np.ndarray:
        if not isinstance(vectors, np.ndarray):
            raise TypeError(f"expected a NumPy array, got {type(vectors).__name__}")
        if vectors.dtype not in (np.float32, np.float64):
            raise TypeError(f"expected float32 or float64 dtype, got {vectors.dtype}")
        if vectors.ndim != 2:
            raise ValueError(f"expected a two-dimensional array, got {vectors.ndim}-D")
        if vectors.shape[1] != self._dimension:
            raise ValueError(
                f"dimension mismatch: {vectors.shape[1]} != {self._dimension}"
            )
        if not np.isfinite(vectors).all():
            raise ValueError("vectors must not contain NaN or infinity")
        with np.errstate(over="ignore"):
            converted = vectors.astype(np.float32)
        if not np.isfinite(converted).all():
            raise OverflowError("vector values exceed the float32 range")
        if self._metric == "cosine" and not converted.any(axis=1).all():
            raise ValueError("cosine vectors must be nonzero after float32 conversion")
        return converted

    def _prepare_ids(
        self, ids: Sequence[int] | np.ndarray | None, count: int
    ) -> np.ndarray:
        if ids is None:
            if self._next_id + count - 1 > _MAX_ID:
                raise OverflowError("automatic IDs exceed the int64 range")
            return np.array(range(self._next_id, self._next_id + count), dtype=np.int64)
        if not isinstance(ids, (list, tuple, range, np.ndarray)):
            raise TypeError(f"expected a sequence of IDs, got {type(ids).__name__}")
        if len(ids) != count:
            raise ValueError(f"expected {count} IDs, got {len(ids)}")
        for vector_id in ids:
            if isinstance(vector_id, bool) or not isinstance(
                vector_id, (int, np.integer)
            ):
                raise TypeError(f"IDs must be integers, got {type(vector_id).__name__}")
            if not 0 <= vector_id <= _MAX_ID:
                raise ValueError(f"ID out of range: {vector_id}")
        new_ids = np.array(ids, dtype=np.int64)
        if len(np.unique(new_ids)) != count:
            raise ValueError("IDs must be unique within a batch")
        if np.isin(new_ids, self._ids).any():
            raise ValueError("IDs must not already exist in the index")
        return new_ids
