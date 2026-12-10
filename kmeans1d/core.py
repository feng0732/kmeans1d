import ctypes
import os
from typing import List, NamedTuple, Sequence

import kmeans1d._core  # type: ignore


class Clustered(NamedTuple):
    clusters: List[int]
    centroids: List[float]

_DLL = ctypes.cdll.LoadLibrary(kmeans1d._core.__file__)

version_txt = os.path.join(os.path.dirname(__file__), 'version.txt')
with open(version_txt, 'r') as f:
    __version__ = f.read().strip()


def _as_c_double_array(array: Sequence[float], n: int):
    """
    Convert input to a ctypes array of n doubles.

    A contiguous one-dimensional buffer of native doubles (e.g., a float64
    numpy array or array.array('d')) is wrapped without copying when writable,
    or with a single fast memcpy when read-only. Other inputs (e.g., lists)
    are converted element by element.
    """
    c_type = ctypes.c_double * n
    try:
        view = memoryview(array)
    except TypeError:
        view = None
    if (
        view is not None
        and view.ndim == 1
        and view.format == 'd'
        and view.contiguous
    ):
        if view.readonly:
            return c_type.from_buffer_copy(view)
        # The ctypes array keeps a reference to the underlying buffer, so the
        # data stays alive for the duration of the C++ call.
        return c_type.from_buffer(array)
    return c_type(*array)


def cluster(array: Sequence[float], k: int) -> Clustered:
    """
    :param array: A sequence of floats
    :param k: Number of clusters (int)
    :return: A tuple with (clusters, centroids)
    """
    if k <= 0:
        raise ValueError(f'Invalid k: {k}')
    n = len(array)
    if n == 0:
        raise ValueError(f'Invalid len(array): {n}')
    k = min(k, n)
    # The C++ code allocates k * n entries, so k * n must fit in a size_t. A size_t has
    # 8 * sizeof(c_size_t) bits (8 bits per byte), so its largest value is 2 ** bits - 1
    # (SIZE_MAX in C++).
    max_size = 2 ** (8 * ctypes.sizeof(ctypes.c_size_t)) - 1
    if k * n > max_size:
        raise ValueError(f'k * len(array) is too large: {k * n}')

    c_array = _as_c_double_array(array, n)
    c_n = ctypes.c_size_t(n)
    c_k = ctypes.c_size_t(k)
    c_clusters = (ctypes.c_size_t * n)()
    c_centroids = (ctypes.c_double * k)()

    # c_k is in/out. Afterwards, it's the number of distinct centroids that have points.
    _DLL.cluster(c_array, c_n, ctypes.byref(c_k), c_clusters, c_centroids)
    if k == 1:
        # With one cluster, every point is in cluster 0, so converting the
        # clusters array element by element can be skipped.
        clusters = [0] * n
    else:
        clusters = list(c_clusters)
    centroids = c_centroids[:c_k.value]

    output = Clustered(clusters=clusters, centroids=centroids)

    return output
