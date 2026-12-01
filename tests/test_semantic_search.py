import numpy as np

from lectureai.semantic_search import normalize_vectors


def test_normalize_single_vector():
    result = normalize_vectors([3, 4])
    np.testing.assert_allclose(result, [0.6, 0.8])


def test_normalize_multiple_vectors():
    result = normalize_vectors([[3, 4], [0, 2]])
    np.testing.assert_allclose(result, [[0.6, 0.8], [0, 1]])


def test_normalize_zero_vector():
    result = normalize_vectors([0, 0])
    np.testing.assert_array_equal(result, [0, 0])


def test_normalize_empty_vectors():
    result = normalize_vectors(np.empty((0, 2)))
    assert result.shape == (0, 2)
    assert result.size == 0
