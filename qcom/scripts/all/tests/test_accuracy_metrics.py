# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: MIT

"""Regression tests for the model-test cosine accuracy verifier."""

import numpy as np
import pytest

from qcom.model_test.accuracy_metrics import assert_cosine_similar, cosine_similarity


@pytest.mark.parametrize(
    "actual_shape, expected_shape",
    [
        ((2, 3), (3, 2)),
        ((6,), (2, 3)),
        ((), (1,)),
        ((0, 2), (0, 3)),
        ((2, 3), (2, 4)),
    ],
)
def test_cosine_similarity_rejects_mismatched_shapes(actual_shape, expected_shape):
    actual = np.ones(actual_shape, dtype=np.float32)
    expected = np.ones(expected_shape, dtype=np.float32)

    with pytest.raises(ValueError, match="shape mismatch") as error:
        cosine_similarity(actual, expected)

    assert str(error.value) == f"CosineSimilarity: shape mismatch {actual_shape} vs {expected_shape}"


def test_accuracy_assertion_rejects_reshaped_reference():
    actual = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    expected = actual.reshape(3, 2)

    with pytest.raises(ValueError, match="shape mismatch"):
        assert_cosine_similar(actual, expected, tolerance=0.999)


@pytest.mark.parametrize(
    "actual, expected, similarity",
    [
        (2.0, 2.0, 1.0),
        ([[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]], 1.0),
        ([1.0, 2.0], [-1.0, -2.0], -1.0),
        ([1.0, 0.0], [0.0, 1.0], 0.0),
        ([0.0, 0.0], [1.0, 2.0], 0.0),
        ([], [], 0.0),
    ],
)
def test_matching_shapes_preserve_cosine_similarity(actual, expected, similarity):
    score = cosine_similarity(np.array(actual, dtype=np.float32), np.array(expected, dtype=np.float32))

    assert score == pytest.approx(similarity)


def test_accuracy_assertion_accepts_matching_tensors():
    actual = np.arange(1, 7, dtype=np.float32).reshape(2, 3)

    assert_cosine_similar(actual, actual.copy(), tolerance=0.999)


def test_accuracy_assertion_rejects_dissimilar_tensors():
    actual = np.array([1.0, 0.0], dtype=np.float32)
    expected = np.array([0.0, 1.0], dtype=np.float32)

    with pytest.raises(AssertionError):
        assert_cosine_similar(actual, expected, tolerance=0.999)
