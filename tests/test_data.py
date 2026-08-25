# -*- coding: utf-8 -*-
"""
Data tests - verify that the processed MNIST dataset has the expected
size, shape, and label properties.

The tests are skipped automatically when the processed data files are
absent (e.g. in CI before `make data` has been run).  All heavy I/O is
done once per session via the fixtures defined in conftest.py.
"""

import torch
import pytest

# Expected dataset sizes after running make_dataset
N_TRAIN = 25_000
N_TEST = 5_000

# Expected image tensor shape: (C, H, W)
EXPECTED_IMAGE_SHAPE = torch.Size([1, 28, 28])

# MNIST has 10 digit classes (0-9)
N_CLASSES = 10


# ---------------------------------------------------------------------------
# Training-set tests
# ---------------------------------------------------------------------------

class TestTrainDataset:
    def test_train_dataset_length(self, train_dataset):
        """Training set must contain exactly N_TRAIN samples."""
        assert len(train_dataset) == N_TRAIN, (
            f"Expected {N_TRAIN} training samples, got {len(train_dataset)}"
        )

    def test_train_image_shape(self, train_dataset):
        """Every training image must have shape [1, 28, 28]."""
        bad = [
            i for i, (img, _) in enumerate(train_dataset)
            if img.shape != EXPECTED_IMAGE_SHAPE
        ]
        assert bad == [], (
            f"Training images at indices {bad[:10]} have wrong shape "
            f"(expected {EXPECTED_IMAGE_SHAPE})"
        )

    def test_train_labels_not_none(self, train_dataset):
        """Every training label must be non-None."""
        assert all(label is not None for _, label in train_dataset), (
            "Some training labels are None"
        )

    def test_train_labels_in_valid_range(self, train_dataset):
        """Training labels must be integers in [0, N_CLASSES)."""
        bad = [
            int(label) for _, label in train_dataset
            if int(label) < 0 or int(label) >= N_CLASSES
        ]
        assert bad == [], (
            f"Training set contains out-of-range labels: {set(bad)}"
        )


# ---------------------------------------------------------------------------
# Test-set tests
# ---------------------------------------------------------------------------

class TestTestDataset:
    def test_test_dataset_length(self, test_dataset):
        """Test set must contain exactly N_TEST samples."""
        assert len(test_dataset) == N_TEST, (
            f"Expected {N_TEST} test samples, got {len(test_dataset)}"
        )

    def test_test_image_shape(self, test_dataset):
        """Every test image must have shape [1, 28, 28]."""
        bad = [
            i for i, (img, _) in enumerate(test_dataset)
            if img.shape != EXPECTED_IMAGE_SHAPE
        ]
        assert bad == [], (
            f"Test images at indices {bad[:10]} have wrong shape "
            f"(expected {EXPECTED_IMAGE_SHAPE})"
        )

    def test_test_labels_not_none(self, test_dataset):
        """Every test label must be non-None."""
        assert all(label is not None for _, label in test_dataset), (
            "Some test labels are None"
        )

    def test_test_labels_in_valid_range(self, test_dataset):
        """Test labels must be integers in [0, N_CLASSES)."""
        bad = [
            int(label) for _, label in test_dataset
            if int(label) < 0 or int(label) >= N_CLASSES
        ]
        assert bad == [], (
            f"Test set contains out-of-range labels: {set(bad)}"
        )


# ---------------------------------------------------------------------------
# Parametrized cross-split tests (train + test in one pass)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dataset_fixture,expected_len", [
    ("train_dataset", N_TRAIN),
    ("test_dataset",  N_TEST),
])
def test_dataset_length(request, dataset_fixture, expected_len):
    """Both splits must have the expected number of samples."""
    dataset = request.getfixturevalue(dataset_fixture)
    assert len(dataset) == expected_len, (
        f"[{dataset_fixture}] Expected {expected_len} samples, got {len(dataset)}"
    )


@pytest.mark.parametrize("dataset_fixture", ["train_dataset", "test_dataset"])
def test_image_shape(request, dataset_fixture):
    """Every image in both splits must have shape [1, 28, 28]."""
    dataset = request.getfixturevalue(dataset_fixture)
    bad = [
        i for i, (img, _) in enumerate(dataset)
        if img.shape != EXPECTED_IMAGE_SHAPE
    ]
    assert bad == [], (
        f"[{dataset_fixture}] Images at indices {bad[:10]} have wrong shape "
        f"(expected {EXPECTED_IMAGE_SHAPE})"
    )


@pytest.mark.parametrize("dataset_fixture", ["train_dataset", "test_dataset"])
def test_labels_in_valid_range(request, dataset_fixture):
    """Every label in both splits must be in [0, N_CLASSES)."""
    dataset = request.getfixturevalue(dataset_fixture)
    bad = [
        int(label) for _, label in dataset
        if int(label) < 0 or int(label) >= N_CLASSES
    ]
    assert bad == [], (
        f"[{dataset_fixture}] Out-of-range labels found: {set(bad)}"
    )


@pytest.mark.parametrize("dataset_fixture", ["train_dataset", "test_dataset"])
def test_all_classes_represented(request, dataset_fixture):
    """Both splits must contain at least one sample for every digit class."""
    dataset = request.getfixturevalue(dataset_fixture)
    present = {int(label) for _, label in dataset}
    missing = set(range(N_CLASSES)) - present
    assert missing == set(), (
        f"[{dataset_fixture}] Missing classes: {missing}"
    )


@pytest.mark.parametrize("dataset_fixture", ["train_dataset", "test_dataset"])
def test_images_are_float_tensors(request, dataset_fixture):
    """Images must be floating-point tensors."""
    dataset = request.getfixturevalue(dataset_fixture)
    non_float = [
        i for i, (img, _) in enumerate(dataset)
        if not img.is_floating_point()
    ]
    assert non_float == [], (
        f"[{dataset_fixture}] Non-float images at indices {non_float[:10]}"
    )


@pytest.mark.parametrize("dataset_fixture", ["train_dataset", "test_dataset"])
def test_images_contain_no_nan(request, dataset_fixture):
    """Images must not contain NaN values."""
    dataset = request.getfixturevalue(dataset_fixture)
    bad = [
        i for i, (img, _) in enumerate(dataset)
        if torch.isnan(img).any()
    ]
    assert bad == [], (
        f"[{dataset_fixture}] NaN values found in images at indices {bad[:10]}"
    )


@pytest.mark.parametrize("dataset_fixture", ["train_dataset", "test_dataset"])
def test_images_contain_no_inf(request, dataset_fixture):
    """Images must not contain infinite values."""
    dataset = request.getfixturevalue(dataset_fixture)
    bad = [
        i for i, (img, _) in enumerate(dataset)
        if torch.isinf(img).any()
    ]
    assert bad == [], (
        f"[{dataset_fixture}] Inf values found in images at indices {bad[:10]}"
    )
