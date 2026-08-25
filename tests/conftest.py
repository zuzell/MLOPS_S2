# -*- coding: utf-8 -*-
"""
Shared pytest fixtures for the test suite.

Data fixtures are session-scoped so the .pth files are loaded only once.
Tests that depend on processed data are skipped automatically when those
files are absent (e.g. in CI before `make data` has been run).
"""

import os
import pytest
import torch

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------
_TEST_ROOT = os.path.dirname(__file__)          # tests/
_PROJECT_ROOT = os.path.dirname(_TEST_ROOT)     # repo root
_PATH_DATA_PROCESSED = os.path.join(_PROJECT_ROOT, "data", "processed")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def processed_data_path():
    """Return the path to the processed data directory."""
    return _PATH_DATA_PROCESSED


@pytest.fixture(scope="session")
def train_dataset(processed_data_path):
    """Load the processed training dataset (session-scoped for speed).

    Skipped automatically when the file does not exist.
    """
    path = os.path.join(processed_data_path, "train.pth")
    if not os.path.exists(path):
        pytest.skip("Processed training data not found - run make_dataset first.")
    return torch.load(path, weights_only=False)


@pytest.fixture(scope="session")
def test_dataset(processed_data_path):
    """Load the processed test dataset (session-scoped for speed).

    Skipped automatically when the file does not exist.
    """
    path = os.path.join(processed_data_path, "test.pth")
    if not os.path.exists(path):
        pytest.skip("Processed test data not found - run make_dataset first.")
    return torch.load(path, weights_only=False)
