# -*- coding: utf-8 -*-
"""
Model tests - verify the architecture, forward-pass behaviour, and
training / inference modes of MyAwesomeModel.

No processed data files are required; all tensors are created synthetically.
"""

import sys
import os

import pytest
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Make sure the project root is on sys.path so we can import model.py
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import MyAwesomeModel  # noqa: E402

# ---------------------------------------------------------------------------
# Constants that match the real model configuration
# ---------------------------------------------------------------------------
HIDDEN_SIZE = 128
OUTPUT_SIZE = 10        # MNIST: 10 digit classes
BATCH_SIZE = 16
IMAGE_SHAPE = (1, 28, 28)  # C x H x W


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def model():
    """Return a freshly initialised MyAwesomeModel."""
    return MyAwesomeModel(hidden_size=HIDDEN_SIZE, output_size=OUTPUT_SIZE)


@pytest.fixture
def batch():
    """Return a synthetic batch of images and integer labels."""
    images = torch.randn(BATCH_SIZE, *IMAGE_SHAPE)
    labels = torch.randint(0, OUTPUT_SIZE, (BATCH_SIZE,))
    return images, labels


# ---------------------------------------------------------------------------
# Architecture tests
# ---------------------------------------------------------------------------

class TestModelArchitecture:
    def test_model_is_nn_module(self, model):
        """MyAwesomeModel must be a subclass of nn.Module."""
        assert isinstance(model, nn.Module)

    def test_model_has_arch_attribute(self, model):
        """Model must expose the convolutional block as `arch`."""
        assert hasattr(model, "arch"), "Model missing 'arch' attribute"
        assert isinstance(model.arch, nn.Sequential)

    def test_model_has_fc1(self, model):
        """Model must have a first fully-connected layer `fc1`."""
        assert hasattr(model, "fc1"), "Model missing 'fc1' attribute"
        assert isinstance(model.fc1, nn.Linear)

    def test_model_has_fc2(self, model):
        """Model must have an output fully-connected layer `fc2`."""
        assert hasattr(model, "fc2"), "Model missing 'fc2' attribute"
        assert isinstance(model.fc2, nn.Linear)

    def test_fc1_output_features(self, model):
        """fc1 must have out_features == HIDDEN_SIZE."""
        assert model.fc1.out_features == HIDDEN_SIZE

    def test_fc2_output_features(self, model):
        """fc2 must have out_features == OUTPUT_SIZE (one logit per class)."""
        assert model.fc2.out_features == OUTPUT_SIZE

    def test_num_classes_attribute(self, model):
        """num_classes attribute must equal OUTPUT_SIZE."""
        assert model.num_classes == OUTPUT_SIZE

    @pytest.mark.parametrize("drop_p", [0.0, 0.3, 0.5])
    def test_model_accepts_custom_dropout(self, drop_p):
        """Model must be constructable with different dropout rates."""
        m = MyAwesomeModel(hidden_size=HIDDEN_SIZE, output_size=OUTPUT_SIZE, drop_p=drop_p)
        assert isinstance(m, nn.Module)

    @pytest.mark.parametrize("hidden,out", [
        (64,  5),
        (128, 10),
        (256, 10),
    ])
    def test_model_accepts_different_sizes(self, hidden, out):
        """Model must be constructable with various hidden/output sizes."""
        m = MyAwesomeModel(hidden_size=hidden, output_size=out)
        assert m.fc1.out_features == hidden
        assert m.fc2.out_features == out
        assert m.num_classes == out


# ---------------------------------------------------------------------------
# Forward-pass tests
# ---------------------------------------------------------------------------

class TestModelForwardPass:
    def test_output_shape(self, model, batch):
        """Forward pass must return shape (BATCH_SIZE, OUTPUT_SIZE)."""
        images, _ = batch
        output = model(images)
        assert output.shape == torch.Size([BATCH_SIZE, OUTPUT_SIZE]), (
            f"Expected output shape {(BATCH_SIZE, OUTPUT_SIZE)}, got {output.shape}"
        )

    def test_output_is_log_probabilities(self, model, batch):
        """Outputs are log-softmax, so exp() of each row must sum to ~1."""
        images, _ = batch
        model.eval()
        with torch.no_grad():
            log_probs = model(images)
        probs_sum = torch.exp(log_probs).sum(dim=1)
        assert torch.allclose(probs_sum, torch.ones(BATCH_SIZE), atol=1e-5), (
            "Softmax probabilities do not sum to 1"
        )

    def test_output_values_are_non_positive(self, model, batch):
        """log-softmax outputs must all be <= 0."""
        images, _ = batch
        model.eval()
        with torch.no_grad():
            log_probs = model(images)
        assert (log_probs <= 0).all(), (
            "log-softmax values should be non-positive"
        )

    def test_single_sample_forward(self, model):
        """Model must handle a batch of size 1 without errors."""
        image = torch.randn(1, *IMAGE_SHAPE)
        output = model(image)
        assert output.shape == torch.Size([1, OUTPUT_SIZE])

    def test_output_contains_no_nan(self, model, batch):
        """Forward pass must not produce NaN values."""
        images, _ = batch
        output = model(images)
        assert not torch.isnan(output).any(), "Output contains NaN values"

    def test_output_contains_no_inf(self, model, batch):
        """Forward pass must not produce infinite values."""
        images, _ = batch
        output = model(images)
        assert not torch.isinf(output).any(), "Output contains infinite values"

    @pytest.mark.parametrize("batch_size", [1, 4, 32])
    def test_output_shape_various_batch_sizes(self, model, batch_size):
        """Forward pass must produce the correct shape for any batch size."""
        images = torch.randn(batch_size, *IMAGE_SHAPE)
        output = model(images)
        assert output.shape == torch.Size([batch_size, OUTPUT_SIZE])


# ---------------------------------------------------------------------------
# Training-behaviour tests
# ---------------------------------------------------------------------------

class TestModelTraining:
    def test_loss_decreases_after_one_step(self, model, batch):
        """A single gradient step should reduce the training loss.

        Dropout is disabled (eval mode) so that forward passes are
        deterministic and the before/after comparison is fair.
        """
        images, labels = batch
        criterion = nn.NLLLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)

        # Evaluate loss before the update (no dropout noise)
        model.eval()
        with torch.no_grad():
            loss_before = criterion(model(images), labels).item()

        # Perform one gradient step
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()

        # Evaluate loss after the update (no dropout noise)
        model.eval()
        with torch.no_grad():
            loss_after = criterion(model(images), labels).item()

        assert loss_after < loss_before, (
            f"Loss did not decrease after one optimisation step "
            f"({loss_before:.4f} -> {loss_after:.4f})"
        )

    def test_parameters_change_after_one_step(self, model, batch):
        """Model parameters must be updated after a backward pass."""
        images, labels = batch
        criterion = nn.NLLLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)

        before = {
            name: param.clone().detach()
            for name, param in model.named_parameters()
        }

        model.train()
        optimizer.zero_grad()
        criterion(model(images), labels).backward()
        optimizer.step()

        changed = any(
            not torch.equal(param.detach(), before[name])
            for name, param in model.named_parameters()
        )
        assert changed, "No model parameters changed after an optimisation step"

    def test_gradients_are_computed(self, model, batch):
        """All trainable parameters must receive gradients after backward()."""
        images, labels = batch
        criterion = nn.NLLLoss()

        model.train()
        loss = criterion(model(images), labels)
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, (
                    f"Parameter '{name}' has no gradient after backward()"
                )

    def test_zero_grad_clears_gradients(self, model, batch):
        """optimizer.zero_grad() must set all parameter gradients to zero."""
        images, labels = batch
        criterion = nn.NLLLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)

        model.train()
        criterion(model(images), labels).backward()
        optimizer.zero_grad()

        for name, param in model.named_parameters():
            if param.grad is not None:
                assert torch.all(param.grad == 0), (
                    f"Gradient of '{name}' was not zeroed"
                )

    def test_eval_mode_disables_dropout(self, model):
        """In eval mode, two identical forward passes must give identical outputs."""
        image = torch.randn(1, *IMAGE_SHAPE)
        model.eval()
        with torch.no_grad():
            out1 = model(image)
            out2 = model(image)
        assert torch.equal(out1, out2), (
            "Outputs differ between identical eval-mode forward passes "
            "(dropout may still be active)"
        )

    def test_train_mode_flag(self, model):
        """model.training flag must reflect the current mode correctly."""
        model.eval()
        assert not model.training, "model.training should be False after model.eval()"
        model.train()
        assert model.training, "model.training should be True after model.train()"

    def test_loss_decreases_over_multiple_steps(self):
        """Loss must decrease over several gradient steps with lr=1e-3.

        Running multiple steps (instead of one) gives a robust check that
        is not sensitive to randomness in dropout or weight initialisation.
        """
        torch.manual_seed(42)
        m = MyAwesomeModel(hidden_size=HIDDEN_SIZE, output_size=OUTPUT_SIZE)
        images = torch.randn(BATCH_SIZE, *IMAGE_SHAPE)
        labels = torch.randint(0, OUTPUT_SIZE, (BATCH_SIZE,))
        criterion = nn.NLLLoss()
        optimizer = torch.optim.SGD(m.parameters(), lr=1e-3)

        # Baseline loss with dropout off for a fair comparison
        m.eval()
        with torch.no_grad():
            loss_before = criterion(m(images), labels).item()

        # Several gradient steps
        m.train()
        for _ in range(10):
            optimizer.zero_grad()
            criterion(m(images), labels).backward()
            optimizer.step()

        m.eval()
        with torch.no_grad():
            loss_after = criterion(m(images), labels).item()

        assert loss_after < loss_before, (
            f"Loss did not decrease over 10 steps "
            f"({loss_before:.4f} -> {loss_after:.4f})"
        )
