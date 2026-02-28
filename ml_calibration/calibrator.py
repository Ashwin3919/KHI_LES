"""CsNNRegressor — neural network for Smagorinsky Cs calibration.

Architecture: MLP with ReLU activations and skip connection from input to
output (residual shortcut).  Trained to minimise MSE of predicted Cs
against the optimal Cs (lowest RMSE to high-res reference at each time t).

Mathematical justification
--------------------------
The goal is to find Cs*(t) such that

    Cs*(t) = argmin_{Cs} RMSE(E_{LES}(Cs, t), E_{ref}(t))

where E is the enstrophy (or KE).  The NN approximates this mapping from
[t, Nx, error_target] → Cs* empirically from the sweep data.

Usage::

    from ml_calib.dataset import CalibrationDataset
    from ml_calib.calibrator import CsNNRegressor, Trainer

    dataset = CalibrationDataset(["runs/0d/sweep.csv"])
    regressor = CsNNRegressor(n_in=dataset.n_features, hidden_dims=[64, 64])
    trainer = Trainer(regressor, dataset)
    history = trainer.train(epochs=300, lr=1e-3)
    cs_pred = regressor.predict([[0.5, 0.12, 128]])  # [t, Cs_guess, Nx]
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from ml_calib.dataset import CalibrationDataset


class CsNNRegressor(nn.Module):
    """MLP regressor that predicts optimal Smagorinsky Cs.

    Architecture::

        input  → Linear(n_in, h0) → ReLU
               → [Linear(h_i, h_{i+1}) → LayerNorm → ReLU] × n_hidden
               → Linear(h_last, 1)  (+) residual projection from input
               → output (Cs_pred, normalised)

    Args:
        n_in:        Number of input features.
        hidden_dims: List of hidden layer widths.
    """

    def __init__(
        self,
        n_in: int = 3,
        hidden_dims: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        hidden_dims = hidden_dims or [64, 64, 32]
        dims = [n_in] + hidden_dims

        layers = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(d_in, d_out), nn.LayerNorm(d_out), nn.ReLU()]
        layers.append(nn.Linear(dims[-1], 1))
        self.mlp = nn.Sequential(*layers)

        # Residual shortcut: project input to output dim
        self.skip = nn.Linear(n_in, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Normalised feature tensor, shape (batch, n_in).

        Returns:
            Predicted normalised Cs, shape (batch, 1).
        """
        return self.mlp(x) + self.skip(x)

    def predict(self, X: np.ndarray | list) -> np.ndarray:
        """Inference without gradient computation.

        Args:
            X: Feature array, shape (n_samples, n_features).

        Returns:
            Raw (normalised) predictions as numpy array shape (n_samples,).
        """
        self.eval()
        with torch.no_grad():
            t = torch.tensor(np.array(X, dtype=np.float32))
            return self.forward(t).squeeze(-1).numpy()


class Trainer:
    """Training loop for CsNNRegressor with 60/20/20 train/val/test split.

    The test set is held out completely — it is only used after training
    via ``evaluate_test()`` to obtain an unbiased generalisation estimate.

    Args:
        model:      CsNNRegressor instance.
        dataset:    CalibrationDataset.
        batch_size: Mini-batch size.
        val_frac:   Fraction of data for validation (used for early stopping).
        test_frac:  Fraction of data held out for unbiased evaluation.
        seed:       Random seed for reproducibility.
    """

    def __init__(
        self,
        model: CsNNRegressor,
        dataset: CalibrationDataset,
        batch_size: int = 64,
        val_frac: float = 0.2,
        test_frac: float = 0.2,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.dataset = dataset
        self.batch_size = batch_size

        n_total = len(dataset)
        n_test  = max(1, int(n_total * test_frac))
        n_val   = max(1, int(n_total * val_frac))
        n_train = max(1, n_total - n_val - n_test)
        gen = torch.Generator().manual_seed(seed)
        self.train_ds, self.val_ds, self.test_ds = random_split(
            dataset, [n_train, n_val, n_test], generator=gen
        )

    def train(
        self,
        epochs: int = 300,
        lr: float = 1.0e-3,
        weight_decay: float = 1.0e-4,
        patience: int = 30,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """Train the model with early stopping on validation loss.

        Args:
            epochs:       Maximum training epochs.
            lr:           Learning rate.
            weight_decay: L2 regularisation.
            patience:     Early stopping patience (epochs with no improvement).
            verbose:      Print progress every 50 epochs.

        Returns:
            Dict with 'train_loss' and 'val_loss' lists.
        """
        loader_tr = DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True)
        loader_va = DataLoader(self.val_ds,   batch_size=self.batch_size, shuffle=False)
        optimiser = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.MSELoss()
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
        best_val = float("inf")
        best_state = None
        patience_count = 0

        for epoch in range(1, epochs + 1):
            # ---- Train ----
            self.model.train()
            t_losses = []
            for X_b, y_b in loader_tr:
                optimiser.zero_grad()
                pred = self.model(X_b).squeeze(-1)
                loss = criterion(pred, y_b)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimiser.step()
                t_losses.append(loss.item())
            train_loss = float(np.mean(t_losses))

            # ---- Validate ----
            self.model.eval()
            v_losses = []
            with torch.no_grad():
                for X_b, y_b in loader_va:
                    pred = self.model(X_b).squeeze(-1)
                    v_losses.append(criterion(pred, y_b).item())
            val_loss = float(np.mean(v_losses))

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            scheduler.step()

            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1

            if verbose and epoch % 50 == 0:
                print(f"Epoch {epoch:4d}/{epochs} | train={train_loss:.5f} | val={val_loss:.5f}")

            if patience_count >= patience:
                if verbose:
                    print(f"Early stop at epoch {epoch}.")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return history

    def save(self, path: str) -> None:
        """Save the model's state dict to *path*."""
        torch.save(self.model.state_dict(), path)
        print(f"[Trainer] Model saved: {path}")

    def load(self, path: str) -> None:
        """Load model weights from *path*."""
        self.model.load_state_dict(torch.load(path, map_location="cpu"))

    def evaluate_test(self) -> Dict[str, float]:
        """Evaluate the trained model on the held-out test set.

        This must be called **after** training is complete.  The test set
        was never used during training or early stopping, so this gives an
        unbiased estimate of generalisation performance.

        Returns:
            Dict with 'test_mse' (mean squared error on normalised target)
            and 'test_rmse' (root mean squared error).
        """
        loader = DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False)
        criterion = nn.MSELoss()
        self.model.eval()
        losses: List[float] = []
        with torch.no_grad():
            for X_b, y_b in loader:
                pred = self.model(X_b).squeeze(-1)
                losses.append(criterion(pred, y_b).item())
        test_mse = float(np.mean(losses))
        return {"test_mse": test_mse, "test_rmse": float(test_mse ** 0.5)}
