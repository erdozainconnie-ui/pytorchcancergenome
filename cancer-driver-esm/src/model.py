"""The supervised head: a small MLP over cached ESM embeddings.

Written to be readable rather than clever. Everything up to now used PyTorch
for inference only - forward passes under torch.no_grad(). This is the first
place the project actually TRAINS something, so the mechanics are spelled out.

The five lines that matter, and the reason for each:

    model.train()            dropout active, so the net cannot lean on any one unit
    optimizer.zero_grad()    gradients ACCUMULATE by default; clear last step's
    loss.backward()          walk the graph backwards, fill .grad on every parameter
    optimizer.step()         nudge each parameter down its gradient
    model.eval()             dropout off, for deterministic predictions

Forget zero_grad() and you silently sum gradients across batches, which does not
crash - it just trains badly. It is the most common PyTorch bug there is.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class VariantDataset(Dataset):
    """Wraps a feature matrix and labels as tensors.

    A Dataset needs two methods: __len__ and __getitem__. DataLoader handles
    batching, shuffling and collation on top of that.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


class MLP(nn.Module):
    """Two hidden layers over the embedding. Deliberately small.

    The embedding already encodes the residue's context; the head only has to
    read a decision boundary off it. A larger net on 2,090 positives would
    overfit, and the linear probe baseline shows most of the signal is linear
    anyway.

    Outputs a raw LOGIT, not a probability - BCEWithLogitsLoss expects logits
    and is numerically safer than sigmoid followed by BCELoss.
    """

    def __init__(self, in_dim: int, hidden: tuple[int, ...] = (256, 64),
                 dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device, batch_size: int = 2048):
    """Inference. eval() turns dropout off; no_grad skips the autograd graph."""
    model.eval()
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(
            np.ascontiguousarray(X[i:i + batch_size], dtype=np.float32)).to(device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def train_fold(X_tr, y_tr, X_val, y_val, device, *,
               hidden=(256, 64), dropout=0.3, lr=1e-3, weight_decay=1e-4,
               epochs=60, batch_size=256, patience=8, verbose=False):
    """Train one fold with early stopping on validation AUPRC.

    Early stopping watches AUPRC rather than loss because the classes are ~1:10
    and loss can improve while ranking gets worse.
    """
    from sklearn.metrics import average_precision_score

    model = MLP(X_tr.shape[1], hidden=hidden, dropout=dropout).to(device)

    # pos_weight tells the loss to count each positive as if it were ~10
    # examples, so the gradient is not dominated by the majority class.
    n_pos = max(float(y_tr.sum()), 1.0)
    pos_weight = torch.tensor([(len(y_tr) - n_pos) / n_pos], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=weight_decay)

    loader = DataLoader(VariantDataset(X_tr, y_tr), batch_size=batch_size,
                        shuffle=True, drop_last=False)

    best_score, best_state, best_epoch, stale = -np.inf, None, 0, 0

    for epoch in range(1, epochs + 1):
        model.train()                       # dropout ON
        running = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()           # clear last step's gradients
            logits = model(xb)              # forward
            loss = criterion(logits, yb)
            loss.backward()                 # backward: fill .grad
            optimizer.step()                # update parameters
            running += loss.item() * len(yb)

        val_pred = predict(model, X_val, device)
        score = (average_precision_score(y_val, val_pred)
                 if len(np.unique(y_val)) > 1 else 0.0)

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"      epoch {epoch:>3}  loss {running / len(y_tr):.4f}  "
                  f"val AUPRC {score:.4f}")

        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)   # roll back to the best epoch
    return model, best_score, best_epoch
