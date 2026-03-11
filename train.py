import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model_ import MLP
from metrics import binary_metrics_from_logits


@torch.no_grad()
def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)

        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()

        total_loss += loss.item() * xb.size(0)
        correct += (preds == yb).sum().item()
        n += xb.size(0)

    return total_loss / n, correct / n


@torch.no_grad()
def evaluate_full(model, x, y, device):
    model.eval()
    xt = torch.tensor(x, dtype=torch.float32).to(device)
    yt = torch.tensor(y, dtype=torch.float32).to(device)
    logits = model(xt)
    return binary_metrics_from_logits(logits, yt)


def train_one_run(
    dataset_path="dataset.npz",
    hidden_sizes=(30,),
    activation="tanh",
    lr=0.05,
    momentum=0.9,
    epochs=200,
    batch_size=128,
    verbose=True,
):
    data = np.load(dataset_path)
    x_train = data["x_train"].astype(np.float32)
    y_train = data["y_train"].astype(np.float32)
    x_eval  = data["x_eval"].astype(np.float32)
    y_eval  = data["y_eval"].astype(np.float32)
    x_test  = data["x_test"].astype(np.float32)
    y_test  = data["y_test"].astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(
        TensorDataset(torch.tensor(x_train), torch.tensor(y_train)),
        batch_size=batch_size, shuffle=True
    )
    eval_loader = DataLoader(
        TensorDataset(torch.tensor(x_eval), torch.tensor(y_eval)),
        batch_size=batch_size, shuffle=False
    )

    model = MLP(hidden_sizes=hidden_sizes, activation=activation).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    train_losses, eval_losses = [], []
    train_accs, eval_accs = [], []

    best_eval_acc = -1.0
    best_epoch    = -1
    # Deep-copy the model weights whenever validation accuracy improves.
    # At the end of training the best checkpoint is restored before computing
    # test metrics, so reported test performance corresponds to the best
    # validation epoch rather than the final (potentially over-fitted) epoch.
    best_model_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, n = 0.0, 0, 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()

            total_loss += loss.item() * xb.size(0)
            correct += (preds == yb).sum().item()
            n += xb.size(0)

        train_loss = total_loss / n
        train_acc  = correct / n
        eval_loss, eval_acc = eval_one_epoch(model, eval_loader, criterion, device)

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        eval_losses.append(eval_loss)
        eval_accs.append(eval_acc)

        # ── Best-model checkpointing ──────────────────────────────────────
        # Save an in-memory copy of weights whenever val accuracy improves.
        if eval_acc > best_eval_acc:
            best_eval_acc  = eval_acc
            best_epoch     = epoch
            best_model_state = copy.deepcopy(model.state_dict())

        if verbose and (epoch == 1 or epoch % 20 == 0):
            print(f"Epoch {epoch:3d}/{epochs} | "
                  f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
                  f"eval loss {eval_loss:.4f} acc {eval_acc:.4f}")

    # ── Restore best checkpoint before computing final metrics ────────────
    # This ensures eval_metrics and test_metrics reflect the best-validation
    # model rather than the weights at the last training epoch.
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    eval_metrics = evaluate_full(model, x_eval, y_eval, device)
    test_metrics = evaluate_full(model, x_test, y_test, device)

    return {
        "config": {
            "hidden_sizes": hidden_sizes,
            "activation":   activation,
            "lr":           lr,
            "momentum":     momentum,
            "epochs":       epochs,
            "batch_size":   batch_size,
        },
        "curves": {
            "train_losses": train_losses,
            "eval_losses":  eval_losses,
            "train_accs":   train_accs,
            "eval_accs":    eval_accs,
        },
        "speed": {
            "best_eval_acc": best_eval_acc,
            "best_epoch":    best_epoch,
        },
        "eval_metrics":    eval_metrics,
        "test_metrics":    test_metrics,
        # The full state dict of the best (highest val-acc) model is returned
        # so that callers (e.g. experiments.py) can reconstruct it for
        # downstream analysis such as decision-boundary visualisation.
        "best_model_state": best_model_state,
    }
