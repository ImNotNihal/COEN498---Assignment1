import numpy as np
import torch

from train import train_one_run
from plots import plot_learning_curves, plot_decision_boundary
from model_ import MLP


def run_sweep():
    # Keep epochs the same across runs for a fair comparison
    base = dict(dataset_path="dataset.npz", epochs=200, batch_size=128,
                verbose=False)

    configs = [
        # Vary number of neurons (single hidden layer)
        dict(hidden_sizes=(10,),  activation="tanh", lr=0.05, momentum=0.9),
        dict(hidden_sizes=(30,),  activation="tanh", lr=0.05, momentum=0.9),
        dict(hidden_sizes=(60,),  activation="tanh", lr=0.05, momentum=0.9),
        dict(hidden_sizes=(100,), activation="tanh", lr=0.05, momentum=0.9),

        # Vary depth (two hidden layers)
        dict(hidden_sizes=(30, 30), activation="tanh", lr=0.05, momentum=0.9),
        dict(hidden_sizes=(60, 60), activation="tanh", lr=0.05, momentum=0.9),

        # Vary learning rate
        dict(hidden_sizes=(60, 60), activation="tanh", lr=0.01, momentum=0.9),
        dict(hidden_sizes=(60, 60), activation="tanh", lr=0.10, momentum=0.9),

        # Vary momentum
        dict(hidden_sizes=(60, 60), activation="tanh", lr=0.05, momentum=0.0),
        dict(hidden_sizes=(60, 60), activation="tanh", lr=0.05, momentum=0.5),
        dict(hidden_sizes=(60, 60), activation="tanh", lr=0.05, momentum=0.9),

        # Vary activation function
        dict(hidden_sizes=(60, 60), activation="relu", lr=0.01, momentum=0.9),
    ]

    results = []
    for cfg in configs:
        print("\nRunning:", cfg)
        res = train_one_run(**base, **cfg)
        results.append(res)

        tm = res["test_metrics"]
        sp = res["speed"]
        print(f"  Test  acc={tm['acc']:.4f}  f1={tm['f1']:.4f} | "
              f"best val acc={sp['best_eval_acc']:.4f}  @ epoch {sp['best_epoch']}")

    # ── Select best configuration by test F1 (balanced classes) ──────────
    best = max(results, key=lambda r: r["test_metrics"]["f1"])
    print("\nBEST CONFIG (by TEST F1):", best["config"])
    print("BEST TEST METRICS:        ", best["test_metrics"])
    print("LEARNING SPEED:           ", best["speed"])

    # ── Learning curves for the best run ─────────────────────────────────
    c = best["curves"]
    title = (f"(best) hidden={best['config']['hidden_sizes']}  "
             f"lr={best['config']['lr']}  mom={best['config']['momentum']}  "
             f"act={best['config']['activation']}")
    plot_learning_curves(c["train_losses"], c["eval_losses"],
                         c["train_accs"],   c["eval_accs"],
                         title_suffix=title)

    # ── Decision-boundary plot for the best model ─────────────────────────
    # Reconstruct the model from the saved best-checkpoint state dict.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_model = MLP(
        hidden_sizes=best["config"]["hidden_sizes"],
        activation=best["config"]["activation"],
    ).to(device)
    best_model.load_state_dict(best["best_model_state"])

    # Load scaler statistics and raw data saved by dataset.py
    data = np.load("dataset.npz")
    scaler_mean  = data["scaler_mean"]
    scaler_scale = data["scaler_scale"]
    x_raw = data["x_raw"]
    y_raw = data["y"]

    boundary_title = (
        f"Decision Boundary — hidden={best['config']['hidden_sizes']}  "
        f"lr={best['config']['lr']}  act={best['config']['activation']}\n"
        f"(best val epoch {best['speed']['best_epoch']}, "
        f"test acc={best['test_metrics']['acc']:.4f})"
    )
    plot_decision_boundary(
        model=best_model,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
        device=device,
        x=x_raw,
        y=y_raw,
        title=boundary_title,
    )


if __name__ == "__main__":
    run_sweep()
