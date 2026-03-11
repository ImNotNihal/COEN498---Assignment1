import numpy as np
import torch
import matplotlib.pyplot as plt


def plot_learning_curves(train_losses, eval_losses, train_accs, eval_accs,
                         title_suffix=""):
    """Plot loss and accuracy learning curves for a single training run."""
    plt.figure()
    plt.plot(train_losses, label="train loss")
    plt.plot(eval_losses,  label="eval loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Learning Curve: Loss {title_suffix}")
    plt.legend()
    plt.show()

    plt.figure()
    plt.plot(train_accs, label="train accuracy")
    plt.plot(eval_accs,  label="eval accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Learning Curve: Accuracy {title_suffix}")
    plt.legend()
    plt.show()


def plot_dataset_regions(x, y, title="Assignment 1: Reconstructed Decision Regions"):
    """
    Scatter-plot of the raw (unscaled) 2-D dataset coloured by class label.

    The plot gives a visual inspection of how faithfully the two nonconvex
    decision regions have been reconstructed from the anchor points:
      C1 (label = 1) → blue dots
      C2 (label = 0) → orange dots

    Also overlays the C1 and C2 anchor points as large markers so that the
    relationship between the anchors and the sampled regions is obvious.
    """
    from dataset import C1_ANCHORS, C2_ANCHORS   # avoid circular import at module level

    idx_c1 = y == 1
    idx_c2 = y == 0

    fig, ax = plt.subplots(figsize=(7, 8))

    ax.scatter(x[idx_c1, 0], x[idx_c1, 1],
               c='steelblue', s=3, alpha=0.35, label='C1 (label=1)')
    ax.scatter(x[idx_c2, 0], x[idx_c2, 1],
               c='darkorange', s=3, alpha=0.35, label='C2 (label=0)')

    # Overlay anchor points used to define the regions
    ax.scatter(C1_ANCHORS[:, 0], C1_ANCHORS[:, 1],
               c='blue', s=120, marker='*', zorder=5,
               edgecolors='white', linewidths=0.5,
               label='C1 anchors')
    ax.scatter(C2_ANCHORS[:, 0], C2_ANCHORS[:, 1],
               c='red', s=120, marker='*', zorder=5,
               edgecolors='white', linewidths=0.5,
               label='C2 anchors')

    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    ax.set_title(title)
    ax.legend(markerscale=3, loc='upper right')
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plt.show()


def plot_decision_boundary(model, scaler_mean, scaler_scale, device,
                           x=None, y=None,
                           x1_lim=(-2.5, 2.5), x2_lim=(-3.5, 2.5),
                           resolution=300,
                           title="Learned Decision Boundary"):
    """
    Plot the model's learned decision boundary in the original (unscaled)
    input coordinate space.

    How it works
    ────────────
    1. Build a dense grid of (x1, x2) points covering the original axis range.
    2. Apply the same StandardScaler normalisation used during training
       (provided via scaler_mean / scaler_scale arrays).
    3. Run the model on the normalised grid to obtain predicted probabilities.
    4. Draw a filled contour map (colour = P(C1)) and a solid contour line at
       the decision threshold P(C1) = 0.5.
    5. Optionally overlay the raw data points for context.

    Parameters
    ──────────
    model        : trained MLP (in eval-compatible state)
    scaler_mean  : (2,) array — StandardScaler.mean_  from training data
    scaler_scale : (2,) array — StandardScaler.scale_ from training data
    device       : torch.device
    x            : (N, 2) float32 raw data to overlay (optional)
    y            : (N,)   float32 labels to colour the overlay (optional)
    x1_lim       : tuple, x-axis display limits in original space
    x2_lim       : tuple, y-axis display limits in original space
    resolution   : number of grid points per axis (higher = sharper boundary)
    title        : plot title string
    """
    # --- Build grid in original (unscaled) space --------------------------
    g1 = np.linspace(x1_lim[0], x1_lim[1], resolution)
    g2 = np.linspace(x2_lim[0], x2_lim[1], resolution)
    xx1, xx2 = np.meshgrid(g1, g2)
    grid_raw = np.column_stack([xx1.ravel(), xx2.ravel()]).astype(np.float32)

    # --- Apply scaler (mirrors StandardScaler.transform) ------------------
    grid_scaled = (grid_raw - scaler_mean) / scaler_scale

    # --- Model inference on the grid --------------------------------------
    model.eval()
    with torch.no_grad():
        xt = torch.tensor(grid_scaled, dtype=torch.float32).to(device)
        probs = torch.sigmoid(model(xt)).cpu().numpy()

    probs = probs.reshape(xx1.shape)

    # --- Plot ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 8))

    cf = ax.contourf(xx1, xx2, probs, levels=50, cmap='RdBu_r', alpha=0.75,
                     vmin=0.0, vmax=1.0)
    fig.colorbar(cf, ax=ax, label='P(C1 | x)')

    # Decision boundary contour at threshold 0.5
    ax.contour(xx1, xx2, probs, levels=[0.5],
               colors='black', linewidths=2.0)

    # Overlay raw data points if provided
    if x is not None and y is not None:
        idx_c1 = y == 1
        idx_c2 = y == 0
        ax.scatter(x[idx_c1, 0], x[idx_c1, 1],
                   c='steelblue', s=4, alpha=0.25, label='C1')
        ax.scatter(x[idx_c2, 0], x[idx_c2, 1],
                   c='darkorange', s=4, alpha=0.25, label='C2')
        ax.legend(markerscale=4, loc='upper right')

    ax.set_xlim(x1_lim)
    ax.set_ylim(x2_lim)
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    ax.set_title(title)
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plt.show()
