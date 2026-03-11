import numpy as np
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Assignment 1: two nonconvex decision regions
# ---------------------------------------------------------------------------
# The two regions are reconstructed from the known anchor points provided in
# the assignment problem statement.  Because the original figure is not
# available, we use a Voronoi-based nearest-anchor rule:
#
#   A point p is assigned to C1 if its Euclidean distance to the nearest C1
#   anchor is smaller than its distance to the nearest C2 anchor, and to C2
#   otherwise.
#
# Properties of this approach
# ──────────────────────────
# • Every anchor point is trivially correctly classified (distance-to-self = 0).
# • The implicit decision boundary is the Voronoi bisector between the two
#   anchor sets — a smooth, piecewise-linear boundary in the plane that
#   creates genuinely nonconvex, interleaved regions as required.
# • The method is fully explainable: the boundary is defined by which class
#   has the closest "representative" point.
#
# Axis span: x1 ∈ [−2, 2],  x2 ∈ [−3, 2]
# ---------------------------------------------------------------------------

# Anchor points that are definitely inside C1 (the interior region)
C1_ANCHORS = np.array([
    [ 0.0, -2.0],   # lower-center spine of C1
    [-1.0, -1.5],   # lower-left arm
    [ 0.0, -1.0],   # center
    [ 0.5, -1.5],   # lower-right arm
    [ 0.5, -0.5],   # right-center
    [-2.0,  0.0],   # far-left extension
    [-1.5,  1.0],   # upper-left
    [ 0.0,  1.0],   # upper-center
    [ 0.0,  2.0],   # top of the region
], dtype=np.float64)

# Anchor points that are definitely inside C2 (the complementary region).
# Note: several C2 anchors (e.g. (−0.5, 0), (−0.5, −0.5), (0, 0.5)) lie
# *inside* C1's bounding box — this is what makes the two classes nonconvex
# and linearly non-separable.
C2_ANCHORS = np.array([
    [ 0.0, -3.0],   # bottom-center (below C1)
    [ 0.0, -2.5],   # lower-center, just below C1 spine
    [ 1.0, -2.5],   # lower-right corner
    [ 1.5, -2.0],   # right edge, lower half
    [ 2.0, -1.0],   # far-right
    [-0.5,  0.0],   # inner-left intrusion between C1 arms
    [-0.5, -0.5],   # inner-left-lower intrusion
    [ 0.0,  0.5],   # inner-upper intrusion between C1 upper anchors
], dtype=np.float64)


def _voronoi_labels(pts: np.ndarray) -> np.ndarray:
    """
    Assign label 1 (C1) or 0 (C2) to each row of pts via nearest-anchor rule.
    pts: (N, 2) float array of candidate coordinates.
    Returns: (N,) float32 label array.
    """
    d_c1 = cdist(pts, C1_ANCHORS).min(axis=1)   # dist to nearest C1 anchor
    d_c2 = cdist(pts, C2_ANCHORS).min(axis=1)   # dist to nearest C2 anchor
    return (d_c1 < d_c2).astype(np.float32)      # 1 if closer to C1


def assignment1_regions(n_per_class: int = 5000, seed: int = 0):
    """
    Generate a balanced labeled dataset sampled from the two reconstructed
    nonconvex regions of the assignment figure.

    Strategy
    ────────
    1. Draw a large pool of uniformly random candidate points from the
       axis-range bounding box x1 ∈ [−2, 2], x2 ∈ [−3, 2].
    2. Label each candidate via the Voronoi nearest-anchor rule (see module
       docstring above).
    3. Rejection-sample exactly n_per_class points from each class.

    Returns
    ───────
    x : (2*n_per_class, 2) float32  — raw (unscaled) 2-D coordinates
    y : (2*n_per_class,)  float32  — labels: C1 = 1, C2 = 0
    """
    rng = np.random.default_rng(seed)

    # Oversample: generate many candidates to ensure enough fall in each class.
    # With ~50/50 split and 30× oversampling, P(failure) is negligible.
    n_candidates = max(n_per_class * 30, 300_000)
    x1_cand = rng.uniform(-2.0, 2.0, n_candidates)
    x2_cand = rng.uniform(-3.0, 2.0, n_candidates)
    pts = np.column_stack([x1_cand, x2_cand])          # (N, 2)

    labels = _voronoi_labels(pts)

    idx_c1 = np.where(labels == 1)[0]
    idx_c2 = np.where(labels == 0)[0]

    # Subsample n_per_class from each class (no replacement if possible)
    sel_c1 = rng.choice(idx_c1, n_per_class,
                        replace=(len(idx_c1) < n_per_class))
    sel_c2 = rng.choice(idx_c2, n_per_class,
                        replace=(len(idx_c2) < n_per_class))

    x = np.vstack([pts[sel_c1], pts[sel_c2]]).astype(np.float32)
    y = np.hstack([
        np.ones(n_per_class,  dtype=np.float32),   # C1 → 1
        np.zeros(n_per_class, dtype=np.float32),   # C2 → 0
    ])

    # Shuffle so the two classes are interleaved
    perm = rng.permutation(len(x))
    return x[perm], y[perm]


# ---------------------------------------------------------------------------
# Legacy two-spiral generator (kept for reference; no longer used by pipeline)
# ---------------------------------------------------------------------------

def nonconvex_reg(n_per_class=5000, turns=2.5, noise=0.25, seed=0):
    """Original two-spiral synthetic dataset (superseded by assignment1_regions)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.2, turns * 2 * np.pi, n_per_class)
    r = 0.3 * t
    x1 = r * np.cos(t) + rng.normal(0, noise, size=n_per_class)
    y1 = r * np.sin(t) + rng.normal(0, noise, size=n_per_class)
    x2 = r * np.cos(t + np.pi) + rng.normal(0, noise, size=n_per_class)
    y2 = r * np.sin(t + np.pi) + rng.normal(0, noise, size=n_per_class)
    C1 = np.column_stack([x1, y1]).astype(np.float32)
    C2 = np.column_stack([x2, y2]).astype(np.float32)
    x = np.vstack([C1, C2]).astype(np.float32)
    y = np.hstack([np.ones(n_per_class, dtype=np.float32),
                   np.zeros(n_per_class, dtype=np.float32)])
    idx = rng.permutation(len(x))
    return x[idx], y[idx]


# ---------------------------------------------------------------------------
# Train / eval / test split  (unchanged — pipeline compatibility kept)
# ---------------------------------------------------------------------------

def split_train_eval_test(x, y, train=0.40, eval=0.30, test=0.30, seed=1):
    """
    Splits X, y into train / val / test with stratification.
    Standardizes features using TRAIN statistics only.

    Returns
    ───────
    (x_train, y_train), (x_eval, y_eval), (x_test, y_test), scaler
    """
    assert abs(train + eval + test - 1.0) < 1e-6

    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=(1.0 - train), random_state=seed, stratify=y
    )

    eval_ratio_of_temp = eval / (eval + test)
    x_eval, x_test, y_eval, y_test = train_test_split(
        x_temp, y_temp,
        test_size=(1.0 - eval_ratio_of_temp),
        random_state=seed,
        stratify=y_temp,
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_eval  = scaler.transform(x_eval).astype(np.float32)
    x_test  = scaler.transform(x_test).astype(np.float32)

    return (x_train, y_train), (x_eval, y_eval), (x_test, y_test), scaler


# ---------------------------------------------------------------------------
# Script entry-point: generate data, visualise, and save to dataset.npz
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from plots import plot_dataset_regions

    # Generate the assignment regions dataset
    x, y = assignment1_regions(n_per_class=8000, seed=0)

    # Split and standardise
    (x_train, y_train), (x_eval, y_eval), (x_test, y_test), scaler = \
        split_train_eval_test(x, y, train=0.40, eval=0.30, test=0.30, seed=1)

    # Visualise the raw (unscaled) dataset so the regions can be inspected
    plot_dataset_regions(x, y)

    # Print split summary
    print("Train:", x_train.shape, y_train.shape, "  C1%:", y_train.mean())
    print("Eval :", x_eval.shape,  y_eval.shape,  "  C1%:", y_eval.mean())
    print("Test :", x_test.shape,  y_test.shape,  "  C1%:", y_test.mean())

    # Save everything needed by the training pipeline.
    # scaler_mean / scaler_scale are stored so that the decision-boundary
    # plot can reconstruct the normalisation in the original coordinate space.
    np.savez(
        "dataset.npz",
        x_raw=x,             y=y,
        x_train=x_train,     y_train=y_train,
        x_eval=x_eval,       y_eval=y_eval,
        x_test=x_test,       y_test=y_test,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
    )
    print("Saved to dataset.npz")
