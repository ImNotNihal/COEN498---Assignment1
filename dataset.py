import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def nonconvex_reg(n_per_class=5000, turns=2.5, noise=0.25, seed=0):
    """
    Returns:
      x: (2*n_per_class, 2) float32
      y: (2*n_per_class,)  float32  where C1=1, C2=0
    """
    rng = np.random.default_rng(seed)

    # parameter along spiral
    t = np.linspace(0.2, turns * 2*np.pi, n_per_class)  # start at 0.2 to avoid exact origin ambiguity
    r = 0.3 * t

    # Spiral for C1
    x1 = r * np.cos(t) + rng.normal(0, noise, size=n_per_class)
    y1 = r * np.sin(t) + rng.normal(0, noise, size=n_per_class)

    # Spiral for C2 (rotated by pi)
    x2 = r * np.cos(t + np.pi) + rng.normal(0, noise, size=n_per_class)
    y2 = r * np.sin(t + np.pi) + rng.normal(0, noise, size=n_per_class)

    C1 = np.column_stack([x1, y1]).astype(np.float32)
    C2 = np.column_stack([x2, y2]).astype(np.float32)

    x = np.vstack([C1, C2]).astype(np.float32)
    y = np.hstack([
        np.ones(n_per_class, dtype=np.float32),   # C1 -> 1
        np.zeros(n_per_class, dtype=np.float32)   # C2 -> 0
    ])

    # shuffle (mix classes)
    idx = rng.permutation(len(x))
    x, y = x[idx], y[idx]

    return x, y

def split_train_eval_test(x, y, train=0.40, eval=0.30, test=0.30, seed=1):
    """
    Splits X,y into train/val/test with stratification
    Also standardizes features using TRAIN statistics only.
    """
    assert abs(train + eval + test - 1.0) < 1e-6

    # first split train vs temp
    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=(1.0 - train), random_state=seed, stratify=y
    )

    # split temp into eval and test
    eval_ratio_of_temp = eval / (eval + test)
    x_eval, x_test, y_eval, y_test = train_test_split(
        x_temp, y_temp, test_size=(1.0 - eval_ratio_of_temp), random_state=seed, stratify=y_temp
    )

    # normalize (fit ONLY on train)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_eval   = scaler.transform(x_eval).astype(np.float32)
    x_test  = scaler.transform(x_test).astype(np.float32)

    return (x_train, y_train), (x_eval, y_eval), (x_test, y_test), scaler

if __name__ == "__main__":
    # generate data
    x, y = nonconvex_reg(n_per_class=8000, turns=2.5, noise=0.25, seed=0)

    # split
    (x_train, y_train), (x_eval, y_eval), (x_test, y_test), scaler = split_train_eval_test(
        x, y, train=0.40, eval=0.30, test=0.30, seed=1
    )

    plt.figure()
    plt.scatter(x[:, 0], x[:, 1], c=y, s=2)
    plt.title("Dataset (C1=1, C2=0)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.show()

    print("Train:", x_train.shape, y_train.shape, "C1%:", y_train.mean())
    print("Eval  :", x_eval.shape, y_eval.shape, "C1%:", y_eval.mean())
    print("Test :", x_test.shape, y_test.shape, "C1%:", y_test.mean())

    np.savez("dataset.npz",
             x_raw=x, y=y,
             x_train=x_train, y_train=y_train,
             x_eval=x_eval, y_eval=y_eval,
             x_test=x_test, y_test=y_test)
    print("Saved to dataset.npz")

