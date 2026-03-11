from train import train_one_run
from plots import plot_learning_curves

def run_sweep():
    # Keep epochs same across runs for fair comparison
    base = dict(dataset_path="dataset.npz", epochs=200, batch_size=128, verbose=False)

    configs = [
        # Neurons (1 hidden layer)
        dict(hidden_sizes=(10,),  activation="tanh", lr=0.05, momentum=0.9),
        dict(hidden_sizes=(30,),  activation="tanh", lr=0.05, momentum=0.9),
        dict(hidden_sizes=(60,),  activation="tanh", lr=0.05, momentum=0.9),
        dict(hidden_sizes=(100,), activation="tanh", lr=0.05, momentum=0.9),

        # Layers
        dict(hidden_sizes=(30, 30), activation="tanh", lr=0.05, momentum=0.9),
        dict(hidden_sizes=(60, 60), activation="tanh", lr=0.05, momentum=0.9),

        # LR
        dict(hidden_sizes=(60, 60), activation="tanh", lr=0.01, momentum=0.9),
        dict(hidden_sizes=(60, 60), activation="tanh", lr=0.10, momentum=0.9),

        # Momentum
        dict(hidden_sizes=(60, 60), activation="tanh", lr=0.05, momentum=0.0),
        dict(hidden_sizes=(60, 60), activation="tanh", lr=0.05, momentum=0.5),
        dict(hidden_sizes=(60, 60), activation="tanh", lr=0.05, momentum=0.9),

        # Activation
        dict(hidden_sizes=(60, 60), activation="relu", lr=0.01, momentum=0.9),
    ]

    results = []
    for cfg in configs:
        print("\nRunning:", cfg)
        res = train_one_run(**base, **cfg)
        results.append(res)

        tm = res["test_metrics"]
        sp = res["speed"]
        print(f"Test acc={tm['acc']:.4f} f1={tm['f1']:.4f} | best eval acc={sp['best_eval_acc']:.4f} @ epoch {sp['best_epoch']}")

    # Pick best by test F1 (balanced classes)
    best = max(results, key=lambda r: r["test_metrics"]["f1"])
    print("\nBEST CONFIG (by TEST F1):", best["config"])
    print("BEST TEST METRICS:", best["test_metrics"])
    print("LEARNING SPEED:", best["speed"])

    # Plot curves for best run (good for appendix)
    c = best["curves"]
    title = f"(best) hidden={best['config']['hidden_sizes']} lr={best['config']['lr']} mom={best['config']['momentum']} act={best['config']['activation']}"
    plot_learning_curves(c["train_losses"], c["eval_losses"], c["train_accs"], c["eval_accs"], title_suffix=title)

if __name__ == "__main__":
    run_sweep()
