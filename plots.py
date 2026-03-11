import matplotlib.pyplot as plt

def plot_learning_curves(train_losses, eval_losses, train_accs, eval_accs, title_suffix=""):
    plt.figure()
    plt.plot(train_losses, label="train loss")
    plt.plot(eval_losses, label="eval loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Learning Curve: Loss {title_suffix}")
    plt.legend()
    plt.show()

    plt.figure()
    plt.plot(train_accs, label="train accuracy")
    plt.plot(eval_accs, label="eval accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Learning Curve: Accuracy {title_suffix}")
    plt.legend()
    plt.show()
