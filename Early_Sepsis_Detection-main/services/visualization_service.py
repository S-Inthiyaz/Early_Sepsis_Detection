import matplotlib
matplotlib.use("Agg")

import os
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

PLOT_DIR = "static/plots"


def create_plot_directory():
    if not os.path.exists(PLOT_DIR):
        os.makedirs(PLOT_DIR)
def plot_training_accuracy(history):

    create_plot_directory()

    plt.figure()

    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.legend()

    plt.savefig(f"{PLOT_DIR}/accuracy_plot.png")

    plt.close()


def plot_training_loss(history):

    create_plot_directory()

    plt.figure()

    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")

    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.legend()

    plt.savefig(f"{PLOT_DIR}/loss_plot.png")

    plt.close()


def plot_roc_curves(y_true, y_pred):

    create_plot_directory()

    plt.figure()

    fpr, tpr, _ = roc_curve(y_true, y_pred)

    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"6h AUC={roc_auc:.2f}")

    plt.plot([0,1], [0,1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title("ROC Curves - 6h Prediction")

    plt.legend()

    plt.savefig(f"{PLOT_DIR}/roc_curve.png")

    plt.close()