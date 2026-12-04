from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def calculate_metrics(y_true, probability, prediction, baseline_probability, threshold):
    return {
        "baseline_average_precision": average_precision_score(y_true, baseline_probability),
        "model_average_precision": average_precision_score(y_true, probability),
        "macro_f1": f1_score(y_true, prediction, average="macro"),
        "precision": precision_score(y_true, prediction),
        "recall": recall_score(y_true, prediction),
        "threshold": threshold,
    }


def save_evaluation_plots(y_true, probability, prediction, output_path):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    matrix = confusion_matrix(y_true, prediction)
    ConfusionMatrixDisplay(matrix, display_labels=["Benign", "Malignant"]).plot(
        ax=axes[0], colorbar=False
    )
    axes[0].set_title("Test confusion matrix")
    PrecisionRecallDisplay.from_predictions(y_true, probability, ax=axes[1])
    axes[1].set_title("Test precision-recall curve")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)

