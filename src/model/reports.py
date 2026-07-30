from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)

REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def save_classification_report(
    y_true,
    y_pred,
):
    """
    Save classification report.
    """

    report = classification_report(
        y_true,
        y_pred,
    )

    report_path = REPORT_DIR / "classification_report.txt"

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as f:
        f.write(report)

    print("✔ Classification report saved")

    return report_path


def save_confusion_matrix(
    y_true,
    y_pred,
):
    """
    Save confusion matrix plot.
    """

    cm = confusion_matrix(
        y_true,
        y_pred,
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
    )

    disp.plot(
        cmap="Blues",
    )

    plt.tight_layout()

    file_path = REPORT_DIR / "confusion_matrix.png"

    plt.savefig(file_path)

    plt.close()

    print("✔ Confusion matrix saved")

    return file_path
