from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_feature_importance(pipeline):
    """
    Save feature importance after preprocessing.
    """

    # Get fitted objects
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    # Build dataframe
    importance = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": classifier.feature_importances_,
        }
    )

    importance = importance.sort_values(
        by="Importance",
        ascending=False,
    )

    Path("reports").mkdir(exist_ok=True)

    importance.to_csv(
        "reports/feature_importance.csv",
        index=False,
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        importance["Feature"],
        importance["Importance"],
    )

    plt.gca().invert_yaxis()

    plt.tight_layout()

    plt.savefig("reports/feature_importance.png")

    plt.close()

    return importance
