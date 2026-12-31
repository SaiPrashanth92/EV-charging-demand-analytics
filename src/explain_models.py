import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def export_feature_importance(
    models_dir: Path = Path("models"),
    charts_dir: Path = Path("charts"),
    top_n: int = 15,
) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    summary = {}

    clf_path = models_dir / "best_classifier.joblib"
    if clf_path.exists():
        bundle = joblib.load(clf_path)
        preprocessor = bundle.get("preprocessor")
        clf = bundle.get("classifier")
        if preprocessor is not None and hasattr(clf, "feature_importances_"):
            feature_names = preprocessor.get_feature_names_out()
            importances = np.asarray(clf.feature_importances_, dtype=float)
            order = np.argsort(importances)[::-1][:top_n]
            top_features = [
                {"feature": str(feature_names[i]), "importance": float(importances[i])}
                for i in order
            ]
            summary["classifier_top_features"] = top_features

            try:
                import matplotlib.pyplot as plt

                labels = [item["feature"] for item in top_features][::-1]
                vals = [item["importance"] for item in top_features][::-1]
                fig, ax = plt.subplots(figsize=(9, 5))
                ax.barh(labels, vals)
                ax.set_title("Top Feature Importances (Best Classifier)")
                ax.set_xlabel("Importance")
                fig.tight_layout()
                fig.savefig(charts_dir / "classifier_feature_importance.png", dpi=150)
                plt.close(fig)
            except Exception:
                pass

    reg_path = models_dir / "best_regressor.joblib"
    if reg_path.exists():
        reg = joblib.load(reg_path)
        prep = reg.named_steps.get("prep") if hasattr(reg, "named_steps") else None
        est = reg.named_steps.get("model") if hasattr(reg, "named_steps") else reg
        if prep is not None and hasattr(est, "feature_importances_"):
            feature_names = prep.get_feature_names_out()
            importances = np.asarray(est.feature_importances_, dtype=float)
            order = np.argsort(importances)[::-1][:top_n]
            summary["regressor_top_features"] = [
                {"feature": str(feature_names[i]), "importance": float(importances[i])}
                for i in order
            ]

    out_path = models_dir / "feature_importance.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved explainability summary to {out_path}", flush=True)
    return summary


if __name__ == "__main__":
    export_feature_importance()
