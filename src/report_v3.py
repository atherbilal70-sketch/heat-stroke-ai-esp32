"""The 7 required metrics + confusion matrices of the DELIVERED version-3 model.

Reads only result files (no training):
  - artifacts/retrain_prospie.json : PROSPIE participants the model never saw (5-fold, grouped by person),
                                     main cohort (78 trials), candidate V3_mix_equal, nested-tuned alert rule
  - artifacts/evaluation_results.json["retrained"] : synthetic TEST sessions (120 workers never seen)
Writes artifacts/v3_confusion_matrices.png and artifacts/v3_metrics.csv

Run after retrain_prospie.py (compare + --deliver):  python src/report_v3.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CLASSES

ART = Path(__file__).resolve().parent.parent / "artifacts"


def main():
    rp = json.loads((ART / "retrain_prospie.json").read_text())
    ev = json.loads((ART / "evaluation_results.json").read_text())
    held = rp["candidates"]["V3_mix_equal"]["nested_tuned_rule"]["main_cohort_full"]
    sets = {
        "PROSPIE, people never seen (model, argmax)": held["metrics_model_argmax_vs_next10_PSI"],
        "PROSPIE, people never seen (alert level shown)": held["metrics_alert_level_balanced_rule_vs_next10_PSI"],
        "Synthetic test, 120 sessions (model, argmax)": ev["retrained"]["synthetic_test_vs_next10_target"],
    }
    rows = []
    for name, m in sets.items():
        for c in CLASSES:
            pc = m["per_class"][c]
            rows.append({"set": name, "class": c, **{k: round(pc[k], 4) for k in
                                                     ["precision", "recall", "f1", "FPR", "FNR"]},
                         "support": pc["support"]})
        rows.append({"set": name, "class": "ALL", "precision": round(m["macro_precision"], 4),
                     "recall": round(m["macro_recall"], 4), "f1": round(m["macro_f1"], 4),
                     "FPR": round(m["alert_level_HIGH_RISK_or_DANGER"]["FPR"], 4),
                     "FNR": round(m["alert_level_HIGH_RISK_or_DANGER"]["FNR"], 4),
                     "support": int(np.sum(m["confusion_matrix"])), "accuracy": round(m["accuracy"], 4)})
    df = pd.DataFrame(rows)
    df.to_csv(ART / "v3_metrics.csv", index=False)
    print(df.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (name, m) in zip(axes, sets.items()):
        cm = np.array(m["confusion_matrix"])
        rate = cm / cm.sum(1, keepdims=True).clip(1)
        ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]}\n{rate[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if rate[i, j] > 0.6 else "#222")
        ax.set_xticks(range(4), CLASSES, fontsize=8)
        ax.set_yticks(range(4), CLASSES, fontsize=8)
        ax.set_xlabel("predicted / shown")
        ax.set_ylabel("true: worst class, next 10 min")
        ax.set_title(f"{name}\naccuracy {m['accuracy']:.1%}, macro-F1 {m['macro_f1']:.3f}", fontsize=9)
    fig.suptitle("Version 3 (delivered model): confusion matrices", fontsize=11)
    fig.tight_layout()
    fig.savefig(ART / "v3_confusion_matrices.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
