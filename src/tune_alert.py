"""Tune the alert decision rule to cut false alarms while keeping the early warning.

The MODEL is not changed (same weights, same .tflite). Only the rule that turns
its 4 probabilities into the alert level is tuned:
  alarm_threshold, danger_threshold, confirm_minutes   (see common.alert_levels)

No test data is used for choosing:
  1. out-of-fold probabilities on TRAIN+VAL sessions (5-fold, split by session),
     same C / class_weight as the delivered model
  2. full grid search on those (saved in artifacts/alert_tuning.json, "grid_cv").
     Finding: no rule cuts false alarms without losing some of the warning that
     comes BEFORE HIGH_RISK; and a lower DANGER threshold predicts DANGER earlier
     but shows DANGER in more shifts that never reach it. So this is a trade-off.
  3. a few named OPTIONS from that grid are compared on CV and on TEST.
     CHOSEN is a judgment call (documented in docs/REPORT.md), not automatic:
     "balanced" - fewer false alarms AND earlier DANGER prediction, at the cost
     of a later alarm before HIGH_RISK and more false DANGER shifts.
     To change it: set CHOSEN (or edit artifacts/alert_config.json), re-export.

Run after train.py:  python src/tune_alert.py
Writes artifacts/alert_config.json and artifacts/alert_tuning.json
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from common import DEFAULT_ALERT, FEATURES, alert_levels
from train import SEED, lead_times, session_lead, standardize

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
ART = ROOT / "artifacts"
OPTIONS = {
    "0_current_argmax": DEFAULT_ALERT,
    "1_fewer_alarms": {"mode": "threshold", "alarm_threshold": 0.6, "danger_threshold": 0.5,
                       "confirm_minutes": 2, "downgrade_minutes": 3},
    "2_balanced": {"mode": "threshold", "alarm_threshold": 0.5, "danger_threshold": 0.3,
                   "confirm_minutes": 2, "downgrade_minutes": 3},
    "3_earlier_danger_same_alarms": {"mode": "threshold", "alarm_threshold": 0.4, "danger_threshold": 0.3,
                                     "confirm_minutes": 2, "downgrade_minutes": 3},
    "4_fewest_alarms_earlier_danger": {"mode": "threshold", "alarm_threshold": 0.6, "danger_threshold": 0.3,
                                       "confirm_minutes": 2, "downgrade_minutes": 3},
}
CHOSEN = "2_balanced"
GRID = {
    "alarm_threshold": np.round(np.arange(0.30, 0.851, 0.05), 2),
    "danger_threshold": np.round(np.arange(0.05, 0.851, 0.05), 2),
    "confirm_minutes": [1, 2, 3],
}


class Sessions:
    """Pre-grouped sessions for fast repeated evaluation of alert rules."""

    def __init__(self, raw, probs):
        raw = raw.assign(_row=np.arange(len(raw))).sort_values(["session_id", "minute"])
        self.groups = [(g["label_now_id"].to_numpy(), g["minute"].to_numpy(), g["label_id"].to_numpy(),
                        probs[g["_row"].to_numpy()]) for _, g in raw.groupby("session_id")]

    def evaluate(self, cfg):
        fa = quiet = fd = quiet_d = 0
        lead = {"alarm_before_DANGER": [], "DANGER_predicted_before_DANGER": [], "alarm_before_HIGH_RISK": []}
        fp = neg = 0
        for now, minute, target, P in self.groups:
            lv = alert_levels(P, cfg)
            alarm, danger = lv >= 2, lv == 3
            fp += int((alarm & (target < 2)).sum())
            neg += int((target < 2).sum())
            if now.max() < 2:
                quiet += 1
                fa += int(alarm.any())
            if now.max() < 3:                    # never in DANGER: showing DANGER is a false DANGER
                quiet_d += 1
                fd += int(danger.any())
            for key, al, onset in [("alarm_before_DANGER", alarm, 3), ("DANGER_predicted_before_DANGER", danger, 3),
                                   ("alarm_before_HIGH_RISK", alarm, 2)]:
                v = session_lead(now, minute, al, onset)
                if v is not None and v != "early":
                    lead[key].append(v)
        out = {"false_alarm_shift_rate": fa / quiet, "false_alarm_shifts": fa, "quiet_shifts": quiet,
               "false_danger_shift_rate": fd / quiet_d, "false_danger_shifts": fd, "non_danger_shifts": quiet_d,
               "minute_alarm_FPR": fp / neg}
        for k, v in lead.items():
            v = np.array(v)
            out[k] = {"pct_10min_or_more": float((v >= 10).mean()), "pct_late_or_missed": float((v <= 0).mean()),
                      "median_lead_min": float(np.median(v)), "n": int(len(v))}
        return out


def main():
    scaler = json.loads((ART / "scaler.json").read_text())
    res = json.loads((ART / "evaluation_results.json").read_text())
    tuning = res["comparison"]["C_early_warning_next10_label"]["tuning"]
    w = json.loads((ART / "lr_weights.json").read_text())

    # ---------- 1. out-of-fold probabilities on train + val ----------
    trval = pd.concat([pd.read_csv(PROC / "train_raw.csv"), pd.read_csv(PROC / "val_raw.csv")], ignore_index=True)
    X = standardize(trval, FEATURES, scaler)
    y = trval["label_id"].to_numpy()
    oof = np.zeros((len(trval), 4))
    for tr_idx, te_idx in GroupKFold(n_splits=5).split(X, y, trval["session_id"]):
        m = LogisticRegression(C=tuning["C"], class_weight=tuning["class_weight"], max_iter=5000,
                               random_state=SEED).fit(X[tr_idx], y[tr_idx])
        oof[te_idx] = m.predict_proba(X[te_idx])
    cv = Sessions(trval, oof)

    # ---------- 2. grid search ----------
    base_cv = cv.evaluate(DEFAULT_ALERT)
    print("old rule on CV:", json.dumps(base_cv))
    rows = []
    for a, d, k in itertools.product(*GRID.values()):
        cfg = {"mode": "threshold", "alarm_threshold": float(a), "danger_threshold": float(d),
               "confirm_minutes": int(k), "downgrade_minutes": DEFAULT_ALERT["downgrade_minutes"]}
        r = cv.evaluate(cfg)
        rows.append({**cfg, "fa": r["false_alarm_shift_rate"], "fpr": r["minute_alarm_FPR"],
                     "fd": r["false_danger_shift_rate"],
                     "lenient": r["alarm_before_DANGER"]["pct_10min_or_more"],
                     "dz10": r["DANGER_predicted_before_DANGER"]["pct_10min_or_more"],
                     "hr10": r["alarm_before_HIGH_RISK"]["pct_10min_or_more"],
                     "hr_late": r["alarm_before_HIGH_RISK"]["pct_late_or_missed"]})
    grid = pd.DataFrame(rows)

    # ---------- 3. named options on CV and TEST ----------
    te = pd.read_csv(PROC / "test_raw.csv")
    z = standardize(te, FEATURES, scaler).astype(np.float64) @ np.array(w["coef"]).T + np.array(w["intercept"])
    Pte = np.exp(z - z.max(axis=1, keepdims=True))
    Pte /= Pte.sum(axis=1, keepdims=True)
    test_eval = Sessions(te, Pte)
    options = {name: {"rule": c, "cv": cv.evaluate(c), "test": test_eval.evaluate(c)} for name, c in OPTIONS.items()}
    for name, o in options.items():
        for part in ("cv", "test"):
            r = o[part]
            print(f"{name:32} {part:4} false-alarm shifts {r['false_alarm_shift_rate']:.3f} | false DANGER "
                  f"{r['false_danger_shift_rate']:.3f} | DANGER>=10min {r['DANGER_predicted_before_DANGER']['pct_10min_or_more']:.2f}"
                  f" | alarm>=10min before HIGH_RISK {r['alarm_before_HIGH_RISK']['pct_10min_or_more']:.2f}"
                  f" | alarm>=10min before DANGER {r['alarm_before_DANGER']['pct_10min_or_more']:.3f}")

    # cross-check against train.lead_times (the code the earlier results came from)
    cfg = OPTIONS[CHOSEN]
    chk = lead_times(te, Pte.argmax(1), 2, 2, probs=Pte, cfg=cfg)
    assert chk["of_which_false_alarm"] == options[CHOSEN]["test"]["false_alarm_shifts"]

    (ART / "alert_config.json").write_text(json.dumps({"option": CHOSEN, **cfg}, indent=2))
    (ART / "alert_tuning.json").write_text(json.dumps({
        "method": "5-fold GroupKFold out-of-fold probabilities on train+val sessions; full grid; named options",
        "chosen": CHOSEN, "options": options,
        "grid_cv": grid.sort_values(["fa", "fd"]).to_dict(orient="records"),
    }, indent=2))
    print("chosen:", CHOSEN, cfg)


if __name__ == "__main__":
    main()
