"""Train multinomial Logistic Regression, evaluate it, convert it to TFLite.

Main model: 17 inputs (12 base + 5 trend features), target = the HIGHEST risk
class over the next 10 minutes (early warning).

For comparison (same data, same test workers):
  A. "snapshot"      : 12 base inputs, target = CURRENT class (the first version)
  B. "no-trend"      : 12 base inputs, target = next-10-minutes class
  C. "early-warning" : 17 inputs,      target = next-10-minutes class  <- the delivered model

Steps:
  1. tune C and class_weight on the VALIDATION sessions (macro F1)
  2. report the 7 required metrics on the TEST sessions
  3. LEAD TIME: replay every test session minute by minute through the device's
     alert logic, and measure how many minutes before DANGER starts the alarm
     (HIGH_RISK or DANGER) was already on
  4. Keras Dense(17->4, softmax) with the same weights -> float32 TFLite, verified

Run:  python src/train.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, \
    precision_recall_fscore_support

from common import BASE_FEATURES, CLASSES, FEATURES, alert_levels

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
ART = ROOT / "artifacts"
C_GRID = [0.01, 0.1, 1.0, 10.0]
WEIGHT_GRID = [None, "balanced"]
DOWNGRADE_COUNT = 3        # same as HM_DOWNGRADE_COUNT in heat_model.h
MIN_ONSET = 20             # lead time is only judged when the onset is >= 20 min into the session


def load(name):
    raw = pd.read_csv(PROC / f"{name}_raw.csv")
    scaled = pd.read_csv(PROC / f"{name}_scaled.csv")
    return raw, scaled


def standardize(raw, feats, scaler):
    idx = [scaler["features"].index(f) for f in feats]
    m, s = np.array(scaler["mean"])[idx], np.array(scaler["std"])[idx]
    return ((raw[feats].to_numpy() - m) / s).astype(np.float32)


def fit_best(Xtr, ytr, Xva, yva):
    best, log = None, {}
    for cw in WEIGHT_GRID:
        for c in C_GRID:
            m = LogisticRegression(C=c, class_weight=cw, max_iter=5000, random_state=SEED).fit(Xtr, ytr)
            f1 = f1_score(yva, m.predict(Xva), average="macro")
            log[f"C={c},class_weight={cw}"] = f1
            if best is None or f1 > best[0]:
                best = (f1, m, c, cw)
    return best[1], {"C": best[2], "class_weight": best[3], "val_macro_f1": best[0], "grid": log}


def smooth(pred):
    """The device's alert logic: up immediately, down after DOWNGRADE_COUNT lower minutes."""
    level, streak, out = 0, 0, np.empty_like(pred)
    for i, p in enumerate(pred):
        if p >= level:
            level, streak = p, 0
        else:
            streak += 1
            if streak >= DOWNGRADE_COUNT:
                level, streak = p, 0
        out[i] = level
    return out


def session_lead(now, minute, alarm, onset_class):
    """Lead time (minutes) of `alarm` before the first minute `now` >= onset_class.
    None = never reaches it; "early" = onset before MIN_ONSET; negative = late; -999 = never alarmed."""
    if now.max() < onset_class:
        return None
    o = int(np.argmax(now >= onset_class))
    if minute[o] < MIN_ONSET:
        return "early"
    if alarm[o]:
        j = o
        while j > 0 and alarm[j - 1]:
            j -= 1
        return int(minute[o] - minute[j])
    later = np.flatnonzero(alarm[o:])
    return -int(minute[o + later[0]] - minute[o]) if len(later) else -999


def lead_times(raw, pred, onset_class=3, alarm_class=2, probs=None, cfg=None):
    """Replay each test session through the device's alert logic.

    onset = first minute the TRUE current state reaches `onset_class`;
    lead  = minutes the smoothed alert had already been >= `alarm_class` at that moment
            (negative = the alert came late, -999 = never).
    Only sessions whose onset is >= MIN_ONSET minutes into the shift are judged:
    earlier onsets leave no room for a 10-minute warning.
    With probs + cfg, the alert uses the tuned decision rule (common.alert_levels)
    instead of argmax + smooth().
    """
    raw = raw.assign(pred=pred, _row=np.arange(len(raw)))
    leads, early, false_alarm, quiet = [], 0, 0, 0
    for _, g in raw.sort_values(["session_id", "minute"]).groupby("session_id"):
        now = g["label_now_id"].to_numpy()
        minute = g["minute"].to_numpy()
        if probs is None:
            level = smooth(g["pred"].to_numpy())
        else:
            level = alert_levels(probs[g["_row"].to_numpy()], cfg)
        alarm = level >= alarm_class
        if now.max() < alarm_class:              # truly never at the alarm level: any alarm is false
            quiet += 1
            false_alarm += int(alarm.any())
        lead = session_lead(now, minute, alarm, onset_class)
        if lead == "early":
            early += 1
        elif lead is not None:
            leads.append(lead)
    leads = np.array(leads)
    return {
        "sessions_judged": int(len(leads)),
        "sessions_onset_before_min20_not_judged": early,
        "pct_warned_10min_or_more": float((leads >= 10).mean()),
        "pct_warned_before_onset": float((leads > 0).mean()),
        "pct_late_or_missed": float((leads <= 0).mean()),
        "lead_min_p10_p50_p90": [float(v) for v in np.percentile(leads, [10, 50, 90])],
        "sessions_never_at_alarm_level": quiet,
        "of_which_false_alarm": false_alarm,
    }


def metrics(y, pred):
    cm = confusion_matrix(y, pred, labels=range(4))
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=range(4), zero_division=0)
    per = {}
    for k, name in enumerate(CLASSES):
        tp = cm[k, k]
        fn, fp = cm[k].sum() - tp, cm[:, k].sum() - tp
        tn = cm.sum() - tp - fn - fp
        per[name] = {"precision": float(prec[k]), "recall": float(rec[k]), "f1": float(f1[k]),
                     "support": int(sup[k]), "FPR": float(fp / (fp + tn)), "FNR": float(fn / (fn + tp))}
    t, p = y >= 2, pred >= 2
    return {
        "accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1.mean()),
        "macro_precision": float(prec.mean()), "macro_recall": float(rec.mean()),
        "per_class": per, "confusion_matrix": cm.tolist(),
        "alert_level_HIGH_RISK_or_DANGER": {
            "FPR": float((~t & p).sum() / (~t).sum()), "FNR": float((t & ~p).sum() / t.sum()),
            "danger_predicted_as_normal_or_caution": int(((y == 3) & (pred <= 1)).sum())},
    }


def main():
    ART.mkdir(exist_ok=True)
    scaler = json.loads((ART / "scaler.json").read_text())
    tr, _ = load("train")
    va, _ = load("val")
    te, _ = load("test")

    variants = {
        "A_snapshot_current_label": (BASE_FEATURES, "label_now_id"),
        "B_no_trend_next10_label": (BASE_FEATURES, "label_id"),
        "C_early_warning_next10_label": (FEATURES, "label_id"),
    }
    results, models = {"comparison": {}}, {}
    for name, (feats, target) in variants.items():
        Xtr, Xva, Xte = (standardize(d, feats, scaler) for d in (tr, va, te))
        model, tuning = fit_best(Xtr, tr[target].to_numpy(), Xva, va[target].to_numpy())
        pred = model.predict(Xte)
        models[name] = (model, feats)
        results["comparison"][name] = {
            "inputs": len(feats), "target": target, "tuning": tuning,
            # every variant is judged against the SAME early-warning target and the same lead-time test
            "test_vs_next10_target": metrics(te["label_id"].to_numpy(), pred),
            "lead_time": {
                # alarm (HIGH_RISK or DANGER shown) before the worker reaches DANGER
                "alarm_before_DANGER": lead_times(te, pred, onset_class=3, alarm_class=2),
                # strict: the model already says DANGER before DANGER starts
                "DANGER_predicted_before_DANGER": lead_times(te, pred, onset_class=3, alarm_class=3),
                # strict: alarm before the worker even reaches HIGH_RISK
                "alarm_before_HIGH_RISK": lead_times(te, pred, onset_class=2, alarm_class=2),
            },
            "train_accuracy": float(accuracy_score(tr[target], model.predict(Xtr))),
            "test_accuracy_own_target": float(accuracy_score(te[target], pred)),
        }
        r = results["comparison"][name]
        print(f"\n== {name}: best {tuning['C']}, {tuning['class_weight']}  "
              f"train acc {r['train_accuracy']:.3f} / test acc {r['test_accuracy_own_target']:.3f}")
        for k, v in r["lead_time"].items():
            print(f"  {k}: {v}")
        print("alert-level:", r["test_vs_next10_target"]["alert_level_HIGH_RISK_or_DANGER"])

    # ---------- delivered model ----------
    model, feats = models["C_early_warning_next10_label"]
    Xte = standardize(te, feats, scaler)
    yte = te["label_id"].to_numpy()
    pred = model.predict(Xte)
    results["delivered"] = "C_early_warning_next10_label"
    print(classification_report(yte, pred, target_names=CLASSES, digits=3))

    cm = np.array(results["comparison"]["C_early_warning_next10_label"]["test_vs_next10_target"]["confusion_matrix"])
    pd.DataFrame(cm, index=[f"true_{c}" for c in CLASSES], columns=[f"pred_{c}" for c in CLASSES]) \
        .to_csv(ART / "confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4), CLASSES, rotation=30)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("Predicted (worst risk in next 10 min)")
    ax.set_ylabel("True (worst risk in next 10 min)")
    ax.set_title("Confusion matrix - test sessions")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(ART / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ---------- example timeline: one test session that reaches DANGER ----------
    snap_model, snap_feats = models["A_snapshot_current_label"]
    te2 = te.assign(pred_new=pred, pred_old=snap_model.predict(standardize(te, snap_feats, scaler)))
    cand = []
    for sid, g in te2.groupby("session_id"):
        now = g["label_now_id"].to_numpy()
        if (now == 3).any() and 40 <= g["minute"].to_numpy()[np.argmax(now == 3)] <= 120:
            cand.append(sid)
    g = te2[te2["session_id"] == cand[0]].sort_values("minute")
    g = g.assign(alert_new=smooth(g["pred_new"].to_numpy()), alert_old=smooth(g["pred_old"].to_numpy()))
    g[["session_id", "minute", "heart_rate_bpm", "skin_temp_c", "heat_index_c", "hr_delta_10m",
       "label_now_id", "label_id", "alert_old", "alert_new"]].to_csv(ART / "example_session.csv", index=False,
                                                                      float_format="%.2f")
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(g["minute"], g["heart_rate_bpm"], label="heart rate (BPM)")
    ax[0].plot(g["minute"], g["heat_index_c"] * 3, label="heat index x3 (degC)", alpha=0.7)
    ax[0].legend(loc="upper left")
    ax[1].step(g["minute"], g["label_now_id"], where="post", label="TRUE current state", color="black", lw=2)
    ax[1].step(g["minute"], g["alert_old"], where="post", label="alert: snapshot model (A)", ls="--")
    ax[1].step(g["minute"], g["alert_new"], where="post", label="alert: early-warning model (C)")
    ax[1].set_yticks(range(4), CLASSES)
    ax[1].set_xlabel("minute of shift")
    ax[1].legend(loc="upper left")
    onset = g["minute"].to_numpy()[np.argmax(g["label_now_id"].to_numpy() == 3)]
    for a in ax:
        a.axvline(onset, color="red", ls=":")
    ax[0].set_title(f"Test session {cand[0]}: DANGER starts at minute {onset} (red line)")
    fig.tight_layout()
    fig.savefig(ART / "example_session.png", dpi=150)
    plt.close(fig)

    weights = {"features": feats, "classes": CLASSES,
               "coef": model.coef_.tolist(), "intercept": model.intercept_.tolist()}
    (ART / "lr_weights.json").write_text(json.dumps(weights, indent=2))

    # ---------- Keras Dense+softmax with the same weights -> TFLite ----------
    import tensorflow as tf
    keras_model = tf.keras.Sequential([
        tf.keras.Input(shape=(len(feats),), dtype=tf.float32, name="features"),
        tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="logistic_regression"),
    ])
    keras_model.layers[0].set_weights([model.coef_.T.astype(np.float32), model.intercept_.astype(np.float32)])
    tflite_bytes = tf.lite.TFLiteConverter.from_keras_model(keras_model).convert()   # float32, no quantization
    tfl_path = ART / "heat_stroke_model.tflite"
    tfl_path.write_bytes(tflite_bytes)

    # No XNNPACK delegate: run the plain built-in kernels, like TFLite Micro does.
    interp = tf.lite.Interpreter(
        model_content=tflite_bytes,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interp.allocate_tensors()
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    tfl_probs = np.zeros((len(Xte), 4), np.float32)
    for i, row in enumerate(Xte):
        interp.set_tensor(inp["index"], row[None, :])
        interp.invoke()
        tfl_probs[i] = interp.get_tensor(out["index"])[0]
    sk_probs = model.predict_proba(Xte)
    results["tflite"] = {
        "file": tfl_path.name, "size_bytes": len(tflite_bytes),
        "input": {"shape": inp["shape"].tolist(), "dtype": str(np.dtype(inp["dtype"]))},
        "output": {"shape": out["shape"].tolist(), "dtype": str(np.dtype(out["dtype"]))},
        "ops": sorted({op["op_name"] for op in interp._get_ops_details()}),
        "max_abs_prob_diff_vs_sklearn": float(np.abs(tfl_probs - sk_probs).max()),
        "argmax_agreement": float((tfl_probs.argmax(1) == sk_probs.argmax(1)).mean()),
    }
    print("tflite:", results["tflite"])
    (ART / "evaluation_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
