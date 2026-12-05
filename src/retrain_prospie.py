"""Retrain the Logistic Regression with REAL data (PROSPIE) and judge it on PEOPLE IT NEVER SAW.

Same 17 inputs, same 4 classes, same scaler (artifacts/scaler.json), same C / class_weight
as the delivered model (C=10, no class weights), so the ESP32 code does not change.

Candidates
  V0_delivered        : the current model (synthetic data only), no retraining
  V1_prospie_only     : PROSPIE only
  V2_mix_natural      : synthetic (train+val sessions) + PROSPIE, every minute weight 1
  V3_mix_equal        : synthetic + PROSPIE, PROSPIE minutes up-weighted so both sources weigh the same
  V4_mix_equal_stop   : as V3, but in PROSPIE trials that were STOPPED the last 10 minutes before
                        the stop are labelled DANGER (experiment: teach the real event, not only PSI)

Evaluation: 5-fold GroupKFold over PROSPIE PARTICIPANTS. Each person is in exactly one test fold,
all of their trials (every condition) together, so nobody is seen in training and testing.
The synthetic data is always in training. The alert rule is then (a) the delivered "balanced"
rule and (b) re-tuned with NESTED cross-validation (tuned on the training participants only).

Run:  python -I src/retrain_prospie.py           -> compare only (artifacts/retrain_prospie.json)
      python -I src/retrain_prospie.py --deliver V3_mix_equal
          -> fit that candidate on ALL data, back up the old model to artifacts/v2_synthetic_only/,
             write lr_weights.json, heat_stroke_model.tflite, alert_config.json
             (then run export_esp32.py and tests/check_host.py)
"""
import itertools
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from common import CLASSES, FEATURES, alert_levels  # noqa: E402
from evaluate_prospie import build_trials, evaluate, load, summary  # noqa: E402
from train import metrics, standardize  # noqa: E402

ART = ROOT / "artifacts"
PROC = ROOT / "data" / "processed"
SEED = 42
C, CLASS_WEIGHT = 10.0, None          # same as the delivered model
N_OUTER, N_INNER = 5, 4
RULE_GRID = {"alarm_threshold": [0.4, 0.5, 0.6, 0.7, 0.8],
             "danger_threshold": [0.3, 0.4, 0.5, 0.6, 0.7],
             "confirm_minutes": [1, 2, 3]}
FPR_LIMIT = 0.10                      # project requirement: false positive rate < 10 %


def dense(trials):
    return [t for t in trials if t["hr_measured"] >= 0.9 and t["skin_measured"] >= 0.9]


def stop_label(t):
    y = t["x"]["label_id"].to_numpy().copy()
    if t["outcome"] != "completed":
        y[-11:] = 3                   # stop within the next 10 minutes -> DANGER
    return y


def fit(syn_X, syn_y, trials, scaler, weight, stop_aware):
    Xs, ys, ws = [], [], []
    if syn_X is not None:
        Xs.append(syn_X), ys.append(syn_y), ws.append(np.ones(len(syn_y)))
    if trials:
        Xp = np.vstack([standardize(t["x"], FEATURES, scaler) for t in trials])
        yp = np.concatenate([stop_label(t) if stop_aware else t["x"]["label_id"].to_numpy() for t in trials])
        w = 1.0 if weight == "natural" or syn_X is None else len(syn_y) / len(yp)
        Xs.append(Xp), ys.append(yp), ws.append(np.full(len(yp), w))
    return LogisticRegression(C=C, class_weight=CLASS_WEIGHT, max_iter=5000, random_state=SEED).fit(
        np.vstack(Xs), np.concatenate(ys), sample_weight=np.concatenate(ws))


def proba(model_or_w, X):
    if isinstance(model_or_w, dict):
        z = X.astype(np.float64) @ np.array(model_or_w["coef"]).T + np.array(model_or_w["intercept"])
        P = np.exp(z - z.max(1, keepdims=True))
        return P / P.sum(1, keepdims=True)
    return model_or_w.predict_proba(X)


def rule_score(trials, cfg):
    """Selection rule for the alert config: per-minute alarm FPR must be < 10 %;
    among those, the most real stops warned >= 10 min ahead, then the most PSI HIGH_RISK onsets."""
    for t in trials:
        t["level"] = alert_levels(t["P"], cfg)
    ev = evaluate(trials)
    fpr = ev["metrics_alert_level_balanced_rule_vs_next10_PSI"]["alert_level_HIGH_RISK_or_DANGER"]["FPR"]
    stop10 = ev["real_stops"]["alarm_on_10min_or_more_before_stop"] or 0.0
    hr10 = ev["lead_vs_PSI"]["alarm_before_PSI_HIGH_RISK"].get("pct_10min_or_more", 0.0)
    return (fpr < FPR_LIMIT, stop10 + hr10 if fpr < FPR_LIMIT else -fpr)


def tune_rule(trials):
    best = None
    for a, d, k in itertools.product(*RULE_GRID.values()):
        cfg = {"mode": "threshold", "alarm_threshold": a, "danger_threshold": d,
               "confirm_minutes": k, "downgrade_minutes": 3}
        s = rule_score(trials, cfg)
        if best is None or s > best[0]:
            best = (s, cfg)
    return best[1]


CANDIDATES = {
    "V0_delivered": None,
    "V1_prospie_only": dict(use_syn=False, weight="natural", stop_aware=False),
    "V2_mix_natural": dict(use_syn=True, weight="natural", stop_aware=False),
    "V3_mix_equal": dict(use_syn=True, weight="equal", stop_aware=False),
    "V4_mix_equal_stop": dict(use_syn=True, weight="equal", stop_aware=True),
}


def main():
    deliver = sys.argv[sys.argv.index("--deliver") + 1] if "--deliver" in sys.argv else None
    scaler = json.loads((ART / "scaler.json").read_text())
    balanced = json.loads((ART / "alert_config.json").read_text())
    w0 = json.loads((ART / ("v2_synthetic_only/lr_weights.json" if (ART / "v2_synthetic_only").exists()
                            else "lr_weights.json")).read_text())
    syn = pd.concat([pd.read_csv(PROC / "train_raw.csv"), pd.read_csv(PROC / "val_raw.csv")], ignore_index=True)
    syn_X, syn_y = standardize(syn, FEATURES, scaler), syn["label_id"].to_numpy()
    te = pd.read_csv(PROC / "test_raw.csv")
    te_X, te_y = standardize(te, FEATURES, scaler), te["label_id"].to_numpy()
    trials, _ = build_trials(load(), scaler)
    people = np.array([t["participant"] for t in trials])
    print(f"PROSPIE: {len(trials)} usable trials, {len(set(people))} participants")

    if deliver:
        return deliver_model(deliver, syn_X, syn_y, te, te_X, te_y, trials, scaler, balanced)

    outer = list(GroupKFold(n_splits=N_OUTER).split(np.zeros(len(trials)), groups=people))
    res = {"setup": {"C": C, "class_weight": CLASS_WEIGHT, "outer_folds": N_OUTER, "inner_folds": N_INNER,
                     "grouping": "PROSPIE participant", "rule_grid": RULE_GRID,
                     "rule_selection": f"alarm FPR < {FPR_LIMIT}, then max(stops warned>=10min + HIGH_RISK warned>=10min)"},
           "candidates": {}}
    for name, spec in CANDIDATES.items():
        oof = [None] * len(trials)
        rules = []
        for k, (tr_i, te_i) in enumerate(outer):
            tr_trials = [trials[i] for i in tr_i]
            if spec is None:
                model = w0
            else:
                model = fit(syn_X if spec["use_syn"] else None, syn_y, tr_trials, scaler,
                            spec["weight"], spec["stop_aware"])
            for i in te_i:
                oof[i] = proba(model, standardize(trials[i]["x"], FEATURES, scaler))
            # nested: tune the alert rule on inner out-of-fold predictions of the training participants
            inner_trials = []
            g_tr = people[tr_i]
            for itr, ite in GroupKFold(n_splits=N_INNER).split(np.zeros(len(tr_i)), groups=g_tr):
                m_in = w0 if spec is None else fit(syn_X if spec["use_syn"] else None, syn_y,
                                                   [tr_trials[i] for i in itr], scaler, spec["weight"],
                                                   spec["stop_aware"])
                for i in ite:
                    t = dict(tr_trials[i])
                    t["P"] = proba(m_in, standardize(t["x"], FEATURES, scaler))
                    inner_trials.append(t)
            rule = tune_rule(dense(inner_trials) or inner_trials)
            rules.append(rule)
            for i in te_i:
                trials[i] = dict(trials[i], P=oof[i], level_tuned=alert_levels(oof[i], rule))
            print(f"  {name} fold {k}: rule {rule}")
        out = {}
        for rule_name, key in [("balanced_rule", None), ("nested_tuned_rule", "level_tuned")]:
            tr2 = [dict(t, level=t[key] if key else alert_levels(t["P"], balanced)) for t in trials]
            out[rule_name] = {"main_cohort": summary(ev_main := evaluate(dense(tr2))),
                              "all_trials": summary(evaluate(tr2)),
                              "main_cohort_full": ev_main}
        out["tuned_rules_per_fold"] = rules
        res["candidates"][name] = out
        print(f"== {name}")
        for r in ("balanced_rule", "nested_tuned_rule"):
            print(f"   {r:18s} main:", json.dumps(out[r]["main_cohort"]))
            print(f"   {'':18s} all :", json.dumps(out[r]["all_trials"]))
        # the same candidate fitted on ALL PROSPIE: does it still work on the synthetic test set?
        if spec is not None:
            m_all = fit(syn_X if spec["use_syn"] else None, syn_y, trials, scaler, spec["weight"], spec["stop_aware"])
            out["synthetic_test"] = {"accuracy": float((m_all.predict(te_X) == te_y).mean()),
                                     "macro_f1": metrics(te_y, m_all.predict(te_X))["macro_f1"]}
        else:
            p0 = proba(w0, te_X).argmax(1)
            out["synthetic_test"] = {"accuracy": float((p0 == te_y).mean()), "macro_f1": metrics(te_y, p0)["macro_f1"]}
        print("   synthetic test:", out["synthetic_test"])
    (ART / "retrain_prospie.json").write_text(json.dumps(res, indent=2, default=float))


def deliver_model(name, syn_X, syn_y, te, te_X, te_y, trials, scaler, balanced):
    spec = CANDIDATES[name]
    assert spec is not None
    res = json.loads((ART / "retrain_prospie.json").read_text())
    rules = res["candidates"][name]["tuned_rules_per_fold"]
    bak = ART / "v2_synthetic_only"
    if not bak.exists():
        bak.mkdir()
        for f in ["lr_weights.json", "heat_stroke_model.tflite", "alert_config.json", "evaluation_results.json",
                  "example_cases.json"]:
            shutil.copy2(ART / f, bak / f)
    model = fit(syn_X if spec["use_syn"] else None, syn_y, trials, scaler, spec["weight"], spec["stop_aware"])

    # final alert rule: tuned on out-of-fold predictions over ALL participants (same procedure as the inner loop)
    people = np.array([t["participant"] for t in trials])
    oof_trials = []
    for tr_i, te_i in GroupKFold(n_splits=N_OUTER).split(np.zeros(len(trials)), groups=people):
        m = fit(syn_X if spec["use_syn"] else None, syn_y, [trials[i] for i in tr_i], scaler, spec["weight"],
                spec["stop_aware"])
        for i in te_i:
            oof_trials.append(dict(trials[i], P=m.predict_proba(standardize(trials[i]["x"], FEATURES, scaler))))
    rule = tune_rule(dense(oof_trials))
    rule["option"] = f"retrained_{name}"
    print("final rule:", rule, "| per-fold rules were:", rules)

    weights = {"features": FEATURES, "classes": CLASSES, "coef": model.coef_.tolist(),
               "intercept": model.intercept_.tolist(), "trained_on": name}
    (ART / "lr_weights.json").write_text(json.dumps(weights, indent=2))
    (ART / "alert_config.json").write_text(json.dumps(rule, indent=2))

    import tensorflow as tf
    km = tf.keras.Sequential([tf.keras.Input(shape=(len(FEATURES),), dtype=tf.float32, name="features"),
                              tf.keras.layers.Dense(len(CLASSES), activation="softmax", name="logistic_regression")])
    km.layers[0].set_weights([model.coef_.T.astype(np.float32), model.intercept_.astype(np.float32)])
    tfl = tf.lite.TFLiteConverter.from_keras_model(km).convert()
    (ART / "heat_stroke_model.tflite").write_bytes(tfl)
    it = tf.lite.Interpreter(model_content=tfl,
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    it.resize_tensor_input(i_d["index"], [len(te_X), len(FEATURES)])
    it.allocate_tensors()
    it.set_tensor(i_d["index"], te_X.astype(np.float32))
    it.invoke()
    pt = it.get_tensor(o_d["index"])
    ps = model.predict_proba(te_X)
    ops = sorted({op["op_name"] for op in it._get_ops_details()})
    print("tflite bytes", len(tfl), "ops", ops, "max |tflite - sklearn|", float(np.abs(pt - ps).max()))
    assert np.abs(pt - ps).max() < 1e-4

    ev = json.loads((ART / "evaluation_results.json").read_text())
    ev["delivered"] = f"retrained_{name}"
    ev["retrained"] = {
        "candidate": name, "spec": spec, "C": C, "class_weight": CLASS_WEIGHT,
        "trained_on": {"synthetic_minutes": int(len(syn_y)) if spec["use_syn"] else 0,
                       "prospie_minutes": int(sum(len(t["x"]) for t in trials)), "prospie_trials": len(trials),
                       "prospie_participants": int(len(set(people)))},
        "synthetic_test_vs_next10_target": metrics(te_y, model.predict(te_X)),
        "alert_rule": rule,
        "tflite": {"size_bytes": len(tfl), "ops": ops, "max_abs_prob_diff_vs_sklearn": float(np.abs(pt - ps).max())},
        "note": "Held-out-participant results: artifacts/retrain_prospie.json. The v2 model is in artifacts/v2_synthetic_only/.",
    }
    (ART / "evaluation_results.json").write_text(json.dumps(ev, indent=2))
    print("synthetic test acc", ev["retrained"]["synthetic_test_vs_next10_target"]["accuracy"])


if __name__ == "__main__":
    main()
