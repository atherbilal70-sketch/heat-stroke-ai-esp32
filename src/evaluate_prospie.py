"""Evaluate the DELIVERED model (trained on synthetic data only) on REAL data: PROSPIE.

PROSPIE open-access dataset (V3), licence CC BY-NC 4.0 -- see docs/DATA_SOURCE.md §7. Nothing here is used for training:
the model, scaler and alert rule are exactly the delivered ones.

What PROSPIE has (minute resolution, climatic-chamber trials, treadmill work/rest):
  rectal core temperature, HR, 11 skin sites (iButtons), chamber temperature / RH,
  work/rest, and how each trial ended (completed / stopped for thermal intolerance /
  stopped because core reached 39.5 °C).
What it does NOT have: SpO2, accelerometer, gyroscope.

Mapping to the 17 inputs (assumptions are reported with the results):
  heart_rate_bpm   <- HR (gaps <= 10 min linearly interpolated)
  skin_temp_c      <- lower-arm skin temperature (closest site to a wrist MLX90614)
  ambient_temp_c / humidity_pct <- chamber (or cooling area) temperature / RH
  heat_index_c     <- NOAA formula, same code as training
  spo2, acc xyz, gyro xyz <- training mean (standardized value 0 = "no information").
                      The model's weights on these 7 inputs are ~0 (|w| <= 0.08).
  motion_intensity_g <- from work/rest: rest = 0.02 g, treadmill work = 0.30 g
                      (the simulator's values for rest / moderate work);
                      sensitivity: work = 0.12 g, 0.55 g, and "unknown" (training mean)
  trend features   <- common.temporal_features, same rules as the ESP32

Ground truth:
  1. PSI label, computed exactly like the training labels (Moran 1998, Tre0 = 36.9 °C,
     HR0 = median HR of the first 10 minutes of seated rest), target = worst class of
     the next 10 minutes. Sensitivity: individual Tre0 (first-10-min median core).
  2. The REAL end of the trial: stopped for thermal intolerance (event 2) or because
     core reached 39.5 °C (event 3). This is not heat stroke, but it is the closest
     real "the person had to stop" event in the data.

Run:  python -I src/evaluate_prospie.py    (-I: the xlsx is a downloaded file)
Outputs: artifacts/prospie_evaluation.json, artifacts/prospie_*.png,
         data/processed/prospie_minutes.csv (the extracted per-minute table)
"""
import datetime
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import CLASSES, FEATURES, alert_levels, heat_index_c, temporal_features  # noqa: E402
from train import metrics, session_lead, standardize  # noqa: E402

XLSX = ROOT / "data" / "external" / "prospie" / "prospie_open_access_V3.xlsx"
CACHE = ROOT / "data" / "processed" / "prospie_minutes.csv"
ART = ROOT / "artifacts"
# After src/retrain_prospie.py --deliver, the delivered model has SEEN PROSPIE, so judging it here would be
# in-sample. This script therefore always evaluates the synthetic-only model (v2), kept in v2_synthetic_only/.
# Honest numbers for the retrained model: artifacts/retrain_prospie.json (held-out participants).
MODEL_DIR = ART / "v2_synthetic_only" if (ART / "v2_synthetic_only").exists() else ART
PSI_CUTS = [3.0, 5.0, 7.0]
GAP_MAX = 10              # minutes; longer gaps are not interpolated
MOTION = {"rest": 0.02, "work": 0.30}
MOTION_VARIANTS = {"work_0.30g (main)": 0.30, "work_0.12g": 0.12, "work_0.55g": 0.55, "unknown (train mean)": None}

# column index in the "Data" sheet -> (our name, header text in row 0 or row 1 to verify the mapping)
COLS = {0: ("condition", "Condition"), 1: ("time", "Time"), 2: ("event", "Activity code"),
        3: ("participant", "Participant"), 13: ("humidity_pct", "Humidity"), 14: ("ambient_temp_c", "Temp"),
        20: ("workrest", "workrest"), 22: ("speed_kmh", "Speedkm.hr-1"), 29: ("core_c", "Corerectal"),
        37: ("skin_lower_arm_c", "lower arm"), 45: ("hr_bpm", "HR"), 46: ("hr_type", "HRtype")}


# ---------------------------------------------------------------- loading
def extract():
    import openpyxl
    wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
    ws = [w for w in wb.worksheets if w.title.strip() == "Data"][0]
    rows = ws.iter_rows(values_only=True)
    h0, h1 = next(rows), next(rows)
    for i, (_, head) in COLS.items():
        found = [str(v).strip() for v in (h0[i], h1[i]) if v is not None]
        assert head in found, f"column {i}: expected {head!r}, found {found}"
    data = [[r[i] for i in COLS] for r in rows if r[0] is not None]
    df = pd.DataFrame(data, columns=[v[0] for v in COLS.values()])
    t = df.pop("time")
    assert all(isinstance(v, datetime.time) for v in t)
    df.insert(2, "minute", [v.hour * 60 + v.minute for v in t])
    df = df.replace(9999, np.nan)                       # 9999 = missing (Key sheet)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE, index=False)
    return df


def load():
    return pd.read_csv(CACHE) if CACHE.exists() else extract()


def fill(s):
    """Linear interpolation inside the trial, only across gaps <= GAP_MAX minutes."""
    out = s.interpolate(limit_area="inside")
    gap = s.isna().groupby(s.notna().cumsum()).transform("sum")
    out[s.isna() & (gap > GAP_MAX)] = np.nan
    return out.ffill(limit=GAP_MAX).bfill(limit=GAP_MAX)


def build_trials(df, scaler, work_motion=MOTION["work"], individual_tre0=False):
    mean = dict(zip(scaler["features"], scaler["mean"]))
    trials, skipped = [], []
    for (cond, pid), g in df.sort_values("minute").groupby(["condition", "participant"]):
        g = g.reset_index(drop=True)
        assert (np.diff(g["minute"]) == 1).all()
        stop_rows = np.flatnonzero(g["event"].isin([2, 3]))
        if len(stop_rows):
            g = g.iloc[:stop_rows[0] + 1].copy()
            outcome = "stopped_intolerance" if g["event"].iloc[-1] == 2 else "stopped_core_39.5"
        else:
            outcome = "completed"
        q = {"hr_measured": float(g["hr_bpm"].notna().mean()),
             "skin_measured": float(g["skin_lower_arm_c"].notna().mean())}
        for c in ["hr_bpm", "skin_lower_arm_c", "ambient_temp_c", "humidity_pct", "core_c"]:
            g[c] = fill(g[c])
        need = ["hr_bpm", "skin_lower_arm_c", "ambient_temp_c", "humidity_pct", "core_c"]
        if g[need].isna().any().any():
            skipped.append({"condition": int(cond), "participant": int(pid), "outcome": outcome,
                            "missing": [c for c in need if g[c].isna().any()]})
            continue
        hr, skin = g["hr_bpm"].to_numpy(float), g["skin_lower_arm_c"].to_numpy(float)
        hi = heat_index_c(g["ambient_temp_c"], g["humidity_pct"])
        x = pd.DataFrame({"heart_rate_bpm": hr, "spo2_pct": mean["spo2_pct"], "skin_temp_c": skin,
                          "ambient_temp_c": g["ambient_temp_c"], "humidity_pct": g["humidity_pct"],
                          "heat_index_c": hi})
        for f in ["acc_x_g", "acc_y_g", "acc_z_g", "gyro_x_dps", "gyro_y_dps", "gyro_z_dps"]:
            x[f] = mean[f]
        for k, v in temporal_features(hr, skin, hi).items():
            x[k] = v
        work = g["workrest"].to_numpy() == 1
        x["motion_intensity_g"] = mean["motion_intensity_g"] if work_motion is None else \
            np.where(work, work_motion, MOTION["rest"])

        rest0 = g["minute"] < 10
        hr0 = float(np.median(hr[rest0]))
        tre0 = float(np.median(g["core_c"][rest0])) if individual_tre0 else 36.9
        core = g["core_c"].to_numpy(float)
        psi = np.clip(5 * (core - tre0) / (39.5 - tre0) + 5 * (hr - hr0) / (180 - hr0), 0, 10)
        now = np.where(core >= 40.0, 3, np.digitize(psi, PSI_CUTS))
        T = len(now)
        future = np.array([now[t:min(T, t + 11)].max() for t in range(T)])
        x.insert(0, "minute", g["minute"].to_numpy())
        x.insert(0, "session_id", f"c{int(cond)}_p{int(pid)}")
        x["label_now_id"], x["label_id"], x["psi"], x["core_c"] = now, future, psi, core
        x["workrest"], x["event"] = g["workrest"].to_numpy(), g["event"].to_numpy()
        trials.append({"id": f"c{int(cond)}_p{int(pid)}", "condition": int(cond), "participant": int(pid),
                       "outcome": outcome, "hr0": hr0, "tre0": tre0, **q, "x": x})
    return trials, skipped


# ---------------------------------------------------------------- model
def predict(X):
    """Probabilities from the delivered TFLite model (checked against the exported weights)."""
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path=str(MODEL_DIR / "heat_stroke_model.tflite"))
    i_d, o_d = interp.get_input_details()[0], interp.get_output_details()[0]
    interp.resize_tensor_input(i_d["index"], [len(X), len(FEATURES)])
    interp.allocate_tensors()
    interp.set_tensor(i_d["index"], X.astype(np.float32))
    interp.invoke()
    P = interp.get_tensor(o_d["index"]).astype(np.float64)
    w = json.loads((MODEL_DIR / "lr_weights.json").read_text())
    z = X.astype(np.float64) @ np.array(w["coef"]).T + np.array(w["intercept"])
    Pn = np.exp(z - z.max(1, keepdims=True))
    Pn /= Pn.sum(1, keepdims=True)
    assert np.abs(P - Pn).max() < 1e-4
    return P


def run(trials, scaler, cfg):
    for t in trials:
        X = standardize(t["x"], FEATURES, scaler)
        t["P"] = predict(X)
        t["level"] = alert_levels(t["P"], cfg)
    return trials


# ---------------------------------------------------------------- evaluation
def stop_lead(level):
    """Minutes the alarm (>= HIGH_RISK) had been on continuously at the stop minute (0 = off)."""
    alarm = level >= 2
    n = 0
    for a in alarm[::-1]:
        if not a:
            break
        n += 1
    return n


def evaluate(trials):
    y = np.concatenate([t["x"]["label_id"] for t in trials])
    arg = np.concatenate([t["P"].argmax(1) for t in trials])
    lvl = np.concatenate([t["level"] for t in trials])
    out = {"trials": len(trials), "minutes": int(len(y)),
           "target_class_counts": {c: int((y == k).sum()) for k, c in enumerate(CLASSES)},
           "metrics_model_argmax_vs_next10_PSI": metrics(y, arg),
           "metrics_alert_level_balanced_rule_vs_next10_PSI": metrics(y, lvl)}

    # lead time vs PSI onsets (same definitions as on the synthetic test set)
    lead = {"alarm_before_PSI_DANGER": [], "DANGER_predicted_before_PSI_DANGER": [],
            "alarm_before_PSI_HIGH_RISK": []}
    early = {k: 0 for k in lead}
    quiet = fa = quiet_d = fd = 0
    for t in trials:
        now, minute, lv = t["x"]["label_now_id"].to_numpy(), t["x"]["minute"].to_numpy(), t["level"]
        if now.max() < 2:
            quiet += 1
            fa += int((lv >= 2).any())
        if now.max() < 3:
            quiet_d += 1
            fd += int((lv == 3).any())
        for k, al, onset in [("alarm_before_PSI_DANGER", lv >= 2, 3),
                             ("DANGER_predicted_before_PSI_DANGER", lv == 3, 3),
                             ("alarm_before_PSI_HIGH_RISK", lv >= 2, 2)]:
            v = session_lead(now, minute, al, onset)
            if v == "early":
                early[k] += 1
            elif v is not None:
                lead[k].append(v)
    out["lead_vs_PSI"] = {}
    for k, v in lead.items():
        v = np.array(v)
        out["lead_vs_PSI"][k] = {"n": int(len(v)), "onset_before_min20_not_judged": early[k]} if not len(v) else {
            "n": int(len(v)), "onset_before_min20_not_judged": early[k],
            "pct_10min_or_more": float((v >= 10).mean()), "pct_before_onset": float((v > 0).mean()),
            "pct_late_or_missed": float((v <= 0).mean()), "median_lead_min": float(np.median(v))}
    out["false_alarm_trials"] = {"trials_never_PSI_HIGH_RISK": quiet, "with_alarm": fa,
                                 "trials_never_PSI_DANGER": quiet_d, "with_DANGER_shown": fd}

    # the REAL end of the trial
    stopped = [t for t in trials if t["outcome"] != "completed"]
    done = [t for t in trials if t["outcome"] == "completed"]
    sl = np.array([stop_lead(t["level"]) for t in stopped])
    psi_at_stop = np.array([t["x"]["label_now_id"].iloc[-1] for t in stopped])
    out["real_stops"] = {
        "stopped_trials": len(stopped),
        "by_reason": {r: sum(t["outcome"] == r for t in stopped) for r in ["stopped_intolerance", "stopped_core_39.5"]},
        "alarm_on_at_stop": float((sl > 0).mean()) if len(sl) else None,
        "alarm_on_10min_or_more_before_stop": float((sl >= 10).mean()) if len(sl) else None,
        "median_alarm_minutes_before_stop": float(np.median(sl)) if len(sl) else None,
        "DANGER_shown_at_stop": float(np.mean([t["level"][-1] == 3 for t in stopped])) if stopped else None,
        "PSI_class_at_stop_counts": {c: int((psi_at_stop == k).sum()) for k, c in enumerate(CLASSES)},
        "completed_trials": len(done),
        "completed_with_any_alarm": float(np.mean([(t["level"] >= 2).any() for t in done])) if done else None,
        "pct_minutes_alarm_completed": float(np.mean(np.concatenate([t["level"] >= 2 for t in done]))) if done else None,
        "pct_minutes_alarm_stopped": float(np.mean(np.concatenate([t["level"] >= 2 for t in stopped]))) if stopped else None,
    }
    # Does the alarm SEPARATE trials that had to stop from trials that finished?
    # Compare the last minute of every trial (stopped: the stop; completed: the planned end, still walking).
    if stopped and done:
        from sklearn.metrics import roc_auc_score
        p_end = np.array([t["P"][-1, 2:].sum() for t in stopped + done])
        is_stop = np.r_[np.ones(len(stopped)), np.zeros(len(done))]
        out["real_stops"] |= {
            "completed_alarm_on_at_planned_end": float(np.mean([t["level"][-1] >= 2 for t in done])),
            "completed_alarm_on_10min_or_more_at_end": float(np.mean([stop_lead(t["level"]) >= 10 for t in done])),
            "AUC_last_minute_P_alarm_stopped_vs_completed": float(roc_auc_score(is_stop, p_end)),
        }
    return out


def plots(trials, ev, tag):
    cm = np.array(ev["metrics_alert_level_balanced_rule_vs_next10_PSI"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    rate = cm / cm.sum(1, keepdims=True).clip(1)
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n{rate[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if rate[i, j] > 0.6 else "#222")
    ax.set_xticks(range(4), CLASSES, fontsize=8)
    ax.set_yticks(range(4), CLASSES, fontsize=8)
    ax.set_xlabel("alert level shown (balanced rule)")
    ax.set_ylabel("true: worst PSI class, next 10 min")
    ax.set_title(f"PROSPIE (real data), {ev['trials']} trials, {ev['minutes']} minutes", fontsize=9)
    fig.tight_layout()
    fig.savefig(ART / f"prospie_confusion_matrix{tag}.png", dpi=150)
    plt.close(fig)

    # every stopped trial: alert level over the last 60 minutes, aligned on the stop
    stopped = sorted([t for t in trials if t["outcome"] != "completed"], key=lambda t: t["id"])
    if not stopped:
        return
    W = 60
    img = np.full((len(stopped), W), np.nan)
    for r, t in enumerate(stopped):
        lv = t["level"][-W:]
        img[r, W - len(lv):] = lv
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#d9ead3", "#fff2cc", "#f6b26b", "#cc0000"])
    fig, ax = plt.subplots(figsize=(7, 0.16 * len(stopped) + 1.4))
    ax.imshow(np.ma.masked_invalid(img), aspect="auto", cmap=cmap, vmin=-0.5, vmax=3.5,
              extent=[-W + 0.5, 0.5, len(stopped) - 0.5, -0.5], interpolation="nearest")
    ax.axvline(-10, color="#333", lw=1, ls="--")
    ax.set_yticks(range(len(stopped)),
                  [f"{t['id']} {'core' if t['outcome'] == 'stopped_core_39.5' else 'intol.'}" for t in stopped],
                  fontsize=6)
    ax.set_xlabel("minutes before the trial was stopped (dashed line = 10 min)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(k)) for k in range(4)]
    ax.legend(handles, CLASSES, ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1 - 1.2 / len(stopped)),
              frameon=False)
    rs = ev["real_stops"]
    ax.set_title("Alert level before each real stop (PROSPIE). Alarm on at the end: "
                 f"stopped {rs['alarm_on_at_stop']:.0%} | completed trials {rs['completed_alarm_on_at_planned_end']:.0%}",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(ART / f"prospie_stopped_trials{tag}.png", dpi=150)
    plt.close(fig)


def summary(ev):
    m = ev["metrics_alert_level_balanced_rule_vs_next10_PSI"]
    a = ev["metrics_model_argmax_vs_next10_PSI"]
    rs = ev["real_stops"]
    lp = ev["lead_vs_PSI"]
    pct = lambda v: "-" if v is None else f"{v:.0%}"
    return {"trials": ev["trials"], "argmax_acc": round(a["accuracy"], 3), "argmax_macroF1": round(a["macro_f1"], 3),
            "alert_acc": round(m["accuracy"], 3), "alert_macroF1": round(m["macro_f1"], 3),
            "alarm_FPR": round(m["alert_level_HIGH_RISK_or_DANGER"]["FPR"], 3),
            "alarm_FNR": round(m["alert_level_HIGH_RISK_or_DANGER"]["FNR"], 3),
            "HR_lead10": pct(lp["alarm_before_PSI_HIGH_RISK"].get("pct_10min_or_more")),
            "DZ_lead10": pct(lp["alarm_before_PSI_DANGER"].get("pct_10min_or_more")),
            "stop_alarm_on": pct(rs["alarm_on_at_stop"]), "stop_alarm10": pct(rs["alarm_on_10min_or_more_before_stop"]),
            "completed_any_alarm": pct(rs["completed_with_any_alarm"]),
            "completed_alarm_at_end": pct(rs.get("completed_alarm_on_at_planned_end")),
            "AUC_stop_vs_completed": round(rs.get("AUC_last_minute_P_alarm_stopped_vs_completed", float("nan")), 3)}


def main():
    scaler = json.loads((ART / "scaler.json").read_text())
    cfg = json.loads((MODEL_DIR / "alert_config.json").read_text())
    df = load()
    trials, skipped = build_trials(df, scaler)
    trials = run(trials, scaler, cfg)
    dense = [t for t in trials if t["hr_measured"] >= 0.9 and t["skin_measured"] >= 0.9]
    dense_ids = {t["id"] for t in dense}

    res = {"source": "PROSPIE open access V3 (CC BY-NC 4.0); see docs/DATA_SOURCE.md",
           "model": f"{MODEL_DIR.relative_to(ROOT).as_posix()}: heat_stroke_model.tflite + alert_config.json (trained on synthetic data only) + artifacts/scaler.json",
           "alert_rule": cfg,
           "mapping": {"skin_temp_c": "lower-arm skin (iButton)", "spo2/acc/gyro": "training mean (not in PROSPIE)",
                       "motion_intensity_g": MOTION, "interpolation_gap_max_min": GAP_MAX,
                       "PSI": "Moran 1998, Tre0=36.9 (as training), HR0 = median HR of minutes 0-9"},
           "raw": {"rows": int(len(df)), "trials": int(df.groupby(["condition", "participant"]).ngroups),
                   "participants": int(df["participant"].nunique())},
           "trials_skipped_unfillable_gaps": skipped,
           "cohorts": {}}
    res["cohorts"]["main_HR_and_skin_measured_90pct"] = evaluate(dense)
    res["cohorts"]["all_usable_trials"] = evaluate(trials)

    # sensitivity: motion mapping, PSI baseline
    sens = {}
    for name, wm in MOTION_VARIANTS.items():
        tr, _ = build_trials(df, scaler, work_motion=wm)
        tr = run(tr, scaler, cfg)
        sens[f"motion: {name}"] = summary(evaluate([t for t in tr if t["hr_measured"] >= 0.9 and t["skin_measured"] >= 0.9]))
    tr, _ = build_trials(df, scaler, individual_tre0=True)
    tr = run(tr, scaler, cfg)
    sens["labels: individual Tre0"] = summary(evaluate([t for t in tr if t["hr_measured"] >= 0.9 and t["skin_measured"] >= 0.9]))
    res["sensitivity_main_cohort"] = sens

    res["per_trial"] = [{k: t[k] for k in ["id", "condition", "participant", "outcome", "hr0", "hr_measured",
                                             "skin_measured"]}
                        | {"minutes": len(t["level"]), "max_PSI_class": int(t["x"]["label_now_id"].max()),
                           "max_alert": int(t["level"].max()), "alarm_minutes_at_stop": stop_lead(t["level"]),
                           "in_main_cohort": t["id"] in dense_ids} for t in trials]
    (ART / "prospie_evaluation.json").write_text(json.dumps(res, indent=2))
    plots(dense, res["cohorts"]["main_HR_and_skin_measured_90pct"], "")

    for k, ev in res["cohorts"].items():
        print(f"== {k}:", json.dumps(summary(ev)))
        print("   real stops:", json.dumps(ev["real_stops"]))
        print("   lead vs PSI:", json.dumps(ev["lead_vs_PSI"]))
        print("   false alarm trials:", json.dumps(ev["false_alarm_trials"]))
        print("   target counts:", ev["target_class_counts"])
    print("skipped:", skipped)
    for k, v in sens.items():
        print(f"   {k:28s}", json.dumps(v))


if __name__ == "__main__":
    main()
