"""Generate the SYNTHETIC time-series heat-strain dataset (see docs/DATA_SOURCE.md).

This is NOT real patient data. Each SESSION simulates one worker wearing the
device for up to 4 hours, minute by minute:
  - the air temperature follows the daily curve (coolest 06:00, hottest 15:00),
    the worker works in blocks, rests in the shade, and may drink at breaks;
  - a first-order physiological model gives the TRUE core temperature and HR;
  - the CURRENT strain class comes from the Physiological Strain Index
    (PSI, Moran et al. 1998) on those true values (+ core >= 40 °C -> DANGER);
  - the TARGET label is the HIGHEST class over the NEXT 10 MINUTES
    (minutes t .. t+10), so the model learns to warn early;
  - the device readings (1-minute averages + sensor noise) and the trend
    features the ESP32 computes from its own history are produced;
  - a session stops 15 minutes after DANGER starts (the worker would be treated);
  - a small share of sensor faults and duplicate rows is injected.

Run:  python src/generate_dataset.py
Output: data/heat_stroke_dataset_raw.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common import BASE_FEATURES, CLASSES, FEATURES, HORIZON_MIN, heat_index_c, temporal_features

SEED = 42
N_SESSIONS = 800
T_MAX = 240                       # minutes kept per session
T_SIM = T_MAX + HORIZON_MIN       # simulated, so every kept minute has a full 10-minute future
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "heat_stroke_dataset_raw.csv"

PSI_CUTS = [3.0, 5.0, 7.0]        # NORMAL <3 | CAUTION 3-5 | HIGH_RISK 5-7 | DANGER >=7
CORE_HEATSTROKE_C = 40.0
ACC_SD = np.array([0.02, 0.12, 0.30, 0.55])      # g, by activity level
GYRO_SD = np.array([3.0, 25.0, 60.0, 110.0])     # deg/s
HR_WORK = np.array([5.0, 20.0, 40.0, 60.0])      # BPM above rest
MET = np.array([0.2, 0.5, 0.9, 1.3])             # metabolic factor
TAU_CORE = 40.0                                  # min, core temperature time constant
TAU_HR = 3.0                                     # min, HR response to a change of work


def daily_curve(hour):
    """0 at 06:00, 1 at 15:00, back towards 0 at midnight."""
    up = 0.5 * (1.0 - np.cos(np.pi * np.clip(hour - 6.0, 0.0, 9.0) / 9.0))
    down = 0.5 * (1.0 + np.cos(np.pi * np.clip(hour - 15.0, 0.0, 9.0) / 9.0))
    return np.where(hour <= 15.0, up, down)


def simulate(rng):
    n = N_SESSIONS
    # ---------- per-session (worker + day) ----------
    tmax = rng.uniform(26.0, 51.0, n)
    tmin = tmax - rng.uniform(8.0, 14.0, n)
    start_h = rng.uniform(6.0, 13.0, n)
    rh_base = rng.normal(62.0, 10.0, n)
    job = rng.choice([1, 2, 3], n, p=[0.3, 0.4, 0.3])
    accl = rng.random(n) < 0.6
    drinks = rng.random(n) < 0.7
    hydration = rng.beta(6.0, 2.0, n)
    age = rng.uniform(18.0, 60.0, n)
    hr_rest = np.clip(rng.normal(70.0, 8.0, n), 50.0, 95.0)
    hr_gain = 1.0 + rng.normal(0.0, 0.1, n)
    tsk_off = rng.normal(0.0, 0.3, n)
    break_every = rng.uniform(45.0, 120.0, n)
    break_len = rng.uniform(10.0, 20.0, n)
    tc = 36.9 + rng.normal(0.0, 0.1, n)
    hr_work = np.zeros(n)

    cols = {k: np.zeros((n, T_SIM)) for k in
            ["ta", "rh", "tc", "hr", "tsk", "spo2", "act", "hyd", "brk"]}
    for t in range(T_SIM):
        hour = start_h + t / 60.0
        in_break = (t % break_every) >= (break_every - break_len)
        break_start = in_break & ~((max(t - 1, 0) % break_every) >= (break_every - break_len))
        hydration = np.where(break_start & drinks, np.minimum(1.0, hydration + 0.35), hydration)

        ta = tmin + (tmax - tmin) * daily_curve(hour) + rng.normal(0.0, 0.3, n) - 2.0 * in_break  # shade
        rh = np.clip(rh_base - 1.1 * (ta - 20.0), 5.0, 95.0)
        act = np.where(in_break, 0, np.where(rng.random(n) < 0.1, job - 1, job))

        hi = heat_index_c(ta, rh)
        load = np.clip(hi - 27.0, 0.0, None) / 10.0
        met = MET[act]
        d_eq = (0.3 * met + 0.8 * load * (0.5 + met)) * np.where(accl, 1.0, 1.25) * (1.0 + 0.8 * (1.0 - hydration))
        tc_eq = 36.9 + d_eq + np.where(tc > 39.6, 1.5, 0.0)      # thermoregulation starts failing
        tc = tc + (tc_eq - tc) / TAU_CORE + rng.normal(0.0, 0.01, n)
        tc = np.clip(tc, 36.3, 42.0)
        hydration = np.clip(hydration - 0.0007 * (met + load), 0.0, 1.0)

        hr_work += (HR_WORK[act] * hr_gain - hr_work) / TAU_HR
        hr = hr_rest + hr_work + 30.0 * np.clip(tc - 37.0, 0.0, None) \
            + 10.0 * (1.0 - hydration) + rng.normal(0.0, 2.0, n)
        hr = np.minimum(hr, 220.0 - age)
        tsk = np.clip(32.5 + 0.22 * (ta - 25.0) + 0.55 * (tc - 37.0) + tsk_off + rng.normal(0.0, 0.15, n), 28.0, 41.0)
        spo2 = np.clip(98.0 - 0.3 * act - 1.2 * np.clip(tc - 38.5, 0.0, None) + rng.normal(0.0, 0.4, n), 85.0, 100.0)

        for k, v in [("ta", ta), ("rh", rh), ("tc", tc), ("hr", hr), ("tsk", tsk), ("spo2", spo2),
                     ("act", act), ("hyd", hydration), ("brk", in_break)]:
            cols[k][:, t] = v

    # ---------- labels ----------
    psi = 5.0 * (cols["tc"] - 36.9) / (39.5 - 36.9) + 5.0 * (cols["hr"] - hr_rest[:, None]) / (180.0 - hr_rest[:, None])
    psi = np.clip(psi, 0.0, 10.0)
    now = np.digitize(psi, PSI_CUTS)
    now = np.where(cols["tc"] >= CORE_HEATSTROKE_C, 3, now)
    future = np.stack([now[:, t:t + HORIZON_MIN + 1].max(axis=1) for t in range(T_MAX)], axis=1)

    # ---------- device readings (1-minute averages) ----------
    m_hr = cols["hr"] + rng.normal(0.0, 2.0, cols["hr"].shape)
    m_spo2 = np.clip(cols["spo2"] + rng.normal(0.0, 0.8, cols["hr"].shape), 70.0, 100.0)
    m_tsk = cols["tsk"] + rng.normal(0.0, 0.2, cols["hr"].shape)
    m_ta = cols["ta"] + rng.normal(0.0, 0.2, cols["hr"].shape)
    m_rh = np.clip(cols["rh"] + rng.normal(0.0, 1.8, cols["hr"].shape), 0.0, 100.0)
    m_hi = heat_index_c(m_ta, m_rh)

    rows = []
    for s in range(n):
        danger = np.flatnonzero(now[s, :T_MAX] == 3)
        end = min(T_MAX, danger[0] + 15) if len(danger) else T_MAX
        act = cols["act"][s, :end].astype(int)
        g = rng.normal(size=(end, 3))
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        acc = np.clip(g + rng.normal(size=(end, 3)) * ACC_SD[act][:, None], -4.0, 4.0)
        gyro = np.clip(rng.normal(size=(end, 3)) * GYRO_SD[act][:, None], -500.0, 500.0)
        motion = ACC_SD[act] * rng.uniform(0.7, 1.3, end)
        tf = temporal_features(m_hr[s, :end], m_tsk[s, :end], m_hi[s, :end])
        df = pd.DataFrame({
            "session_id": s, "minute": np.arange(end),
            "heart_rate_bpm": m_hr[s, :end], "spo2_pct": m_spo2[s, :end], "skin_temp_c": m_tsk[s, :end],
            "ambient_temp_c": m_ta[s, :end], "humidity_pct": m_rh[s, :end], "heat_index_c": m_hi[s, :end],
            "acc_x_g": acc[:, 0], "acc_y_g": acc[:, 1], "acc_z_g": acc[:, 2],
            "gyro_x_dps": gyro[:, 0], "gyro_y_dps": gyro[:, 1], "gyro_z_dps": gyro[:, 2],
            **tf, "motion_intensity_g": motion,
            "label_id": future[s, :end],
            "label_now_id": now[s, :end],
            "meta_core_temp_c": cols["tc"][s, :end], "meta_psi": psi[s, :end],
            "meta_activity": act, "meta_hydration": cols["hyd"][s, :end],
            "meta_break": cols["brk"][s, :end].astype(int),
        })
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    df.insert(df.columns.get_loc("label_now_id"), "label", [CLASSES[i] for i in df["label_id"]])
    return df[["session_id", "minute"] + FEATURES + [c for c in df.columns if c.startswith("label")]
              + [c for c in df.columns if c.startswith("meta_")]]


def inject_faults(df, rng):
    """Simulate real sensor problems: missing values, impossible values, duplicates."""
    df = df.copy()
    n = len(df)
    sensor_cols = ["heart_rate_bpm", "spo2_pct", "skin_temp_c", "ambient_temp_c", "humidity_pct"]
    idx = rng.choice(n, int(0.01 * n), replace=False)
    for i, c in zip(idx, rng.choice(sensor_cols, len(idx))):
        df.at[i, c] = np.nan
    bad = {"heart_rate_bpm": 0.0, "spo2_pct": -999.0, "skin_temp_c": 1037.55,
           "ambient_temp_c": -45.0, "humidity_pct": 130.0}
    idx = rng.choice(n, int(0.005 * n), replace=False)
    for i, c in zip(idx, rng.choice(list(bad), len(idx))):
        df.at[i, c] = bad[c]
    dup = df.iloc[rng.choice(n, int(0.005 * n), replace=False)]
    return pd.concat([df, dup], ignore_index=True).sort_values(["session_id", "minute"], kind="stable") \
        .reset_index(drop=True)


def main():
    rng = np.random.default_rng(SEED)
    df = inject_faults(simulate(rng), rng)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, float_format="%.4f")
    print(f"wrote {OUT}  rows={len(df)}  sessions={df['session_id'].nunique()}")
    print("target (worst of next 10 min):\n", df["label"].value_counts().reindex(CLASSES))
    reached = df.groupby("session_id")["label_now_id"].max().value_counts().sort_index()
    print("sessions by worst class reached:", {CLASSES[k]: int(v) for k, v in reached.items()})


if __name__ == "__main__":
    main()
