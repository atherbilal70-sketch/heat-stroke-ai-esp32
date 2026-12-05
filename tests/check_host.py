"""Compile tests/host_test.cpp and check the ESP32 C code against the Python pipeline.

For every complete test session (no minute dropped by preprocessing) the C code
receives raw sensor samples minute by minute, exactly like on the device, and must
reproduce:
  - the 17 standardized inputs (incl. the 10/60-minute history features)
  - the TFLite probabilities
  - the alert level of the tuned decision rule (common.alert_levels, artifacts/alert_config.json)
  - and, on 5,000 random probability vectors, every branch of the decision rule
Plus edge cases: a minute without valid HR, a minute without valid SHT41 data,
and a minute with a dead MPU6050.

Run:  python tests/check_host.py   (needs: pip install ziglang)
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import FEATURES, alert_levels, raw_levels  # noqa: E402

EXE = ROOT / "tests" / "host_test.exe"
SENSOR = ["heart_rate_bpm", "spo2_pct", "skin_temp_c", "ambient_temp_c", "humidity_pct"]

subprocess.run([sys.executable, "-m", "ziglang", "c++", "-O2", "-o", str(EXE),
                str(ROOT / "tests" / "host_test.cpp")], check=True)


def fmt(vals):
    return " ".join("nan" if np.isnan(v) else f"{v:.6f}" for v in vals)


def minute_samples(row):
    """Two samples whose averages / latest values / |acc| std reproduce the row."""
    base = row[SENSOR].to_numpy(float)
    a = row[["acc_x_g", "acc_y_g", "acc_z_g"]].to_numpy(float)
    g = row[["gyro_x_dps", "gyro_y_dps", "gyro_z_dps"]].to_numpy(float)
    m, sd = np.linalg.norm(a), row["motion_intensity_g"]
    a1 = a * (m + 2.0 * sd) / m                       # |a1| = m + 2sd, |a| = m -> population std = sd
    assert np.all(np.abs(a1) <= 4.0)
    return [f"S {fmt(np.r_[base, a1, g])}", f"S {fmt(np.r_[base, a, g])}", "M"]


test = pd.read_csv(ROOT / "data" / "processed" / "test_raw.csv")
sessions = [g.sort_values("minute") for _, g in test.groupby("session_id")
            if (g["minute"].to_numpy() == np.arange(len(g))).all()]
lines, expect = [], []
for g in sessions:
    lines.append("R")
    for _, row in g.iterrows():
        lines += minute_samples(row)
    expect.append(g)
expect = pd.concat(expect, ignore_index=True)

# edge cases (new session): normal minute, HR missing, SHT41 invalid, MPU6050 dead
ok_row = expect.iloc[0]
nan3 = [np.nan] * 3
lines += ["R", *minute_samples(ok_row),
          f"S {fmt(np.r_[np.nan, ok_row[SENSOR[1:]].to_numpy(float), [0, 0, 1], [0, 0, 0]])}", "M",
          f"S {fmt(np.r_[ok_row[SENSOR[:3]].to_numpy(float), [np.nan, 130.0], [0, 0, 1], [0, 0, 0]])}", "M",
          f"S {fmt(np.r_[ok_row[SENSOR].to_numpy(float), nan3, nan3])}", "M"]

out = subprocess.run([str(EXE)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout
res = np.array([[float(t) for t in line.split()] for line in out.strip().splitlines()])
n = len(expect)
assert len(res) == n + 4, (len(res), n)
status, level, xc, pc = res[:n, 0], res[:n, 1], res[:n, 2:2 + len(FEATURES)], res[:n, 2 + len(FEATURES):]

sc = json.loads((ROOT / "artifacts" / "scaler.json").read_text())
xpy = ((expect[FEATURES].to_numpy() - np.array(sc["mean"])) / np.array(sc["std"])).astype(np.float32)

interp = tf.lite.Interpreter(model_path=str(ROOT / "artifacts" / "heat_stroke_model.tflite"))
interp.allocate_tensors()
i_d, o_d = interp.get_input_details()[0], interp.get_output_details()[0]
ptfl = np.zeros((n, 4))
for k, row in enumerate(xpy):
    interp.set_tensor(i_d["index"], row[None])
    interp.invoke()
    ptfl[k] = interp.get_tensor(o_d["index"])[0]
cfg = json.loads((ROOT / "artifacts" / "alert_config.json").read_text())
lvl_py = np.concatenate([alert_levels(ptfl[(expect["session_id"] == s).to_numpy()], cfg)
                         for s in expect["session_id"].unique()])

# decision rule alone on random probability sequences (dwell in regimes so confirm/downgrade trigger)
rng = np.random.default_rng(0)
alpha = np.array([[8, 2, 1, 1], [2, 8, 1, 1], [1, 2, 6, 2], [1, 1, 3, 6]], float)
regime = np.repeat(rng.integers(0, 4, 500), 10)
Prand = np.array([rng.dirichlet(alpha[r]) for r in regime]).astype(np.float32)
p_lines = [f"{a:.7f} {b:.7f} {c:.7f} {d:.7f}" for a, b, c, d in Prand]
out_p = subprocess.run([str(EXE)], input="".join(f"P {ln}\n" for ln in p_lines),
                       capture_output=True, text=True, check=True).stdout
rp = np.array([[int(t) for t in line.split()] for line in out_p.strip().splitlines()])
# same float32 values the C code parsed
Pr = np.array([[float(np.float32(t)) for t in ln.split()] for ln in p_lines])
rule_raw_ok = (rp[:, 0] == raw_levels(Pr, cfg)).mean()
rule_lvl_ok = (rp[:, 1] == alert_levels(Pr, cfg)).mean()

d_x = np.abs(xc - xpy).max(axis=0)
print(f"sessions / minutes replayed     : {len(sessions)} / {n}")
print("all minutes status OK           :", bool((status == 0).all()))
print("max |x_C - x_Python| per input  :", dict(zip(FEATURES, np.round(d_x, 5))))
print("prob max |C - TFLite|           :", np.abs(pc - ptfl).max())
print("class agreement C vs TFLite     :", (pc.argmax(1) == ptfl.argmax(1)).mean())
print("alert level agreement (sessions):", (level == lvl_py).mean())
print("decision rule, 5000 random mins :", f"raw {rule_raw_ok:.4f}  level {rule_lvl_ok:.4f}",
      "| levels seen:", np.bincount(rp[:, 1], minlength=4).tolist())
edge = res[n:, 0].astype(int).tolist()
mpu_dead_motion = res[n + 3, 2 + 6:2 + 12]
print("edge cases status               :", edge, "expected [0, 1, 2, 0]")
print("dead MPU -> motion inputs == 0  :", np.round(mpu_dead_motion, 6).tolist())
ok = ((status == 0).all() and d_x.max() < 2e-3 and np.abs(pc - ptfl).max() < 1e-3
      and (level == lvl_py).mean() > 0.999 and edge == [0, 1, 2, 0] and np.abs(mpu_dead_motion).max() < 1e-5
      and rule_raw_ok > 0.999 and rule_lvl_ok > 0.999)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
