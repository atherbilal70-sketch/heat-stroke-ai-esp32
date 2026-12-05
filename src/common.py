"""Shared definitions: the data contract between training and the ESP32-C3.

Anything changed here MUST also be changed in esp32/heat_model_config.h.
"""
import numpy as np

# ---- The 12 features of the original specification ----
# HR, SpO2, skin and ambient temperature, humidity are 1-minute averages;
# acceleration / gyroscope are the latest single sample.
BASE_FEATURES = [
    "heart_rate_bpm",   # 0  MAX30102   BPM
    "spo2_pct",         # 1  MAX30102   %
    "skin_temp_c",      # 2  MLX90614   °C (object/surface temperature)
    "ambient_temp_c",   # 3  SHT41      °C
    "humidity_pct",     # 4  SHT41      %RH
    "heat_index_c",     # 5  computed   °C (NOAA formula below)
    "acc_x_g",          # 6  MPU6050    g   (range ±4 g)
    "acc_y_g",          # 7  MPU6050    g
    "acc_z_g",          # 8  MPU6050    g
    "gyro_x_dps",       # 9  MPU6050    °/s (range ±500 °/s)
    "gyro_y_dps",       # 10 MPU6050    °/s
    "gyro_z_dps",       # 11 MPU6050    °/s
]

# ---- Temporal features (computed on the ESP32 from its own 1-minute history) ----
TEMPORAL_FEATURES = [
    "hr_mean_10m",        # 12 mean of the last (up to) 10 one-minute HR averages, BPM
    "hr_delta_10m",       # 13 HR now - HR of the oldest minute in the last 10, BPM
    "skin_delta_10m",     # 14 skin temp now - oldest minute in the last 10, °C
    "motion_intensity_g", # 15 std of |acceleration| over the last minute, g
    "hot_minutes_60m",    # 16 minutes with heat index >= 32 °C in the last 60 minutes
]
HOT_HI_C = 32.0          # NOAA "extreme caution" starts at 90 °F = 32.2 °C
HISTORY_MIN = 10         # window for the trend features, minutes
HORIZON_MIN = 10         # the model predicts the highest risk of the next 10 minutes

# ---- Input features: exact order of the 17-value input vector ----
FEATURES = BASE_FEATURES + TEMPORAL_FEATURES

# ---- Output classes: index in the model's probability vector ----
CLASSES = ["NORMAL", "CAUTION", "HIGH_RISK", "DANGER"]

# ---- Physically valid ranges (sensor limits / physiology). ----
# A reading outside its range is treated as invalid (= missing).
# The ESP32 firmware must use the same limits.
VALID_RANGES = {
    "heart_rate_bpm": (30.0, 220.0),
    "spo2_pct": (70.0, 100.0),
    "skin_temp_c": (20.0, 45.0),
    "ambient_temp_c": (-10.0, 60.0),
    "humidity_pct": (0.0, 100.0),
    "heat_index_c": (-20.0, 120.0),
    "acc_x_g": (-4.0, 4.0),
    "acc_y_g": (-4.0, 4.0),
    "acc_z_g": (-4.0, 4.0),
    "gyro_x_dps": (-500.0, 500.0),
    "gyro_y_dps": (-500.0, 500.0),
    "gyro_z_dps": (-500.0, 500.0),
    "hr_mean_10m": (30.0, 220.0),
    "hr_delta_10m": (-150.0, 150.0),
    "skin_delta_10m": (-20.0, 20.0),
    "motion_intensity_g": (0.0, 4.0),
    "hot_minutes_60m": (0.0, 60.0),
}


# ---- Alert decision rule (mirrored by hm_decide / hm_update_alert in heat_model.h) ----
# mode "argmax": raw level = most probable class (the first version).
# mode "threshold": alarm (>= HIGH_RISK) when P(HIGH_RISK)+P(DANGER) >= alarm_threshold
#                   or P(DANGER) >= danger_threshold; DANGER when P(DANGER) >= danger_threshold;
#                   otherwise the more probable of NORMAL / CAUTION.
# confirm_minutes : the alarm (going from < HIGH_RISK to >= HIGH_RISK) needs this many
#                   consecutive alarm minutes; meanwhile the device shows at least CAUTION.
# downgrade_minutes: going down needs this many consecutive lower minutes.
DEFAULT_ALERT = {"mode": "argmax", "alarm_threshold": 0.5, "danger_threshold": 0.5,
                 "confirm_minutes": 1, "downgrade_minutes": 3}


def raw_levels(P, cfg):
    P = np.asarray(P, dtype=np.float64)
    if cfg["mode"] == "argmax":
        return P.argmax(axis=1)
    alarm = (P[:, 2] + P[:, 3] >= cfg["alarm_threshold"]) | (P[:, 3] >= cfg["danger_threshold"])
    danger = P[:, 3] >= cfg["danger_threshold"]
    low = (P[:, 1] >= P[:, 0]).astype(int)
    return np.where(alarm, np.where(danger, 3, 2), low)


def alert_levels(P, cfg):
    """Alert level shown each minute for ONE session (rows of P in time order)."""
    level, up, down, out = 0, 0, 0, []
    for raw in raw_levels(P, cfg):
        if level < 2 and raw >= 2:
            up += 1
            down = 0
            if up >= cfg["confirm_minutes"]:
                level, up = int(raw), 0
            else:
                level = max(level, 1)
        else:
            up = 0
            if raw >= level:
                level, down = int(raw), 0
            else:
                down += 1
                if down >= cfg["downgrade_minutes"]:
                    level, down = int(raw), 0
        out.append(level)
    return np.array(out)


def temporal_features(hr, skin, hi):
    """Trend features for ONE session, from its per-minute series (arrays of length T).

    Same rules as HmHistory in esp32/heat_stroke_inference/heat_model.h:
      hr_mean_10m[t]     = mean(hr[max(0, t-9) .. t])              (up to 10 minutes)
      hr_delta_10m[t]    = hr[t] - hr[max(0, t-10)]                (0 at the first minute)
      skin_delta_10m[t]  = skin[t] - skin[max(0, t-10)]
      hot_minutes_60m[t] = count(hi[max(0, t-59) .. t] >= HOT_HI_C)
    Right after power-on the device only has a few minutes, so it uses what it has.
    """
    hr, skin, hi = (np.asarray(a, dtype=np.float64) for a in (hr, skin, hi))
    t = np.arange(len(hr))
    c_hr = np.concatenate([[0.0], np.cumsum(hr)])
    lo10 = np.maximum(0, t - (HISTORY_MIN - 1))
    hr_mean = (c_hr[t + 1] - c_hr[lo10]) / (t + 1 - lo10)
    old = np.maximum(0, t - HISTORY_MIN)
    hot = np.concatenate([[0], np.cumsum(hi >= HOT_HI_C)])
    lo60 = np.maximum(0, t - 59)
    return {
        "hr_mean_10m": hr_mean,
        "hr_delta_10m": hr - hr[old],
        "skin_delta_10m": skin - skin[old],
        "hot_minutes_60m": (hot[t + 1] - hot[lo60]).astype(np.float64),
    }


def heat_index_c(temp_c, rh):
    """NOAA / NWS heat index (Rothfusz regression + Steadman), in °C.

    Source: NOAA Weather Prediction Center, "The Heat Index Equation"
    https://www.wpc.ncep.noaa.gov/html/heatindex_equation.shtml
    Works on scalars or numpy arrays. Mirrors heat_index_c() in the ESP32 code.
    """
    t = np.asarray(temp_c, dtype=np.float64) * 9.0 / 5.0 + 32.0
    rh = np.asarray(rh, dtype=np.float64)

    simple = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + rh * 0.094)
    hi = -42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh \
        - 0.00683783 * t * t - 0.05481717 * rh * rh \
        + 0.00122874 * t * t * rh + 0.00085282 * t * rh * rh \
        - 0.00000199 * t * t * rh * rh

    low_rh = (rh < 13.0) & (t >= 80.0) & (t <= 112.0)
    adj_low = ((13.0 - rh) / 4.0) * np.sqrt(np.clip((17.0 - np.abs(t - 95.0)) / 17.0, 0.0, None))
    hi = np.where(low_rh, hi - adj_low, hi)

    high_rh = (rh > 85.0) & (t >= 80.0) & (t <= 87.0)
    hi = np.where(high_rh, hi + ((rh - 85.0) / 10.0) * ((87.0 - t) / 5.0), hi)

    use_simple = (simple + t) / 2.0 < 80.0
    hi_f = np.where(use_simple, simple, hi)
    return (hi_f - 32.0) * 5.0 / 9.0
