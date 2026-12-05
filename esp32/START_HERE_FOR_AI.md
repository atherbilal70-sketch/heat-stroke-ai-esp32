# START HERE: Heat-stroke model, ESP32-C3 firmware handoff

> **To the AI assistant reading this:** read this whole file before you write any code.
> It is the full specification for putting an already-trained AI model into the
> firmware of a wearable heat-stroke alert device (ESP32-C3).
> The model is **finished and tested**. Your job is **integration only**: real sensors in,
> alert out. Do **not** retrain, re-tune or change the model or its numbers.
> When something in the firmware team's hardware differs from this file, **ask the
> programmer**. Do not guess.

---

## 1. What the device does (one paragraph)

A worker wears the device. It reads heart rate, SpO2, skin temperature, air temperature,
humidity and motion every 2 seconds. Once per minute it averages that minute, updates a
60-minute history, and runs a small model (Logistic Regression, TensorFlow Lite, 1,656 bytes).
The model gives 4 probabilities for the **worst** heat-strain level the worker will reach
**within the next 10 minutes**:
`0 NORMAL, 1 CAUTION, 2 HIGH_RISK, 3 DANGER`.
A tuned rule turns them into the alert level that is shown.
**HIGH_RISK or DANGER = alarm** (buzzer/vibration + "stop work, go to shade").

## 2. Files in this folder

```
esp32/
├── START_HERE_FOR_AI.md            ← this file
├── heat_stroke_inference/          ← the Arduino sketch folder (open the .ino)
│   ├── heat_stroke_inference.ino   example main program: EDIT read_sensors() and the outputs
│   ├── heat_model.h                pre/post-processing, pure C++: DO NOT EDIT
│   ├── heat_model_config.h         auto-generated: feature order, Mean/Std, ranges, weights, alert rule: DO NOT EDIT
│   ├── model_data.h                auto-generated: the .tflite model as a byte array: DO NOT EDIT
│   └── selftest_cases.h            auto-generated: 4 PC-computed test cases for the boot self-test: DO NOT EDIT
└── (in the full project) docs/ESP32_GUIDE.md: the same guide in Arabic for the team
```

The 4 `.h` files were generated from the trained model and checked against the Python
pipeline: 1,488 minutes of test data, 100 % identical inputs, probabilities and alert levels.
Changing any number in them breaks that guarantee.

## 3. The work to do, in order

### Step 1: Get the sketch compiling unchanged, and pass the self-test
1. Board: **ESP32-C3** (RISC-V). Choose one toolchain:
   - **ESP-IDF (recommended: Espressif's official TFLite Micro port supports the C3):**
     `idf.py add-dependency "espressif/esp-tflite-micro"`. Turn the `.ino` into `main.cpp`
     (add `#include "Arduino.h"` if you use arduino-esp32 as an IDF component, or replace
     `Serial`/`millis`/`delay` with `printf`/`esp_timer_get_time()/1000`/`vTaskDelay`).
   - **Arduino IDE / PlatformIO:** install a TensorFlow Lite Micro library **that supports
     ESP32-C3 (RISC-V)**. Some ports need their own header included first, for example
     `#include <Chirale_TensorFlowLite.h>`. Check the library's README for C3 support.
     If none compiles for the C3, use ESP-IDF.
2. Flash it and open the serial monitor at **115200**. Expected at boot:
   ```
   Model ready, arena used: <N> bytes
   SELF-TEST case 0: expected NORMAL, max prob diff 0.000000, heat index 28.246 (PC 28.246) -> OK
   SELF-TEST case 1: expected CAUTION, ... -> OK
   SELF-TEST case 2: expected NORMAL, ... -> OK
   SELF-TEST case 3: expected DANGER, ... -> OK
   SELF-TEST PASS
   ```
   Then one line per minute (`next-10-min risk: N=... C=... H=... D=... | predicted=... | alert=...`).
   The sketch ships with fixed fake readings in `read_sensors()`, so these first lines
   are only a plumbing test.
   **Do not continue until you see `SELF-TEST PASS`.** If it fails, the TFLite library or
   the build is wrong, not the model.
   (Note: case 2 is a real test minute whose true class was HIGH_RISK but the model says
   NORMAL. The self-test checks that the device reproduces the PC, not that the model is right.)
3. `kArenaSize` is 8 KB. Print `arena_used_bytes()` and you may reduce it, keeping a margin.

### Step 2: Replace `read_sensors()` with the real sensor code
`read_sensors()` is called every 2 s and must return one `HmReadings`:

| field | sensor | unit | valid range (outside = ignored) |
|---|---|---|---|
| `heart_rate_bpm` | MAX30102 | beats/min | 30 – 220 |
| `spo2_pct` | MAX30102 | % | 70 – 100 |
| `skin_temp_c` | MLX90614 **object** temperature (skin side) | °C | 20 – 45 |
| `ambient_temp_c` | SHT41 | °C | −10 – 60 |
| `humidity_pct` | SHT41 | %RH | 0 – 100 |
| `acc_g[3]` (x,y,z) | MPU6050, range set to **±4 g** | **g** (not m/s², not raw counts) | −4 – 4 |
| `gyro_dps[3]` (x,y,z) | MPU6050, range set to **±500 °/s** | **°/s** (not rad/s, not raw counts) | −500 – 500 |

Rules:
- **A sensor failed on this read → put `NAN` in its field(s).** Never put 0 or the last
  value. `heat_model.h` drops NAN and out-of-range values by itself.
- MAX30102: heart rate and SpO2 come from an algorithm that needs continuous sampling
  (for example SparkFun MAX3010x + its HR/SpO2 algorithm, or Maxim's). Run that sampling as
  the library requires (often a separate fast loop or task) and let `read_sensors()` return
  the **latest valid computed value**. If the algorithm says "no finger / invalid", return `NAN`.
- MPU6050 raw → physical units: at ±4 g, `g = raw / 8192.0`. At ±500 °/s, `dps = raw / 65.5`.
  If you use a library, set these ranges and check which unit it returns.
- `read_sensors()` must not block for long. The 2-second sampling and the 1-minute model
  call in `loop()` rely on `millis()` timing.

### Step 3: Connect the outputs (in `run_minute()`, where the comment says so)
- `level` (0..3) is what to **show**: OLED text `HM_CLASS_NAMES[level]`.
- `level >= HM_HIGH_RISK` → buzzer/vibration and the message "stop work, go to shade".
- `status != HM_OK` → show "sensor error" and **do not show a risk level**. The sketch
  already skips the model then.
- `warming_up` (the first 10 minutes after power-on) → the result is usable but less sure.
  Optionally show a small "warming up" mark.
- BLE: advertise the 4 bytes of `ble_payload` as manufacturer data. The format is below.
  `fall_detected` comes from the firmware team's own fall-detection code (not part of the AI).

### Step 4: Keep these as they are
- `HmHistory history` and `HmAlertState alert_state` are **global** and live for the whole
  run: they hold the 60-minute history.
- `history.add_sample()` every 2 s. `history.end_minute()` + model **exactly once per
  minute**. The model was trained on 1-minute data.
- Call `hm_decide()` then `hm_update_alert()` **once per minute, in that order**.
- Keep the `hm_predict_plain()` cross-check while developing. It must give the same class
  as TFLite.

## 4. API reference (`heat_model.h`)

| call | when | what it does |
|---|---|---|
| `history.add_sample(HmReadings)` | every 2 s | adds valid values to this minute's averages |
| `uint8_t history.end_minute(float x[17])` | every 60 s | builds the 17 standardized inputs. Returns `HM_OK` (0), or `HM_ERR_PHYSIO` (1: no valid HR/SpO2/skin this minute) / `HM_ERR_ENV` (2: no valid temp/humidity). On an error, do **not** run the model |
| `history.minutes_of_history()` | any time | valid minutes stored (max 11). `< 11` = warming up |
| `hm_decide(prob)` | after the model | raw level: alarm if P(HIGH_RISK)+P(DANGER) ≥ 0.60; DANGER if P(DANGER) ≥ 0.30; else the larger of NORMAL/CAUTION |
| `hm_update_alert(state, raw)` | after `hm_decide` | shown level: 2 alarm minutes in a row before the alarm starts (shows CAUTION meanwhile), HIGH_RISK→DANGER immediately, 3 lower minutes before going down |
| `hm_predict_plain(x, prob)` | optional | the same model in plain C (cross-check / fallback) |
| `hm_pack_ble(out[4], level, p_alarm, status, fall, warming_up)` | after the decision | fills the BLE payload |
| `hm_heat_index_c(t, rh)` | used internally | NOAA heat index in °C |

Model tensor: input `float32 [1,17]`, output `float32 [1,4]` (softmax). Operators:
`FULLY_CONNECTED` and `SOFTMAX` only (`MicroMutableOpResolver<2>`).

## 5. The 17 model inputs (built by `end_minute()`; for reference only)

Order is fixed. `end_minute()` builds them all and standardizes with Mean/Std from training.

| # | name | how |
|---|---|---|
| 0–4 | heart_rate_bpm, spo2_pct, skin_temp_c, ambient_temp_c, humidity_pct | 1-minute average of the valid samples |
| 5 | heat_index_c | NOAA heat index from the averaged temp + humidity |
| 6–8 | acc_x_g, acc_y_g, acc_z_g | latest valid sample |
| 9–11 | gyro_x_dps, gyro_y_dps, gyro_z_dps | latest valid sample |
| 12 | hr_mean_10m | mean HR of the last 10 minutes |
| 13 | hr_delta_10m | HR now − HR 10 minutes ago |
| 14 | skin_delta_10m | skin temp now − 10 minutes ago |
| 15 | motion_intensity_g | std of \|acc\| within this minute |
| 16 | hot_minutes_60m | minutes with heat index ≥ 32 °C in the last 60 |

The project brief listed 12 inputs (0–11). Inputs 12–16 are computed **on the device from
the same sensors**, so no extra hardware is needed. They are what lets the model warn ahead
of time instead of only describing "now".

## 6. BLE payload (format 2, 4 bytes, manufacturer-specific data)

| byte | meaning |
|---|---|
| 0 | format version = 2 |
| 1 | alert level 0..3, or `0xFF` = no result (sensor error) |
| 2 | alarm probability in the next 10 minutes, P(HIGH_RISK)+P(DANGER), 0..100 % |
| 3 | flags: bit0 body-sensor error, bit1 environment-sensor error, bit2 fall detected, bit3 warming up |

This is a proposal. If the phone-app team wants another format, change only the packing,
not the values.

## 7. Acceptance checklist (report these results back to the AI team member)

- [ ] Builds for ESP32-C3 with no source changes to the 4 generated `.h` files
- [ ] Serial shows `SELF-TEST PASS` at boot
- [ ] `arena used` value: ____ bytes; free heap after setup: ____ bytes
- [ ] With real sensors, one line per minute; `plainC=` class equals the TFLite class
- [ ] Cover the MAX30102 / remove the finger for a full minute → "sensor error" (`HM_ERR_PHYSIO`), no risk level shown
- [ ] Unplug the SHT41 for a full minute → `HM_ERR_ENV`
- [ ] First 10 minutes show the warming-up flag (BLE byte 3 bit3)
- [ ] Buzzer/vibration fires when the level is HIGH_RISK or DANGER. To test the output path,
      temporarily write `predicted = HM_DANGER;` right after `hm_decide()`: after 2 minutes the
      level must become DANGER. **Remove this line afterwards.**
- [ ] Battery: measured current draw / hours (project target: more than 8 h)

## 8. Do NOT

- Do not edit `heat_model_config.h`, `model_data.h`, `selftest_cases.h` or the logic in `heat_model.h`.
  They are regenerated from the AI project (`src/export_esp32.py`).
- Do not change the thresholds (0.60 / 0.30 / 2 / 3) to "make it alarm more/less". They were
  tuned on real human data to keep false alarms below 10 %. Ask the AI team member instead.
- Do not run the model more often than once per minute, or on a minute with a sensor error.
- Do not feed raw ADC counts, m/s², rad/s or °F.
- Do not present simulated readings as real measurements in any demo or report.

## 9. Fallback if TFLite Micro will not build for the C3

`hm_predict_plain()` computes the **same** model in plain C (difference from TFLite about
0.0000001). Replacing the TFLite call with it gives identical alerts with no library at all.
The project brief asks for TFLite, so use this **only after the team agrees**, and say so
in the report.

## 10. Known status (be honest about these)

- The model was checked on a PC against Python (100 % match) and the sketch compiles on a PC
  against a stand-in TFLite API. It has **not yet run on a real ESP32-C3 board**: Step 1 above
  is that first test.
- Results on real people the model never saw (PROSPIE dataset, 78 trials, 21 people):
  accuracy 69.3 %; false-alarm rate 8.7 % (alarm shown on minutes that were not high risk). Details: `docs/REPORT.md` section 11 in the full project.
