# CLAUDE.md: project guide for Claude

Read this first. It gives the context, rules and current state you need to continue this
project without re-deriving it. The team speaks Iraqi Arabic: answer in the language
the person writes in. Code, comments and this file are in English. Most documents are in Arabic.

## 1. What this project is

University project **"Wearable Heat Stroke Alert Device"** built on an **ESP32-C3**. This repository holds
the **AI part**: a model that warns a worker **before** heat strain becomes dangerous.

- **Model:** multinomial Logistic Regression (scikit-learn, C=10), rebuilt as Keras `Dense(17→4, softmax)`
  and exported to **float32 TFLite** (`artifacts/heat_stroke_model.tflite`, 1,656 bytes, ops
  `FULLY_CONNECTED` + `SOFTMAX`).
- **Classes (4):** `0 NORMAL`, `1 CAUTION`, `2 HIGH_RISK`, `3 DANGER`.
- **Labels:** PSI, the Physiological Strain Index (Moran 1998), computed from core temperature and heart rate:
  `PSI = 5·(Tc−Tc0)/(39.5−Tc0) + 5·(HR−HR0)/(180−HR0)`, with `Tc0 = 36.9`.
  Classes: PSI < 3, 3–5, 5–7, and ≥ 7 or core ≥ 40 °C.
- **Target:** the **worst** class within the **next 10 minutes**, not the current minute.
- **Inputs (17, fixed order):** 12 base inputs from the project brief + 5 temporal inputs computed on the device.
  - Base: `heart_rate_bpm, spo2_pct, skin_temp_c, ambient_temp_c, humidity_pct, heat_index_c,
    acc_x/y/z_g, gyro_x/y/z_dps`
  - Temporal: `hr_mean_10m, hr_delta_10m, skin_delta_10m, motion_intensity_g, hot_minutes_60m`
  - Single source of truth: `FEATURES` in `src/common.py`.
- **Cadence:** sensors are read every 2 s. Once per minute the readings are averaged, the 60-minute history
  is updated, the inputs are standardized (Mean/Std from training), and the model runs once.
- **Alert rule (version 3, tuned on real data):**
  - Alarm if P(HIGH_RISK)+P(DANGER) ≥ **0.60**, or P(DANGER) ≥ **0.30**. DANGER is shown if P(DANGER) ≥ 0.30.
  - Entering the alarm needs **2** consecutive alarm minutes. Dropping a level needs **3** lower minutes.
  - Python: `alert_levels()` in `src/common.py`. C: `hm_decide()` + `hm_update_alert()`.

## 2. Requirements from the project brief (what "done" means)

- Logistic Regression → TFLite, 4 classes.
- A 12-feature contract (extended to 17 with temporal features; **team approval of 17 is still pending**).
- 7 metrics: Accuracy, Precision, Recall, F1, Confusion Matrix, FPR, FNR.
- 12 deliverables, listed in `docs/REPORT.md` §13.
- Success criteria:
  - warning ≥ 10 min before danger
  - battery > 8 h
  - false-positive rate < 10 %
- **Never present synthetic/fake data as real.** This rule is absolute in every document and demo.

## 3. Data

| Data | File | Real? | Use |
|---|---|---|---|
| Synthetic sessions (800 sessions, 240 min, per-minute) | `data/heat_stroke_dataset_raw.csv` (from `src/generate_dataset.py`, SEED=42) | **No, simulated** | training (v1–v3), synthetic test |
| Processed splits | `data/processed/*.csv` (`preprocess.py`) | derived from synthetic | train/val/test |
| PROSPIE (Loughborough University, CC BY-NC 4.0) | `data/external/prospie/prospie_open_access_V3.xlsx` | **Yes, real humans** | evaluation, and training for v3 |

- PROSPIE: 155 trials from 40 people. 129 trials from 39 participants are usable.
  - **Main cohort:** 78 trials, 21 people, 8,317 minutes.
  - Inputs not measured in PROSPIE are filled honestly:
    - SpO2, acc and gyro: training mean
    - motion intensity: 0.02 g at rest, 0.30 g at work
    - skin temperature: lower-arm sensor
  - Details and citation: `docs/DATA_SOURCE.md`.
- Read the xlsx with `python -I` (downloaded file: isolated mode).
- The official citation must be kept wherever the data are used. It is in `README.md` and `docs/DATA_SOURCE.md`.

## 4. Version history (why the delivered model is version 3)

| Version | Training data | Notes |
|---|---|---|
| v1 | synthetic, current-minute target, 12 inputs | first model |
| v2 | synthetic, next-10-min target, 17 inputs | backup in `artifacts/v2_synthetic_only/` |
| v2.1 | v2 + tuned alert rule | |
| **v3 (delivered)** | synthetic + PROSPIE, equal source weight (`V3_mix_equal`) | chosen by GroupKFold by participant (5 outer × 4 inner), nested alert-rule tuning (FPR < 10 % first, then earliest warnings) |

**v3 results on PROSPIE people the model never saw** (`artifacts/retrain_prospie.json`, main cohort):

| Metric | Value |
|---|---|
| Accuracy (argmax) | 69.3 % |
| Macro-F1 | 0.698 |
| False-alarm rate (alert level) | **8.7 %** (criterion < 10 % met) |
| Missed-alarm rate (FNR) | 19.6 % |
| Alarm ≥ 10 min before PSI DANGER | 93 % (41/44), median lead 23.5 min |
| Alarm ≥ 10 min before PSI HIGH_RISK | **34 %** (weak point, documented) |
| Real stopped trials with the alarm on ≥ 10 min before the stop | 15/16 |

**v3 on synthetic test sessions (120):** accuracy 78.8 %, macro-F1 0.769.
Full tables: `docs/REPORT.md` §11, `artifacts/v3_metrics.csv`, `artifacts/v3_confusion_matrices.png`.

## 5. Repository map

```
src/common.py            FEATURES, CLASSES, VALID_RANGES, PSI, heat index, temporal features, alert rule (shared by all)
src/generate_dataset.py  synthetic data (simulated, SEED=42)
src/preprocess.py        cleaning, splits by session, scaler
src/train.py             LR training + TFLite export (v1/v2 path)
src/tune_alert.py        alert-rule tuning on synthetic data (v2.1)
src/evaluate_prospie.py  evaluation on PROSPIE (always evaluates the v2 backup)
src/retrain_prospie.py   v3: compare candidates V0–V4 by participant CV; --deliver writes the delivered model
src/report_v3.py         7 metrics + confusion matrices of v3
src/export_esp32.py      writes esp32/heat_stroke_inference/{model_data.h, heat_model_config.h, selftest_cases.h}
artifacts/               model, scaler.json, lr_weights.json, alert_config.json, results JSON, figures
esp32/START_HERE_FOR_AI.md       firmware integration spec (for the ESP32 programmer and their AI)
esp32/heat_stroke_inference/     .ino + headers (TFLite Micro), boot self-test
tests/check_host.py      compiles heat_model.h on the PC (ziglang) and checks it equals Python (needs data/processed)
tests/selftest_host.cpp  PC version of the boot self-test
docs/REPORT.md           full technical report (Arabic)
docs/DATA_SOURCE.md      data documentation + references (Arabic)
docs/ESP32_GUIDE.md      ESP32 guide (Arabic)
docs/summary_pdf.html    hand-written source of deliverables/AI_work_summary.pdf
tools/build_pdfs.py      rebuilds both PDFs in deliverables/ from docs/
deliverables/            PDFs + ESP32_programmer_package.zip
```

## 6. Commands (Windows, Python 3.11, from the repo root)

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```
The full rerun order is in `README.md` and `docs/REPORT.md` §15. Quick checks:
```
.venv\Scripts\python tests\check_host.py          # C == Python on 1,488 test minutes (expects PASS)
.venv\Scripts\python -m ziglang c++ -O2 -o tests\selftest_host.exe tests\selftest_host.cpp
tests\selftest_host.exe                            # expects SELF-TEST PASS
```
A clean rerun of the whole pipeline was done and reproduced the delivered files byte for byte.

## 7. Rules: do not break these

1. **Never run `src/tune_alert.py` after `retrain_prospie.py --deliver`.** It overwrites the v3 alert rule
   in `artifacts/alert_config.json`.
2. **Never hand-edit generated files:** `model_data.h`, `heat_model_config.h`, `selftest_cases.h`.
   Change `src/common.py` or the pipeline, rerun, then run `src/export_esp32.py`.
3. After any change to the model, scaler or rule:
   - run `export_esp32.py`
   - run `tests/check_host.py` (must PASS)
   - run `report_v3.py`
   - update `docs/REPORT.md`
4. Feature order and units are a contract with the firmware: g, °/s, °C, %, BPM.
   Changing them needs the firmware team.
5. Keep evaluation honest:
   - split by person/session (no leakage)
   - report synthetic and real results separately
   - label synthetic data as synthetic
6. Do not change the thresholds to "alarm more/less" by hand. Retune with the documented procedure
   and keep FPR < 10 % on held-out people.
7. Keep the PROSPIE citation and its non-commercial licence wherever the data are used.

## 8. Current status and open tasks

Done and verified:
- model, v3 retraining, the 7 metrics
- all references checked online
- C code == Python
- boot self-test passes on PC
- the sketch compiles on PC against a stand-in TFLite API
- PDFs

Open (not verifiable without hardware or the team):
- [ ] **Run on a real ESP32-C3 board:** build, get `SELF-TEST PASS`, measure `arena_used_bytes` (firmware team)
- [ ] Replace `read_sensors()` with the real MAX30102 / MLX90614 / SHT41 / MPU6050 code. Wire the OLED, buzzer and BLE.
  Spec: `esp32/START_HERE_FOR_AI.md`
- [ ] Measure battery life (target > 8 h)
- [ ] Team approval of 17 inputs instead of 12
- [ ] Agree the BLE payload format with the phone-app team (proposal: 4 bytes, format 2, in `heat_model.h`)
- [ ] Improve the early warning before HIGH_RISK (34 % ≥ 10 min). Collect real data from the device itself, in safe
  conditions, then retrain with the same participant-grouped procedure
- [ ] Choose a licence for the code (none yet; the PROSPIE data stay CC BY-NC 4.0)

## 9. Gotchas

- `data/heat_stroke_dataset_raw.csv` (22 MB) and `data/processed/*` are large. Do not load them into context;
  read them with pandas when needed.
- The PROSPIE sheet name has a trailing space: select it by `.strip()`.
- `evaluate_prospie.py` always evaluates the **v2** backup (`artifacts/v2_synthetic_only/`). The v3 held-out
  results come from `retrain_prospie.py`.
- Some JSON key names say "balanced_rule" for historical reasons even when another rule is used.
- PDFs: edit `docs/*.md` / `docs/summary_pdf.html`, then run `python tools/build_pdfs.py` (headless Microsoft
  Edge, RTL Arabic; needs `pip install markdown pypdf`). Edge may silently write nothing inside a sandboxed
  shell: run it from a normal PowerShell. Check the Arabic layout visually after changes.
