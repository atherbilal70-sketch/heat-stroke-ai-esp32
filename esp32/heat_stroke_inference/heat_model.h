// Pre/post-processing around the model. Pure C++ (no TensorFlow), so it can be
// unit-tested on a PC (see tests/host_test.cpp) and reused by the firmware.
//
// How the firmware uses it:
//   every sensor read (e.g. every 2 s):  history.add_sample(readings);
//   once per minute:                     status = history.end_minute(x);   // x = 17 scaled inputs
//                                         if (status == HM_OK) run the model on x
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "heat_model_config.h"

// ---------------------------------------------------------------------------
// Heat index in degC (NOAA Rothfusz + Steadman). Identical to src/common.py.
// ---------------------------------------------------------------------------
static inline float hm_heat_index_c(float temp_c, float rh) {
  const double t = temp_c * 9.0 / 5.0 + 32.0;
  const double r = rh;
  const double simple = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + r * 0.094);
  double hi;
  if ((simple + t) / 2.0 < 80.0) {
    hi = simple;
  } else {
    hi = -42.379 + 2.04901523 * t + 10.14333127 * r - 0.22475541 * t * r -
         0.00683783 * t * t - 0.05481717 * r * r + 0.00122874 * t * t * r +
         0.00085282 * t * r * r - 0.00000199 * t * t * r * r;
    if (r < 13.0 && t >= 80.0 && t <= 112.0) {
      double k = (17.0 - fabs(t - 95.0)) / 17.0;
      if (k < 0) k = 0;
      hi -= ((13.0 - r) / 4.0) * sqrt(k);
    } else if (r > 85.0 && t >= 80.0 && t <= 87.0) {
      hi += ((r - 85.0) / 10.0) * ((87.0 - t) / 5.0);
    }
  }
  return (float)((hi - 32.0) * 5.0 / 9.0);
}

// One sensor read. Set a field to NAN when that sensor failed on this read.
struct HmReadings {
  float heart_rate_bpm, spo2_pct;            // MAX30102
  float skin_temp_c;                         // MLX90614 (object temperature)
  float ambient_temp_c, humidity_pct;        // SHT41
  float acc_g[3];                            // MPU6050, +-4 g range, in g
  float gyro_dps[3];                         // MPU6050, +-500 deg/s range, in deg/s
};

enum HmStatus : uint8_t {
  HM_OK = 0,
  HM_ERR_PHYSIO = 1,   // no valid HR / SpO2 / skin temp this minute -> do not run the model
  HM_ERR_ENV = 2,      // no valid ambient temp / humidity this minute -> do not run the model
};

static inline bool hm_valid(float v, int i) {
  return !isnan(v) && v >= HM_VALID_MIN[i] && v <= HM_VALID_MAX[i];
}

// ---------------------------------------------------------------------------
// 1-minute averaging + the history needed for the trend features.
// Same rules as temporal_features() in src/common.py:
//   hr_mean_10m     = mean of the last (up to) 10 minute-averages of HR
//   hr_delta_10m    = HR now - HR 10 minutes ago (or the oldest minute available)
//   skin_delta_10m  = same for skin temperature
//   motion_intensity_g = population std of |acc| over this minute's samples
//   hot_minutes_60m = minutes with heat index >= HM_HOT_HI_C among the last 60
// A minute with a sensor error is NOT added to the history.
// ---------------------------------------------------------------------------
class HmHistory {
 public:
  void add_sample(const HmReadings& r) {
    add(r.heart_rate_bpm, HM_HEART_RATE_BPM);
    add(r.spo2_pct, HM_SPO2_PCT);
    add(r.skin_temp_c, HM_SKIN_TEMP_C);
    add(r.ambient_temp_c, HM_AMBIENT_TEMP_C);
    add(r.humidity_pct, HM_HUMIDITY_PCT);
    bool acc_ok = hm_valid(r.acc_g[0], HM_ACC_X_G) && hm_valid(r.acc_g[1], HM_ACC_Y_G) &&
                  hm_valid(r.acc_g[2], HM_ACC_Z_G);
    if (acc_ok) {
      for (int k = 0; k < 3; k++) last_acc_[k] = r.acc_g[k];
      // Welford running mean / variance of |acc|
      double m = sqrt((double)r.acc_g[0] * r.acc_g[0] + (double)r.acc_g[1] * r.acc_g[1] +
                      (double)r.acc_g[2] * r.acc_g[2]);
      acc_n_++;
      double d = m - acc_mean_;
      acc_mean_ += d / acc_n_;
      acc_m2_ += d * (m - acc_mean_);
    }
    bool gyro_ok = hm_valid(r.gyro_dps[0], HM_GYRO_X_DPS) && hm_valid(r.gyro_dps[1], HM_GYRO_Y_DPS) &&
                   hm_valid(r.gyro_dps[2], HM_GYRO_Z_DPS);
    if (gyro_ok) {
      for (int k = 0; k < 3; k++) last_gyro_[k] = r.gyro_dps[k];
      gyro_seen_ = true;
    }
  }

  // Closes the minute. Fills out[] with the 17 standardized inputs and returns
  // HM_OK, or returns an error code (out[] untouched, model must not run).
  uint8_t end_minute(float out[HM_NUM_FEATURES]) {
    uint8_t status = HM_OK;
    if (!cnt_[HM_HEART_RATE_BPM] || !cnt_[HM_SPO2_PCT] || !cnt_[HM_SKIN_TEMP_C]) status |= HM_ERR_PHYSIO;
    if (!cnt_[HM_AMBIENT_TEMP_C] || !cnt_[HM_HUMIDITY_PCT]) status |= HM_ERR_ENV;
    if (status != HM_OK) { reset_minute(); return status; }

    float x[HM_NUM_FEATURES];
    for (int i = 0; i <= HM_HUMIDITY_PCT; i++) x[i] = (float)(sum_[i] / cnt_[i]);
    x[HM_HEAT_INDEX_C] = hm_heat_index_c(x[HM_AMBIENT_TEMP_C], x[HM_HUMIDITY_PCT]);

    // Motion: latest valid sample; if the MPU6050 gave nothing, use the training
    // mean (= 0 after scaling) - motion carries little heat-risk information.
    for (int k = 0; k < 3; k++) {
      x[HM_ACC_X_G + k] = acc_n_ ? last_acc_[k] : HM_MEAN[HM_ACC_X_G + k];
      x[HM_GYRO_X_DPS + k] = gyro_seen_ ? last_gyro_[k] : HM_MEAN[HM_GYRO_X_DPS + k];
    }
    x[HM_MOTION_INTENSITY_G] = acc_n_ >= 2 ? (float)sqrt(acc_m2_ / acc_n_) : HM_MEAN[HM_MOTION_INTENSITY_G];

    // Push this minute into the history rings.
    hr_ring_[head_] = x[HM_HEART_RATE_BPM];
    skin_ring_[head_] = x[HM_SKIN_TEMP_C];
    head_ = (head_ + 1) % kTrend;
    if (count_ < kTrend) count_++;
    hot_ring_[hot_head_] = x[HM_HEAT_INDEX_C] >= HM_HOT_HI_C;
    hot_head_ = (hot_head_ + 1) % 60;
    if (hot_count_ < 60) hot_count_++;

    // newest = 0 minutes back, back(10) = 10 minutes ago (or oldest available)
    int n_mean = count_ < 10 ? count_ : 10;
    double s = 0;
    for (int b = 0; b < n_mean; b++) s += hr_back(b);
    x[HM_HR_MEAN_10M] = (float)(s / n_mean);
    int oldest = count_ - 1 < 10 ? count_ - 1 : 10;
    x[HM_HR_DELTA_10M] = hr_back(0) - hr_back(oldest);
    x[HM_SKIN_DELTA_10M] = skin_back(0) - skin_back(oldest);
    int hot = 0;
    for (int b = 0; b < hot_count_; b++) hot += hot_ring_[(hot_head_ - 1 - b + 60) % 60];
    x[HM_HOT_MINUTES_60M] = (float)hot;

    for (int i = 0; i < HM_NUM_FEATURES; i++) out[i] = (x[i] - HM_MEAN[i]) / HM_STD[i];
    reset_minute();
    return HM_OK;
  }

  // Valid minutes in the trend buffer (max 11). Below 11 the trend inputs use a
  // shorter window: report "warming up" (BLE flag bit3).
  int minutes_of_history() const { return count_; }

 private:
  static const int kTrend = 11;   // now + 10 minutes back
  double sum_[5] = {0};
  int cnt_[5] = {0};
  float last_acc_[3] = {0}, last_gyro_[3] = {0};
  bool gyro_seen_ = false;
  long acc_n_ = 0;
  double acc_mean_ = 0, acc_m2_ = 0;
  float hr_ring_[kTrend] = {0}, skin_ring_[kTrend] = {0};
  int head_ = 0, count_ = 0;
  uint8_t hot_ring_[60] = {0};
  int hot_head_ = 0, hot_count_ = 0;

  void add(float v, int i) {
    if (hm_valid(v, i)) { sum_[i] += v; cnt_[i]++; }
  }
  float hr_back(int b) const { return hr_ring_[(head_ - 1 - b + kTrend) % kTrend]; }
  float skin_back(int b) const { return skin_ring_[(head_ - 1 - b + kTrend) % kTrend]; }
  void reset_minute() {
    memset(sum_, 0, sizeof(sum_));
    memset(cnt_, 0, sizeof(cnt_));
    acc_n_ = 0; acc_mean_ = 0; acc_m2_ = 0;
    gyro_seen_ = false;
  }
};

// Plain-C logistic regression (softmax). Gives the same probabilities as the
// .tflite model; use it to cross-check TFLite Micro, or as a fallback.
static inline void hm_predict_plain(const float x[HM_NUM_FEATURES], float prob[HM_NUM_CLASSES]) {
  float z[HM_NUM_CLASSES], zmax = -1e30f, sum = 0.0f;
  for (int k = 0; k < HM_NUM_CLASSES; k++) {
    z[k] = HM_INTERCEPT[k];
    for (int i = 0; i < HM_NUM_FEATURES; i++) z[k] += HM_COEF[k][i] * x[i];
    if (z[k] > zmax) zmax = z[k];
  }
  for (int k = 0; k < HM_NUM_CLASSES; k++) { prob[k] = expf(z[k] - zmax); sum += prob[k]; }
  for (int k = 0; k < HM_NUM_CLASSES; k++) prob[k] /= sum;
}

static inline int hm_argmax(const float prob[HM_NUM_CLASSES]) {
  int best = 0;
  for (int k = 1; k < HM_NUM_CLASSES; k++) if (prob[k] > prob[best]) best = k;
  return best;
}

// ---------------------------------------------------------------------------
// Decision rule: 4 probabilities -> this minute's raw level. Settings in
// heat_model_config.h (tuned by src/tune_alert.py). Same as raw_levels() in src/common.py.
//   alarm (>= HIGH_RISK) when P(HIGH_RISK)+P(DANGER) >= HM_ALARM_THRESHOLD
//                         or P(DANGER) >= HM_DANGER_THRESHOLD
//   DANGER               when P(DANGER) >= HM_DANGER_THRESHOLD
//   otherwise            the more probable of NORMAL / CAUTION
// ---------------------------------------------------------------------------
static inline int hm_decide(const float p[HM_NUM_CLASSES]) {
#if HM_DECISION_THRESHOLD
  bool danger = p[HM_DANGER] >= HM_DANGER_THRESHOLD;
  bool alarm = (p[HM_HIGH_RISK] + p[HM_DANGER] >= HM_ALARM_THRESHOLD) || danger;
  if (alarm) return danger ? HM_DANGER : HM_HIGH_RISK;
  return p[HM_CAUTION] >= p[HM_NORMAL] ? HM_CAUTION : HM_NORMAL;
#else
  return hm_argmax(p);
#endif
}

// ---------------------------------------------------------------------------
// Alert level shown each minute (one call per minute, with hm_decide()'s result).
// Same as alert_levels() in src/common.py, which all lead-time results use:
//   - entering the alarm (from < HIGH_RISK to >= HIGH_RISK) needs
//     HM_CONFIRM_MINUTES consecutive alarm minutes; meanwhile shows >= CAUTION
//   - other increases (e.g. HIGH_RISK -> DANGER) are immediate
//   - going down needs HM_DOWNGRADE_MINUTES consecutive lower minutes
// ---------------------------------------------------------------------------
struct HmAlertState { int level = HM_NORMAL; int up = 0; int down = 0; };

static inline int hm_update_alert(HmAlertState& s, int raw) {
  if (s.level < HM_HIGH_RISK && raw >= HM_HIGH_RISK) {
    s.down = 0;
    if (++s.up >= HM_CONFIRM_MINUTES) { s.level = raw; s.up = 0; }
    else if (s.level < HM_CAUTION) s.level = HM_CAUTION;
    return s.level;
  }
  s.up = 0;
  if (raw >= s.level) { s.level = raw; s.down = 0; }
  else if (++s.down >= HM_DOWNGRADE_MINUTES) { s.level = raw; s.down = 0; }
  return s.level;
}

// ---------------------------------------------------------------------------
// Result packet for BLE advertising (manufacturer-specific data), 4 bytes:
//   [0] format version = 2
//   [1] alert level 0..3 (NORMAL, CAUTION, HIGH_RISK, DANGER) = worst risk expected
//       within the next 10 minutes; 0xFF = no result (sensor error)
//   [2] probability of an alarm in the next 10 minutes, P(HIGH_RISK)+P(DANGER), 0..100 %
//   [3] flags: bit0 physio sensor error, bit1 environment sensor error, bit2 fall detected,
//       bit3 warming up (< 10 minutes of history: trend inputs not complete yet)
// ---------------------------------------------------------------------------
static inline void hm_pack_ble(uint8_t out[4], int level, float p_alarm, uint8_t status, bool fall,
                               bool warming_up) {
  out[0] = 2;
  out[1] = (status == HM_OK) ? (uint8_t)level : 0xFF;
  out[2] = (status == HM_OK) ? (uint8_t)lroundf(p_alarm * 100.0f) : 0;
  out[3] = (uint8_t)((status & 0x03) | (fall ? 0x04 : 0) | (warming_up ? 0x08 : 0));
}
