// Heat-stroke early-warning inference on ESP32-C3 with TensorFlow Lite Micro.
//
// This sketch shows ONLY the AI part: sample sensors -> 1-minute history ->
// run model once a minute -> alert level. Reading the real sensors (MAX30102,
// MLX90614, SHT41, MPU6050), the OLED and BLE are the firmware team's code:
// replace read_sensors() with it.
//
// Library: a TensorFlow Lite Micro port for ESP32 (see docs/ESP32_GUIDE.md).
// Some Arduino ports need their own header included first, e.g.
//   #include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "heat_model.h"
#include "model_data.h"
#include "selftest_cases.h"

namespace {
constexpr uint32_t kSampleMs = 2000;    // sensor read period
constexpr uint32_t kMinuteMs = 60000;   // model runs once per minute (the model was trained per minute)
constexpr int kArenaSize = 8 * 1024;    // model needs far less; see guide for how to check
alignas(16) uint8_t tensor_arena[kArenaSize];
tflite::MicroInterpreter* interpreter = nullptr;
HmHistory history;
HmAlertState alert_state;
uint32_t last_sample = 0, last_minute = 0;
}  // namespace

// ---- replace with the real sensor code; put NAN in a field whose sensor failed ----
HmReadings read_sensors() {
  HmReadings r;
  r.heart_rate_bpm = 128.0f; r.spo2_pct = 97.0f;           // MAX30102
  r.skin_temp_c = 35.4f;                                   // MLX90614 (object temp)
  r.ambient_temp_c = 44.0f; r.humidity_pct = 20.0f;        // SHT41
  r.acc_g[0] = 0.10f; r.acc_g[1] = -0.95f; r.acc_g[2] = 0.20f;         // MPU6050 in g
  r.gyro_dps[0] = 12.0f; r.gyro_dps[1] = -8.0f; r.gyro_dps[2] = 3.0f;  // MPU6050 in deg/s
  return r;
}

// Boot self-test: runs the 4 worked examples (selftest_cases.h, computed on the PC)
// through TFLite Micro and through plain C, and checks the heat index.
// Prints one line per case and "SELF-TEST PASS" when the device matches the PC.
bool run_self_test() {
  bool ok = true;
  for (int c = 0; c < HM_SELFTEST_N; c++) {
    const HmSelfTestCase& t = HM_SELFTEST[c];
    TfLiteTensor* input = interpreter->input(0);
    for (int i = 0; i < HM_NUM_FEATURES; i++) input->data.f[i] = t.scaled_input[i];
    if (interpreter->Invoke() != kTfLiteOk) {
      Serial.println("SELF-TEST: Invoke failed");
      return false;
    }
    const float* p = interpreter->output(0)->data.f;
    float plain[HM_NUM_CLASSES];
    hm_predict_plain(t.scaled_input, plain);
    float worst = 0.0f;
    for (int k = 0; k < HM_NUM_CLASSES; k++) {
      worst = fmaxf(worst, fabsf(p[k] - t.expected_prob[k]));
      worst = fmaxf(worst, fabsf(plain[k] - t.expected_prob[k]));
    }
    float hi = hm_heat_index_c(t.ambient_temp_c, t.humidity_pct);
    bool case_ok = worst <= HM_SELFTEST_PROB_TOL && hm_argmax(p) == t.expected_class &&
                   fabsf(hi - t.heat_index_c) <= HM_SELFTEST_HI_TOL;
    Serial.printf("SELF-TEST case %d: expected %s, max prob diff %.6f, heat index %.3f (PC %.3f) -> %s\n", c,
                  HM_CLASS_NAMES[t.expected_class], worst, hi, t.heat_index_c, case_ok ? "OK" : "FAIL");
    ok = ok && case_ok;
  }
  if (ok) Serial.println("SELF-TEST PASS");
  return ok;
}

void setup() {
  Serial.begin(115200);
  const tflite::Model* model = tflite::GetModel(g_heat_stroke_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema version mismatch");
    while (true) delay(1000);
  }
  // The model uses exactly these two operators.
  static tflite::MicroMutableOpResolver<2> resolver;
  resolver.AddFullyConnected();
  resolver.AddSoftmax();

  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kArenaSize);
  interpreter = &static_interpreter;
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors failed: increase kArenaSize");
    while (true) delay(1000);
  }
  Serial.printf("Model ready, arena used: %u bytes\n", (unsigned)interpreter->arena_used_bytes());
  if (!run_self_test()) {
    Serial.println("SELF-TEST FAIL: alerts would be wrong. Check the TFLite library and the .h files.");
    while (true) delay(1000);
  }
  last_sample = last_minute = millis();
}

void run_minute() {
  float x[HM_NUM_FEATURES];
  uint8_t status = history.end_minute(x);
  bool fall_detected = false;   // from the firmware team's fall-detection code
  bool warming_up = history.minutes_of_history() < 11;
  uint8_t ble_payload[4];

  if (status != HM_OK) {
    // Do NOT guess a risk level from broken data: show a sensor error instead.
    Serial.printf("Sensor error this minute, flags=0x%02x - model not run\n", status);
    hm_pack_ble(ble_payload, 0, 0.0f, status, fall_detected, warming_up);
    return;
  }

  TfLiteTensor* input = interpreter->input(0);     // float32 [1, 17]
  for (int i = 0; i < HM_NUM_FEATURES; i++) input->data.f[i] = x[i];
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Invoke failed");
    return;
  }
  const float* prob = interpreter->output(0)->data.f;   // float32 [1, 4]

  int predicted = hm_decide(prob);                       // tuned decision rule (heat_model_config.h)
  int level = hm_update_alert(alert_state, predicted);   // confirmation + slow downgrade

  // Development cross-check: plain C must agree with TFLite.
  float check[HM_NUM_CLASSES];
  hm_predict_plain(x, check);

  Serial.printf("next-10-min risk: N=%.3f C=%.3f H=%.3f D=%.3f | predicted=%s | alert=%s | plainC=%s%s\n",
                prob[0], prob[1], prob[2], prob[3], HM_CLASS_NAMES[predicted], HM_CLASS_NAMES[level],
                HM_CLASS_NAMES[hm_argmax(check)], warming_up ? " | warming up" : "");

  hm_pack_ble(ble_payload, level, prob[HM_HIGH_RISK] + prob[HM_DANGER], status, fall_detected, warming_up);
  // -> OLED: show HM_CLASS_NAMES[level]; HIGH_RISK/DANGER -> buzzer/vibration;
  //    BLE: advertise ble_payload (firmware team)
}

void loop() {
  uint32_t now = millis();
  if (now - last_sample >= kSampleMs) {
    last_sample += kSampleMs;
    history.add_sample(read_sensors());
  }
  if (now - last_minute >= kMinuteMs) {
    last_minute += kMinuteMs;
    run_minute();
  }
}
