// PC version of the boot self-test in heat_stroke_inference.ino (plain-C model + heat index;
// the TFLite part needs the board). Build and run:
//   python -m ziglang c++ -O2 -o tests/selftest_host.exe tests/selftest_host.cpp && tests/selftest_host.exe
#include <stdio.h>

#include "../esp32/heat_stroke_inference/heat_model.h"
#include "../esp32/heat_stroke_inference/selftest_cases.h"

int main() {
  bool ok = true;
  for (int c = 0; c < HM_SELFTEST_N; c++) {
    const HmSelfTestCase& t = HM_SELFTEST[c];
    float p[HM_NUM_CLASSES];
    hm_predict_plain(t.scaled_input, p);
    float worst = 0.0f;
    for (int k = 0; k < HM_NUM_CLASSES; k++) worst = fmaxf(worst, fabsf(p[k] - t.expected_prob[k]));
    float hi = hm_heat_index_c(t.ambient_temp_c, t.humidity_pct);
    bool case_ok = worst <= HM_SELFTEST_PROB_TOL && hm_argmax(p) == t.expected_class &&
                   fabsf(hi - t.heat_index_c) <= HM_SELFTEST_HI_TOL;
    printf("case %d: expected %s, max prob diff %.7f, heat index %.4f (PC %.4f) -> %s\n", c,
           HM_CLASS_NAMES[t.expected_class], worst, hi, t.heat_index_c, case_ok ? "OK" : "FAIL");
    ok = ok && case_ok;
  }
  printf(ok ? "SELF-TEST PASS\n" : "SELF-TEST FAIL\n");
  return ok ? 0 : 1;
}
