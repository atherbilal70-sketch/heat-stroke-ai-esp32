// PC test of esp32/heat_stroke_inference/heat_model.h (no ESP32 needed).
// Commands on stdin, one per line:
//   R                                   start a new session (fresh history + alert state)
//   S hr spo2 skin ta rh ax ay az gx gy gz   one sensor sample ("nan" allowed)
//   M                                   end of minute -> prints:
//       status level x0..x16 p0..p3     (level = alert level; x = scaled inputs)
//   P p0 p1 p2 p3                       decision rule only, own alert state -> prints: raw level
#include <stdio.h>

#include "../esp32/heat_stroke_inference/heat_model.h"

int main() {
  HmHistory* h = new HmHistory();
  HmAlertState alert, alert_p;
  char cmd[4];
  while (scanf("%3s", cmd) == 1) {
    if (cmd[0] == 'R') {
      delete h;
      h = new HmHistory();
      alert = HmAlertState();
      alert_p = HmAlertState();
    } else if (cmd[0] == 'S') {
      HmReadings r;
      if (scanf("%f %f %f %f %f %f %f %f %f %f %f", &r.heart_rate_bpm, &r.spo2_pct, &r.skin_temp_c,
                &r.ambient_temp_c, &r.humidity_pct, &r.acc_g[0], &r.acc_g[1], &r.acc_g[2],
                &r.gyro_dps[0], &r.gyro_dps[1], &r.gyro_dps[2]) != 11)
        return 2;
      h->add_sample(r);
    } else if (cmd[0] == 'P') {
      float p[HM_NUM_CLASSES];
      if (scanf("%f %f %f %f", &p[0], &p[1], &p[2], &p[3]) != 4) return 2;
      int raw = hm_decide(p);
      printf("%d %d\n", raw, hm_update_alert(alert_p, raw));
    } else if (cmd[0] == 'M') {
      float x[HM_NUM_FEATURES] = {0}, p[HM_NUM_CLASSES] = {0};
      uint8_t st = h->end_minute(x);
      int level = -1;
      if (st == HM_OK) {
        hm_predict_plain(x, p);
        level = hm_update_alert(alert, hm_decide(p));
      }
      printf("%d %d", st, level);
      for (int i = 0; i < HM_NUM_FEATURES; i++) printf(" %.6f", x[i]);
      for (int k = 0; k < HM_NUM_CLASSES; k++) printf(" %.6f", p[k]);
      printf("\n");
    }
  }
  delete h;
  return 0;
}
