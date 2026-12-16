// bench_update.cpp: how much computation does the trust model add per filter step?
// Feeds identical, deterministic inputs to MCL and times predict()+update().
//   g++ -std=c++20 -O2 -I include test/bench_update.cpp -o bench && ./bench
#include <chrono>
#include <cstdio>
#include <string>

#include "localization/mcl.hpp"
using namespace loc;

static double run(bool learnedFlag, int steps) {
  MCLConfig cfg;
#if __has_include("localization/trust_model.hpp")
  cfg.useLearnedTrust = learnedFlag;
#else
  (void)learnedFlag;
#endif
  std::vector<DistanceSensorConfig> sensors = {{0.0, 6.5, kPi / 2}, {0.0, -6.5, -kPi / 2}, {-7.0, 0.0, kPi}};
  MCL mcl(cfg, sensors, 7);
  double x = -30, y = -30, th = 0;
  mcl.init(x, y, 1.5);
  std::vector<Reading> r(3);
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < steps; ++i) {
    const double dx = 1.2 * std::cos(th), dy = 1.2 * std::sin(th);  // one 30 ms update's worth of motion
    x += dx; y += dy;
    if (i % 50 == 49) th += kPi / 2;
    mcl.predict(dx, dy);
    for (int k = 0; k < 3; ++k) {
      const auto& s = sensors[k];
      const double a = th + s.angle;
      const double d = mcl.raycast(x + s.fwd * std::cos(th) - s.left * std::sin(th),
                                   y + s.fwd * std::sin(th) + s.left * std::cos(th), std::cos(a), std::sin(a));
      r[k] = {d < cfg.maxRange, d + ((i * 7 + k * 3) % 11 - 5) * 0.05};
    }
    mcl.update(r, th);
  }
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  return us / steps;
}

int main(int argc, char** argv) {
  const int steps = argc > 1 ? std::atoi(argv[1]) : 20000;
  run(false, 2000);  // warm-up
#if __has_include("localization/trust_model.hpp")
  std::printf("new mcl.hpp, hand rules   : %.2f us per update\n", run(false, steps));
  std::printf("new mcl.hpp, learned model: %.2f us per update\n", run(true, steps));
#else
  std::printf("old mcl.hpp (before ML)   : %.2f us per update\n", run(false, steps));
#endif
  return 0;
}
