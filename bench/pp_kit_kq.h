// bench/pp_kit.cpp's part `kq`: Qwen4's precise-mode experts of K-quant files (Q4_K / Q5_K: a scale and a min per
// 32 values) on the 16-lane XMX GEMM. A part of that file.
// Today moe_rg sums each 32-value block as d*sc*as*sum(q*a) - dmin*m*as*sum(a) (DP4a). The XMX form would run the
// GEMM on the values alone, with the decoded W8 rows and their per-32 scales, and subtract the mins' term outside the
// tile: sum over the blocks of dmin*m * (as*sum(a)), a small product of the min table with the per-block activation
// sums (msum_). Stage 1, here: on the CPU, how far each order of the sums is from an exact (double) product, so that
// the GPU forms have a bound to meet. No GPU is opened. Stage 2 (to write): the GPU forms, moe_rg against decode + the
// XMX GEMM + the mins' product, timed at the same shapes, with this bound as their check.
#pragma once

static bool kq_part() {
  struct Shape { const char* name; int N, K; };
  const Shape shapes[] = {{"gate / up 2,048 -> 512", 512, 2048}, {"down 512 -> 2,048", 2048, 512}};
  const int R = 64;  // (activation rows a shape; enough for the error's spread)
  std::mt19937 rng(23);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  bool ok = true;
  for (const Shape& s : shapes) {
    const int nb = s.K / 32, nsb = s.K / 256;
    // a Q4_K-like weight: per superblock d and dmin, per 32 values a 6-bit scale and min, 4-bit values
    std::vector<uint8_t> q((size_t)s.N * s.K), sc((size_t)s.N * nb), mn((size_t)s.N * nb);
    std::vector<float> d((size_t)s.N * nsb), dm((size_t)s.N * nsb);
    for (auto& v : q) v = (uint8_t)(rng() % 16);
    for (auto& v : sc) v = (uint8_t)(rng() % 64);
    for (auto& v : mn) v = (uint8_t)(rng() % 64);
    for (auto& v : d) v = 2e-4f + 2e-3f * u01(rng);
    for (auto& v : dm) v = 1e-4f + 1e-3f * u01(rng);
    // the rows as moe_quant writes them: int8 values and a float scale per 32
    std::vector<int8_t> a((size_t)R * s.K);
    std::vector<float> as((size_t)R * nb);
    for (auto& v : a) v = (int8_t)((int)(rng() % 255) - 127);
    for (auto& v : as) v = 1e-3f + 1e-2f * u01(rng);
    double e_rg = 0, e_x = 0, d_rx = 0, big = 0;
    for (int r = 0; r < R; ++r)
      for (int n = 0; n < s.N; ++n) {
        double exact = 0;
        float rg = 0, val = 0, mins = 0;
        for (int b = 0; b < nb; ++b) {
          const size_t wb = (size_t)n * nb + b, ab = (size_t)r * nb + b;
          const float db = d[(size_t)n * nsb + b / 8] * sc[wb], mb = dm[(size_t)n * nsb + b / 8] * mn[wb];
          int sqa = 0, sa = 0;
          for (int i = 0; i < 32; ++i) {
            const int qi = q[(size_t)n * s.K + b * 32 + i], ai = a[(size_t)r * s.K + b * 32 + i];
            sqa += qi * ai;
            sa += ai;
            exact += ((double)db * qi - (double)mb) * (double)as[ab] * ai;
          }
          rg += db * as[ab] * (float)sqa - mb * as[ab] * (float)sa;  // (moe_rg: both terms a block)
          val += db * as[ab] * (float)sqa;                           // (the XMX GEMM: the values)
          mins += mb * (as[ab] * (float)sa);                         // (outside the tile: min table x msum_)
        }
        const float x = val - mins;
        e_rg = std::max(e_rg, std::fabs(rg - exact));
        e_x = std::max(e_x, std::fabs(x - exact));
        d_rx = std::max(d_rx, (double)std::fabs(x - rg));
        big = std::max(big, std::fabs(exact));
      }
    printf("kq %-24s largest output %.4g; max error against exact: moe_rg's order %.3g (%.2g of it), values then "
           "mins %.3g (%.2g); between the two %.3g\n",
           s.name, big, e_rg, e_rg / big, e_x, e_x / big, d_rx);
    // (the split adds one rounding of two sums of similar size; more than 1e-4 of the largest output would say
    //  that the mins must not be taken out of the block sums)
    if (e_x > 1e-4 * big) {
      printf("kq %s: values then mins is too far from exact\n", s.name);
      ok = false;
    }
  }
  printf("kq: stage 1 only (the CPU's sums); the GPU forms are not written yet\n");
  return ok;
}
