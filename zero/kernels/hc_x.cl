// The hyper-connection mixers of a prompt chunk (Qwen4 only: Flash Next's low rank pads to two superblocks), the up
// projection and the gated mean in one launch (zero/gemm/strategies/mixer.h, ARC_HC_UPMIX): a file of its own, so the
// ops parts' caches stay.
//
// Before: the up GEMM wrote the gates ([M][HC * E] floats, 32 KB a token with Qwen4), its second pass read and wrote
// them again, and hc_gate_mean_quant (ops_flashnext.cl) read them.
// Here a sub-group computes the gates of its 16 values of all HC streams in registers and adds each stream to the mean
// at once, so the gates never go to memory.
//
// Bit for bit the separate launches' (gemm.cl QTYPE 8 or hc_gemm_q8s, then hc_gate_mean_quant): the integer sums are
// exact, and the scales are applied with the same expressions in the same order. The mean's int8 rows are
// left to hc_gate_mean_quant -DHC_MEAN.
//
// Options: -DHX_TM=8 / 16 / 32 tokens a sub-group; -DHX_XMX: the int8 products on 16-lane DPAS (with -DTILE_EMU
// emulated, test_hc's check), else DP4a;
// -DHX_Q8S: the rows engine_load.h hc_q8s_rows writes (an f32 scale per 16 values, 320 bytes), else the W8 form of
// Q8_0 (gemm.cl QTYPE 8: 16 columns interleaved, a scale per 32 values); -DHX_Q4S (2026-12-23): the Q4_K rows' exact
// form (zero/hc_rows.h q4s_sb: per 32 values an f32 scale and min, the 4-bit steps, 192 bytes), as hc_gemm_q4s: each
// group's int sum times its scale, less its min times the activations' int sum over the group; -DHX_CHAIN: the
// second pass's products added to the first pass's sum one by one (hc_gemm_q8s / hc_gemm_q4s on a two-pass model),
// else summed alone and then added.
// -DHX_AHEAD (ARC_HC_UPMIX_AHEAD): each stream's rows of xn (or of the streams and their 1 / rms) read at the top of
// that stream's iteration, before its products, instead of after them: the same values, bit for bit.
// K, the up projection's inputs, is one superblock (256).
#define SG 16
#ifndef HX_TM
#define HX_TM 32
#endif
#define HX_T8 (HX_TM / 8)  // 8-row tiles
#ifndef HX_JLOOP
#define HX_JLOOP __attribute__((opencl_unroll_hint(1)))
#endif
#define HX_BCAST(x, i) intel_sub_group_shuffle((x), (i))

// the int8 sums of 8 rows (component r = row r) x 16 columns (lanes) over one 64-value chunk. lo / hi: the columns'
// values 0..31 and 32..63. Per 32 values: c[0], c[1]; with HX_Q8S per 16: c[0..3]; with HX_Q4S c[0], c[1] and the
// activations' sums of those 32 values, c[2], c[3]. The rows are kept as 8-wide vectors, not arrays of rows: the
// compiler left the loops over those rolled and put them in private memory
#if defined(HX_Q8S) || defined(HX_Q4S)
#define HX_NC 4
#else
#define HX_NC 2
#endif
#if defined(HX_Q8S) && defined(HX_Q4S)
#error "hc_upmix: HX_Q8S or HX_Q4S"
#endif
#ifdef HX_Q4S
// (a group's 32 4-bit steps, two to a byte, as bytes in order: hc_gemm_q4s's spreading)
inline uint8 hx_q4(const uint4 w) {
  const uint ww[4] = {w.x, w.y, w.z, w.w};
  uint b[8];
#pragma unroll
  for (int h = 0; h < 8; ++h) {
    uint t = (ww[h / 2] >> (16 * (h % 2))) & 0xFFFFu;
    t = (t | (t << 8)) & 0x00FF00FFu;
    b[h] = (t | (t << 4)) & 0x0F0F0F0Fu;
  }
  return (uint8)(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
}
#endif
#ifdef HX_XMX
#define HX_ROW(p, o) \
  as_short(intel_sub_group_block_read_us((__global const ushort*)(a + (size_t)(m0 + (p)) * 256 + (o))))
#define HX_ROWS(o) (short8)(HX_ROW(0, o), HX_ROW(1, o), HX_ROW(2, o), HX_ROW(3, o), \
                            HX_ROW(4, o), HX_ROW(5, o), HX_ROW(6, o), HX_ROW(7, o))
inline void hx_sums(__global const char* a, int m0, const uint8 lo, const uint8 hi, float8* c) {
  const short8 al = HX_ROWS(0), ah = HX_ROWS(32);
#ifdef HX_Q8S  // (each half of a 32-value block alone, the other half's weights zero)
  const uint4 z = (uint4)(0u);
  c[0] = convert_float8(tile_i8_r8(al, as_int8((uint8)(lo.lo, z)), (int8)(0)));
  c[1] = convert_float8(tile_i8_r8(al, as_int8((uint8)(z, lo.hi)), (int8)(0)));
  c[2] = convert_float8(tile_i8_r8(ah, as_int8((uint8)(hi.lo, z)), (int8)(0)));
  c[3] = convert_float8(tile_i8_r8(ah, as_int8((uint8)(z, hi.hi)), (int8)(0)));
#elif defined(HX_Q4S)  // (and each row's sum of the group's activations: the same rows against ones)
  const int8 ones = as_int8((uint8)(0x01010101u));
  c[0] = convert_float8(tile_i8_r8(al, as_int8(lo), (int8)(0)));
  c[1] = convert_float8(tile_i8_r8(ah, as_int8(hi), (int8)(0)));
  c[2] = convert_float8(tile_i8_r8(al, ones, (int8)(0)));
  c[3] = convert_float8(tile_i8_r8(ah, ones, (int8)(0)));
#else
  c[0] = convert_float8(tile_i8_r8(al, as_int8(lo), (int8)(0)));
  c[1] = convert_float8(tile_i8_r8(ah, as_int8(hi), (int8)(0)));
#endif
}
#else
// (one row's 64 values: 16 words, lane w = word w)
#define HX_D(b, w, acc) dot_acc_sat_4x8packed_ss_int(HX_BCAST(aw, (w)), (b), (acc))
#define HX_D4(b, w) HX_D(b.s3, (w) + 3, HX_D(b.s2, (w) + 2, HX_D(b.s1, (w) + 1, HX_D(b.s0, (w), 0))))
inline float4 hx_row(__global const char* a, int m, const uint8 lo, const uint8 hi) {
  const uint aw = intel_sub_group_block_read((__global const uint*)(a + (size_t)m * 256));
  const uint4 b0 = lo.lo, b1 = lo.hi, b2 = hi.lo, b3 = hi.hi;
  const int4 s = (int4)(HX_D4(b0, 0), HX_D4(b1, 4), HX_D4(b2, 8), HX_D4(b3, 12));
#ifdef HX_Q8S
  return convert_float4(s);
#elif defined(HX_Q4S)  // (the row's sums of values 0..31 (words 0-7, lanes 0-7) and 32..63 (lanes 8-15))
  int o = dot_4x8packed_ss_int(aw, 0x01010101u);
  o += intel_sub_group_shuffle_xor(o, 1);
  o += intel_sub_group_shuffle_xor(o, 2);
  o += intel_sub_group_shuffle_xor(o, 4);
  return (float4)((float)(s.x + s.y), (float)(s.z + s.w), (float)HX_BCAST(o, 0), (float)HX_BCAST(o, 8));
#else
  return (float4)((float)(s.x + s.y), (float)(s.z + s.w), 0.0f, 0.0f);
#endif
}
inline void hx_sums(__global const char* a, int m0, const uint8 lo, const uint8 hi, float8* c) {
  const float4 r0 = hx_row(a, m0, lo, hi), r1 = hx_row(a, m0 + 1, lo, hi), r2 = hx_row(a, m0 + 2, lo, hi),
               r3 = hx_row(a, m0 + 3, lo, hi), r4 = hx_row(a, m0 + 4, lo, hi), r5 = hx_row(a, m0 + 5, lo, hi),
               r6 = hx_row(a, m0 + 6, lo, hi), r7 = hx_row(a, m0 + 7, lo, hi);
  c[0] = (float8)(r0.x, r1.x, r2.x, r3.x, r4.x, r5.x, r6.x, r7.x);
  c[1] = (float8)(r0.y, r1.y, r2.y, r3.y, r4.y, r5.y, r6.y, r7.y);
#if defined(HX_Q8S) || defined(HX_Q4S)
  c[2] = (float8)(r0.z, r1.z, r2.z, r3.z, r4.z, r5.z, r6.z, r7.z);
  c[3] = (float8)(r0.w, r1.w, r2.w, r3.w, r4.w, r5.w, r6.w, r7.w);
#endif
}
#endif

#ifdef HX_Q8S
// (hc_gemm_q8s: each 16-value sum times its scale, then the row's scale, added in K order)
inline float8 hx_add(float8 r, const float8* s, const float4 d, const float8 a) {
  r = fma(d.x * s[0], a, r);
  r = fma(d.y * s[1], a, r);
  r = fma(d.z * s[2], a, r);
  return fma(d.w * s[3], a, r);
}
#elif defined(HX_Q4S)
// (hc_gemm_q4s: each 32-value group's sum times its scale less its min times the activations' sum, then the row's
//  scale, added in K order; d: the two groups' scales, then their mins)
inline float8 hx_add(float8 r, const float8* s, const float4 d, const float8 a) {
  r = fma(d.x * s[0] - d.z * s[2], a, r);
  return fma(d.y * s[1] - d.w * s[3], a, r);
}
#endif

#ifdef HX_W4
// (eight rows' four sums of one column, as hx_sums leaves them: component p = row p. Named values, no arrays: the
//  compiler put arrays of rows in private memory, 29 KB spilled a thread)
inline void hx_col8(__global const char* a, int mt, const uint8 lo, const uint8 hi, float8* c) {
  const float4 u0 = hx_row(a, mt + 0, lo, hi), u1 = hx_row(a, mt + 1, lo, hi), u2 = hx_row(a, mt + 2, lo, hi),
               u3 = hx_row(a, mt + 3, lo, hi), u4 = hx_row(a, mt + 4, lo, hi), u5 = hx_row(a, mt + 5, lo, hi),
               u6 = hx_row(a, mt + 6, lo, hi), u7 = hx_row(a, mt + 7, lo, hi);
  c[0] = (float8)(u0.x, u1.x, u2.x, u3.x, u4.x, u5.x, u6.x, u7.x);
  c[1] = (float8)(u0.y, u1.y, u2.y, u3.y, u4.y, u5.y, u6.y, u7.y);
  c[2] = (float8)(u0.z, u1.z, u2.z, u3.z, u4.z, u5.z, u6.z, u7.z);
  c[3] = (float8)(u0.w, u1.w, u2.w, u3.w, u4.w, u5.w, u6.w, u7.w);
}
#endif

// 8 rows' scales, the same in every lane
inline float8 hx_scales(__global const float* a) {
  const float v = as_float(intel_sub_group_block_read((__global const uint*)a));
  return (float8)(HX_BCAST(v, 0), HX_BCAST(v, 1), HX_BCAST(v, 2), HX_BCAST(v, 3), HX_BCAST(v, 4), HX_BCAST(v, 5),
                  HX_BCAST(v, 6), HX_BCAST(v, 7));
}
#define HX_XN(p) as_float(intel_sub_group_block_read((__global const uint*)(x + (size_t)(p) * HCE)))
#define HX_OUT(p, v) intel_sub_group_block_write((__global uint*)(o + (size_t)(p) * E), as_uint(v))

// mixed [M][E] = mean over the streams c of xn[m][c][i] * sigmoid(gate[m][c][i]), gate = W x a, in two int8 passes:
// aq0 / asc0 the rows' values [M][256] and scales [M], aq1 / asc1 their rounding residual's. xn's rows past the chunk's
// tokens are zeros (hc_norm_quant), so the mean's are too.
// -DHX_RES (ARC_HC_CNORM): xn not stored: xn is the streams themselves (r0 = 0), times rinv [HC][M] and nw [HC][E],
// which hc_norm_quant -DHN_RINV computed and read.
// grid (E, M / HX_TM), local (16, n): the sub-groups along y share their columns' weights in L1.
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void hc_upmix(__global const uint* restrict wq, __global const uint* restrict wh,
                       __global const char* restrict aq0, __global const float* restrict asc0,
                       __global const char* restrict aq1, __global const float* restrict asc1,
                       __global const float* restrict xn, int E, int HC, __global float* restrict mixed
#ifdef HX_RES
                       , __global const float* restrict nw, __global const float* restrict rinv
#endif
                       ) {
  const int gc = get_group_id(0), m0 = get_global_id(1) * HX_TM, lane = get_sub_group_local_id(), HCE = HC * E;
  const float inv_hc = 1.0f / (float)HC;
  float8 acc[HX_T8];
#pragma unroll
  for (int t = 0; t < HX_T8; ++t) acc[t] = (float8)(0.0f);
  for (int c = 0; c < HC; ++c) {
#if defined(HX_Q8S) || defined(HX_Q4S)
    const int n = c * E + gc * SG + lane;
#ifdef HX_Q4S
    __global const uchar* wp = (__global const uchar*)wq + (size_t)n * 192;
#else
    __global const uchar* wp = (__global const uchar*)wq + (size_t)n * 320;
#endif
    __global const float* wd = (__global const float*)wp;
    __global const uint* wv = (__global const uint*)(wp + 64);
#else
    const int g = (c * E) / SG + gc;
    __global const uint* wd = wh + (size_t)g * 8 * SG;
    __global const uint* wv = wq + (size_t)g * (64 * SG);
#endif
#ifdef HX_RES
    const float nwv = as_float(intel_sub_group_block_read((__global const uint*)(nw + c * E + gc * SG)));
#endif
#ifdef HX_AHEAD  // (this stream's rows (and 1 / rms) read before its products, their latency behind the DPAS work)
    float8 xa[HX_T8];
#ifdef HX_RES
    float8 ra[HX_T8];
#endif
#pragma unroll
    for (int t = 0; t < HX_T8; ++t) {
      const int mt = m0 + 8 * t;
      __global const float* x = xn + (size_t)mt * HCE + c * E + gc * SG;
      xa[t] = (float8)(HX_XN(0), HX_XN(1), HX_XN(2), HX_XN(3), HX_XN(4), HX_XN(5), HX_XN(6), HX_XN(7));
#ifdef HX_RES
      ra[t] = hx_scales(rinv + (size_t)c * get_global_size(1) * HX_TM + mt);
#endif
    }
#endif
    float8 s0[HX_T8], s1[HX_T8];
#pragma unroll
    for (int t = 0; t < HX_T8; ++t) s0[t] = s1[t] = (float8)(0.0f);
#ifdef HX_CHAIN  // (the whole first pass, then the second onto it)
#pragma unroll
    for (int ps = 0; ps < 2; ++ps)
#endif
    HX_JLOOP
    for (int j = 0; j < 4; ++j) {
#ifdef HX_Q4S
      const uint8 lo = hx_q4(vload4(2 * j, wv)), hi = hx_q4(vload4(2 * j + 1, wv));
      const float4 d = (float4)(vload2(j, wd), vload2(j, wd + 8));
#elif defined(HX_Q8S)
      const uint8 lo = vload8(2 * j, wv), hi = vload8(2 * j + 1, wv);
      const float4 d = vload4(j, wd);
#else
      const uint8 lo = intel_sub_group_block_read8(wv + 16 * j * SG),
                  hi = intel_sub_group_block_read8(wv + (16 * j + 8) * SG);
      const float2 d = as_float2(intel_sub_group_block_read2(wd + 2 * j * SG));
#endif
#pragma unroll
      for (int t = 0; t < HX_T8; ++t) {
        const int mt = m0 + 8 * t;
        float8 s[HX_NC];
#ifdef HX_CHAIN
        hx_sums((ps ? aq1 : aq0) + 64 * j, mt, lo, hi, s);
        s0[t] = hx_add(s0[t], s, d, hx_scales((ps ? asc1 : asc0) + mt));
#elif defined(HX_Q8S) || defined(HX_Q4S)
        hx_sums(aq0 + 64 * j, mt, lo, hi, s);
        s0[t] = hx_add(s0[t], s, d, hx_scales(asc0 + mt));
        hx_sums(aq1 + 64 * j, mt, lo, hi, s);
        s1[t] = hx_add(s1[t], s, d, hx_scales(asc1 + mt));
#else
        hx_sums(aq0 + 64 * j, mt, lo, hi, s);
        s0[t] = fma((float8)(d.x), s[0], fma((float8)(d.y), s[1], s0[t]));
        hx_sums(aq1 + 64 * j, mt, lo, hi, s);
        s1[t] = fma((float8)(d.x), s[0], fma((float8)(d.y), s[1], s1[t]));
#endif
      }
    }
#pragma unroll
    for (int t = 0; t < HX_T8; ++t) {
      const int mt = m0 + 8 * t;
#if defined(HX_CHAIN)
      const float8 gate = s0[t];
#elif defined(HX_Q8S) || defined(HX_Q4S)
      const float8 gate = s0[t] + s1[t];
#else  // (gemm.cl: the row's scale after the superblock's sum)
      const float8 gate = fma(hx_scales(asc0 + mt), s0[t], (float8)(0.0f)) +
                          fma(hx_scales(asc1 + mt), s1[t], (float8)(0.0f));
#endif
#ifdef HX_AHEAD
      const float8 xv = xa[t];
#else
      __global const float* x = xn + (size_t)mt * HCE + c * E + gc * SG;
      const float8 xv = (float8)(HX_XN(0), HX_XN(1), HX_XN(2), HX_XN(3), HX_XN(4), HX_XN(5), HX_XN(6), HX_XN(7));
#endif
#ifdef HX_RES  // (hc_norm_quant's xn: the stream x 1 / rms x w; rows past the tokens, 1 / rms 0, are zeros)
#ifdef HX_AHEAD
      const float8 r = ra[t];
#else
      const float8 r = hx_scales(rinv + (size_t)c * get_global_size(1) * HX_TM + mt);
#endif
      const float8 xs = select(xv * r * nwv, (float8)(0.0f), isequal(r, (float8)(0.0f)));
#else
      const float8 xs = xv;
#endif
      acc[t] += xs / (1.0f + exp(-gate));
    }
  }
#pragma unroll
  for (int t = 0; t < HX_T8; ++t) {
    __global float* o = mixed + (size_t)(m0 + 8 * t) * E + gc * SG;
    const float8 v = acc[t] * inv_hc;
    HX_OUT(0, v.s0); HX_OUT(1, v.s1); HX_OUT(2, v.s2); HX_OUT(3, v.s3);
    HX_OUT(4, v.s4); HX_OUT(5, v.s5); HX_OUT(6, v.s6); HX_OUT(7, v.s7);
  }
}

#ifdef HX_SG8
// hc_upmix on 8-lane sub-groups (the Arc 130T / 125H: 8-lane XMX, zero/gemm/strategies/mixer.h): 16 columns a sub-group
// in two blocks of 8, the int8 products on the 8-lane DPAS (as hc_down2_sg8 below). Q8_0 rows only. The same integer
// sums and the same float expressions in the same order as the 16-lane form: bit for bit (checked at its first use).
#if defined(HX_Q8S) || defined(HX_CHAIN) || defined(HX_AHEAD) || defined(HX_XMX)
#error "HX_SG8: the Q8_0 rows, the plain loop"
#endif
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_upmix_sg8(__global const uint* restrict wq, __global const uint* restrict wh,
                           __global const char* restrict aq0, __global const float* restrict asc0,
                           __global const char* restrict aq1, __global const float* restrict asc1,
                           __global const float* restrict xn, int E, int HC, __global float* restrict mixed
#ifdef HX_RES
                           , __global const float* restrict nw, __global const float* restrict rinv
#endif
                           ) {
  const int gc = get_group_id(0), m0 = get_global_id(1) * HX_TM, lane = get_sub_group_local_id(), HCE = HC * E;
  const float inv_hc = 1.0f / (float)HC;
  float8 acc[HX_T8][2];
#pragma unroll
  for (int t = 0; t < HX_T8; ++t) acc[t][0] = acc[t][1] = (float8)(0.0f);
  for (int c = 0; c < HC; ++c) {
    const int g = (c * E) / 16 + gc;
    __global const uint* wd = wh + (size_t)g * 8 * 16;
    __global const uint* wv = wq + (size_t)g * (64 * 16);
    // (the 8 scales of the 16 columns: two reads of 8 words, as the values below)
    const uint8 h0 = intel_sub_group_block_read8(wd), h1 = intel_sub_group_block_read8(wd + 64);
    const float d0[8] = {as_float(h0.s0), as_float(h0.s2), as_float(h0.s4), as_float(h0.s6),
                         as_float(h1.s0), as_float(h1.s2), as_float(h1.s4), as_float(h1.s6)};
    const float d1[8] = {as_float(h0.s1), as_float(h0.s3), as_float(h0.s5), as_float(h0.s7),
                         as_float(h1.s1), as_float(h1.s3), as_float(h1.s5), as_float(h1.s7)};
#ifdef HX_RES
    const float nw0 = as_float(intel_sub_group_block_read((__global const uint*)(nw + c * E + gc * 16))),
                nw1 = as_float(intel_sub_group_block_read((__global const uint*)(nw + c * E + gc * 16 + 8)));
#endif
    float8 s0[HX_T8][2], s1[HX_T8][2];
#pragma unroll
    for (int t = 0; t < HX_T8; ++t) s0[t][0] = s0[t][1] = s1[t][0] = s1[t][1] = (float8)(0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __global const uint* dp = wv + 16 * j * 16;
      const uint8 q0 = intel_sub_group_block_read8(dp), q1 = intel_sub_group_block_read8(dp + 64),
                  q2 = intel_sub_group_block_read8(dp + 128), q3 = intel_sub_group_block_read8(dp + 192);
      const int8 lo0 = as_int8((uint8)(q0.s0, q0.s2, q0.s4, q0.s6, q1.s0, q1.s2, q1.s4, q1.s6));
      const int8 lo1 = as_int8((uint8)(q0.s1, q0.s3, q0.s5, q0.s7, q1.s1, q1.s3, q1.s5, q1.s7));
      const int8 hi0 = as_int8((uint8)(q2.s0, q2.s2, q2.s4, q2.s6, q3.s0, q3.s2, q3.s4, q3.s6));
      const int8 hi1 = as_int8((uint8)(q2.s1, q2.s3, q2.s5, q2.s7, q3.s1, q3.s3, q3.s5, q3.s7));
#pragma unroll
      for (int t = 0; t < HX_T8; ++t) {
        const int mt = m0 + 8 * t;
#pragma unroll
        for (int ps = 0; ps < 2; ++ps) {
          uint2 r[8];
#pragma unroll
          for (int p = 0; p < 8; ++p)
            r[p] = intel_sub_group_block_read2((__global const uint*)((ps ? aq1 : aq0) + 64 * j + (size_t)(mt + p) * 256));
          const int8 al = (int8)(r[0].s0, r[1].s0, r[2].s0, r[3].s0, r[4].s0, r[5].s0, r[6].s0, r[7].s0);
          const int8 ah = (int8)(r[0].s1, r[1].s1, r[2].s1, r[3].s1, r[4].s1, r[5].s1, r[6].s1, r[7].s1);
          const float8 c00 = convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(al, lo0, (int8)(0)));
          const float8 c01 = convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(al, lo1, (int8)(0)));
          const float8 c02 = convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(ah, hi0, (int8)(0)));
          const float8 c03 = convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(ah, hi1, (int8)(0)));
          if (ps == 0) {
            s0[t][0] = fma((float8)(d0[2 * j]), c00, fma((float8)(d0[2 * j + 1]), c02, s0[t][0]));
            s0[t][1] = fma((float8)(d1[2 * j]), c01, fma((float8)(d1[2 * j + 1]), c03, s0[t][1]));
          } else {
            s1[t][0] = fma((float8)(d0[2 * j]), c00, fma((float8)(d0[2 * j + 1]), c02, s1[t][0]));
            s1[t][1] = fma((float8)(d1[2 * j]), c01, fma((float8)(d1[2 * j + 1]), c03, s1[t][1]));
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < HX_T8; ++t) {
      const int mt = m0 + 8 * t;
      // (gemm.cl: the row's scale after the superblock's sum)
      const float8 a0 = hx_scales(asc0 + mt), a1 = hx_scales(asc1 + mt);
      const float8 gate0 = fma(a0, s0[t][0], (float8)(0.0f)) + fma(a1, s1[t][0], (float8)(0.0f));
      const float8 gate1 = fma(a0, s0[t][1], (float8)(0.0f)) + fma(a1, s1[t][1], (float8)(0.0f));
      __global const float* x = xn + (size_t)mt * HCE + c * E + gc * 16;
#define HX8_XN(p, o) as_float(intel_sub_group_block_read((__global const uint*)(x + (p) * HCE + (o))))
      const float8 xv0 = (float8)(HX8_XN(0, 0), HX8_XN(1, 0), HX8_XN(2, 0), HX8_XN(3, 0), HX8_XN(4, 0), HX8_XN(5, 0),
                                  HX8_XN(6, 0), HX8_XN(7, 0));
      const float8 xv1 = (float8)(HX8_XN(0, 8), HX8_XN(1, 8), HX8_XN(2, 8), HX8_XN(3, 8), HX8_XN(4, 8), HX8_XN(5, 8),
                                  HX8_XN(6, 8), HX8_XN(7, 8));
#ifdef HX_RES  // (hc_norm_quant's xn: the stream x 1 / rms x w; rows past the tokens, 1 / rms 0, are zeros)
      const float8 r = hx_scales(rinv + (size_t)c * get_global_size(1) * HX_TM + mt);
      const float8 xs0 = select(xv0 * r * nw0, (float8)(0.0f), isequal(r, (float8)(0.0f)));
      const float8 xs1 = select(xv1 * r * nw1, (float8)(0.0f), isequal(r, (float8)(0.0f)));
#else
      const float8 xs0 = xv0, xs1 = xv1;
#endif
      acc[t][0] += xs0 / (1.0f + exp(-gate0));
      acc[t][1] += xs1 / (1.0f + exp(-gate1));
    }
  }
#pragma unroll
  for (int t = 0; t < HX_T8; ++t) {
    const float8 v0 = acc[t][0] * inv_hc, v1 = acc[t][1] * inv_hc;
    const float f0[8] = {v0.s0, v0.s1, v0.s2, v0.s3, v0.s4, v0.s5, v0.s6, v0.s7};
    const float f1[8] = {v1.s0, v1.s1, v1.s2, v1.s3, v1.s4, v1.s5, v1.s6, v1.s7};
    __global uint* o = (__global uint*)(mixed + (size_t)(m0 + 8 * t) * E + gc * 16);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      intel_sub_group_block_write(o + (size_t)p * E, as_uint(f0[p]));
      intel_sub_group_block_write(o + (size_t)p * E + 8, as_uint(f1[p]));
    }
  }
}
#endif  // HX_SG8

#ifdef HX_W4
// hc_upmix with four columns a lane (64 a sub-group) and only the chunks of the low-rank input that are not zero
// (-DHX_JN, the host's ceil(hc_lr / 64); 4 without it). The streams xn, the norm weights and the mean are read and
// written four floats a lane (256 bytes a message instead of 64): that is where the time goes, the streams are read
// once, 134 MB a call at 34 % of the bandwidth with 64-byte messages. The chunks past the low rank multiply zero
// activations, so their sums are zero and add nothing (fma(d x 0, a, r) = r). The same products and the same float
// expressions in the same order as the 16-column form: bit for bit (checked at its first use).
// Q8S rows only (the low-rank input, one superblock a row), -DHX_RES as above.
#if !defined(HX_Q8S) || defined(HX_XMX) || defined(HX_AHEAD) || defined(HX_SG8)
#error "HX_W4: the Q8S rows, DP4a, the plain loop"
#endif
#ifndef HX_JN
#define HX_JN 4
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_upmix_w4(__global const uint* restrict wq, __global const uint* restrict wh,
                          __global const char* restrict aq0, __global const float* restrict asc0,
                          __global const char* restrict aq1, __global const float* restrict asc1,
                          __global const float* restrict xn, int E, int HC, __global float* restrict mixed
#ifdef HX_RES
                          , __global const float* restrict nw, __global const float* restrict rinv
#endif
                          ) {
  const int gc = get_group_id(0), m0 = get_global_id(1) * HX_TM, lane = get_sub_group_local_id(), HCE = HC * E;
  const float inv_hc = 1.0f / (float)HC;
  float8 acc[HX_T8][4];
#pragma unroll
  for (int t = 0; t < HX_T8; ++t)
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[t][k] = (float8)(0.0f);
  for (int c = 0; c < HC; ++c) {
    const int n0 = c * E + gc * 64 + 4 * lane;  // (this lane's four columns, their rows 320 bytes apart)
    __global const uchar* wp = (__global const uchar*)wq + (size_t)n0 * 320;
    __global const uint* wv[4] = {(__global const uint*)(wp + 64), (__global const uint*)(wp + 384),
                                  (__global const uint*)(wp + 704), (__global const uint*)(wp + 1024)};
    __global const float* wd[4] = {(__global const float*)wp, (__global const float*)(wp + 320),
                                   (__global const float*)(wp + 640), (__global const float*)(wp + 960)};
#ifdef HX_RES
    // (a block read gives lane l the four floats at 4 * l: the base is the sub-group's first column)
    const float4 nwv = as_float4(intel_sub_group_block_read4((__global const uint*)(nw + c * E + gc * 64)));
#endif
    float8 s0[HX_T8][4], s1[HX_T8][4];
#pragma unroll
    for (int t = 0; t < HX_T8; ++t)
#pragma unroll
      for (int k = 0; k < 4; ++k) s0[t][k] = s1[t][k] = (float8)(0.0f);
#ifdef HX_CHAIN  // (the whole first pass, then the second onto it)
#pragma unroll
    for (int ps = 0; ps < 2; ++ps)
#endif
#pragma unroll
    for (int j = 0; j < HX_JN; ++j) {
      // (each row's 8 words of the chunk's two halves, as the 16-column form reads them)
      const uint8 lo0 = vload8(2 * j, wv[0]), hi0 = vload8(2 * j + 1, wv[0]), lo1 = vload8(2 * j, wv[1]),
                  hi1 = vload8(2 * j + 1, wv[1]), lo2 = vload8(2 * j, wv[2]), hi2 = vload8(2 * j + 1, wv[2]),
                  lo3 = vload8(2 * j, wv[3]), hi3 = vload8(2 * j + 1, wv[3]);
      const float4 d0 = vload4(j, wd[0]), d1 = vload4(j, wd[1]), d2 = vload4(j, wd[2]), d3 = vload4(j, wd[3]);
#ifdef HX_CHAIN
      __global const char* aq = (ps ? aq1 : aq0) + 64 * j;
      __global const float* as = ps ? asc1 : asc0;
#pragma unroll
      for (int t = 0; t < HX_T8; ++t) {
        const int mt = m0 + 8 * t;
        const float8 a = hx_scales(as + mt);
        float8 c[4];
        hx_col8(aq, mt, lo0, hi0, c);
        s0[t][0] = hx_add(s0[t][0], c, d0, a);
        hx_col8(aq, mt, lo1, hi1, c);
        s0[t][1] = hx_add(s0[t][1], c, d1, a);
        hx_col8(aq, mt, lo2, hi2, c);
        s0[t][2] = hx_add(s0[t][2], c, d2, a);
        hx_col8(aq, mt, lo3, hi3, c);
        s0[t][3] = hx_add(s0[t][3], c, d3, a);
      }
#else
#pragma unroll
      for (int t = 0; t < HX_T8; ++t) {
        const int mt = m0 + 8 * t;
        const float8 a0 = hx_scales(asc0 + mt), a1 = hx_scales(asc1 + mt);
        float8 c[4], e[4];
        hx_col8(aq0 + 64 * j, mt, lo0, hi0, c), hx_col8(aq1 + 64 * j, mt, lo0, hi0, e);
        s0[t][0] = hx_add(s0[t][0], c, d0, a0), s1[t][0] = hx_add(s1[t][0], e, d0, a1);
        hx_col8(aq0 + 64 * j, mt, lo1, hi1, c), hx_col8(aq1 + 64 * j, mt, lo1, hi1, e);
        s0[t][1] = hx_add(s0[t][1], c, d1, a0), s1[t][1] = hx_add(s1[t][1], e, d1, a1);
        hx_col8(aq0 + 64 * j, mt, lo2, hi2, c), hx_col8(aq1 + 64 * j, mt, lo2, hi2, e);
        s0[t][2] = hx_add(s0[t][2], c, d2, a0), s1[t][2] = hx_add(s1[t][2], e, d2, a1);
        hx_col8(aq0 + 64 * j, mt, lo3, hi3, c), hx_col8(aq1 + 64 * j, mt, lo3, hi3, e);
        s0[t][3] = hx_add(s0[t][3], c, d3, a0), s1[t][3] = hx_add(s1[t][3], e, d3, a1);
      }
#endif
    }
#pragma unroll
    for (int t = 0; t < HX_T8; ++t) {
      const int mt = m0 + 8 * t;
      __global const float* x = xn + (size_t)mt * HCE + c * E + gc * 64;
      // (the 8 rows' four floats: one 4-word block read a row)
      float4 xr[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) xr[p] = as_float4(intel_sub_group_block_read4((__global const uint*)(x + (size_t)p * HCE)));
#define HXW_XV(k) (float8)(xr[0].s##k, xr[1].s##k, xr[2].s##k, xr[3].s##k, xr[4].s##k, xr[5].s##k, xr[6].s##k, xr[7].s##k)
#ifdef HX_CHAIN
      const float8 g0 = s0[t][0], g1 = s0[t][1], g2 = s0[t][2], g3 = s0[t][3];
#else
      const float8 a0 = hx_scales(asc0 + mt), a1 = hx_scales(asc1 + mt);
      const float8 g0 = fma(a0, s0[t][0], (float8)(0.0f)) + fma(a1, s1[t][0], (float8)(0.0f));
      const float8 g1 = fma(a0, s0[t][1], (float8)(0.0f)) + fma(a1, s1[t][1], (float8)(0.0f));
      const float8 g2 = fma(a0, s0[t][2], (float8)(0.0f)) + fma(a1, s1[t][2], (float8)(0.0f));
      const float8 g3 = fma(a0, s0[t][3], (float8)(0.0f)) + fma(a1, s1[t][3], (float8)(0.0f));
#endif
#ifdef HX_RES  // (hc_norm_quant's xn: the stream x 1 / rms x w; rows past the tokens, 1 / rms 0, are zeros)
      const float8 r = hx_scales(rinv + (size_t)c * get_global_size(1) * HX_TM + mt);
      const float8 z8 = (float8)(0.0f);
      const float8 x0 = select(HXW_XV(0) * r * nwv.s0, z8, isequal(r, z8));
      const float8 x1 = select(HXW_XV(1) * r * nwv.s1, z8, isequal(r, z8));
      const float8 x2 = select(HXW_XV(2) * r * nwv.s2, z8, isequal(r, z8));
      const float8 x3 = select(HXW_XV(3) * r * nwv.s3, z8, isequal(r, z8));
#else
      const float8 x0 = HXW_XV(0), x1 = HXW_XV(1), x2 = HXW_XV(2), x3 = HXW_XV(3);
#endif
      acc[t][0] += x0 / (1.0f + exp(-g0));
      acc[t][1] += x1 / (1.0f + exp(-g1));
      acc[t][2] += x2 / (1.0f + exp(-g2));
      acc[t][3] += x3 / (1.0f + exp(-g3));
    }
  }
#pragma unroll
  for (int t = 0; t < HX_T8; ++t) {
    const float8 v0 = acc[t][0] * inv_hc, v1 = acc[t][1] * inv_hc, v2 = acc[t][2] * inv_hc, v3 = acc[t][3] * inv_hc;
    const float f0[8] = {v0.s0, v0.s1, v0.s2, v0.s3, v0.s4, v0.s5, v0.s6, v0.s7};
    const float f1[8] = {v1.s0, v1.s1, v1.s2, v1.s3, v1.s4, v1.s5, v1.s6, v1.s7};
    const float f2[8] = {v2.s0, v2.s1, v2.s2, v2.s3, v2.s4, v2.s5, v2.s6, v2.s7};
    const float f3[8] = {v3.s0, v3.s1, v3.s2, v3.s3, v3.s4, v3.s5, v3.s6, v3.s7};
    __global uint* o = (__global uint*)(mixed + (size_t)(m0 + 8 * t) * E + gc * 64);
#pragma unroll
    for (int p = 0; p < 8; ++p)
      intel_sub_group_block_write4(o + (size_t)p * E, as_uint4((float4)(f0[p], f1[p], f2[p], f3[p])));
  }
}
#endif  // HX_W4

// hc_down2 (ARC_HC_DOWN2, zero/gemm/strategies/mixer.h): a prompt chunk's down projection of both int8 passes in one
// launch, in place of gemm.cl's two (QTYPE 8, per-256 activation scales, the second accumulating onto the first).
// Each weight superblock is read once for both passes' rows. Bit for bit those launches': the integer sums are exact,
// each pass's float sums are made with gemm.cl's expressions in its order (per 32-block fma(dlo, c0, fma(dhi, c1, s)),
// per superblock fma(a, s, r)), and C = r1 + r0 is the second launch's v += C.
// Options: -DHD_TM=16 / 32 tokens a sub-group; -DHD_XMX the products on 16-lane DPAS (with -DTILE_EMU emulated), else
// DP4a. Weights: gemm.cl's W8 form of Q8_0 (16 columns a group, 64 words a superblock a lane, a header of 8 scales).
// grid (16 x N / 16, M / HD_TM), local (16, 1).
#ifdef HD_TM
#define HD_T8 (HD_TM / 8)
// the int8 sums of 8 rows (component r = row mt + r, row stride K) x 16 columns over one 64-value chunk: c[0] values
// 0..31, c[1] 32..63
inline void hd_sums(__global const char* a, int mt, int K, const uint8 lo, const uint8 hi, float8* c) {
#ifdef HD_XMX
  short ta[8], tb[8];
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    __global const char* rp = a + (size_t)(mt + p) * K;
    ta[p] = as_short(intel_sub_group_block_read_us((__global const ushort*)rp));
    tb[p] = as_short(intel_sub_group_block_read_us((__global const ushort*)(rp + 32)));
  }
  const short8 al = (short8)(ta[0], ta[1], ta[2], ta[3], ta[4], ta[5], ta[6], ta[7]);
  const short8 ah = (short8)(tb[0], tb[1], tb[2], tb[3], tb[4], tb[5], tb[6], tb[7]);
  c[0] = convert_float8(tile_i8_r8(al, as_int8(lo), (int8)(0)));
  c[1] = convert_float8(tile_i8_r8(ah, as_int8(hi), (int8)(0)));
#else
  const uint l[8] = {lo.s0, lo.s1, lo.s2, lo.s3, lo.s4, lo.s5, lo.s6, lo.s7};
  const uint h[8] = {hi.s0, hi.s1, hi.s2, hi.s3, hi.s4, hi.s5, hi.s6, hi.s7};
  int s0[8], s1[8];
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const uint aw = intel_sub_group_block_read((__global const uint*)(a + (size_t)(mt + p) * K));
    int x = 0, y = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      x += dot_4x8packed_ss_int(HX_BCAST(aw, w), l[w]);
      y += dot_4x8packed_ss_int(HX_BCAST(aw, w + 8), h[w]);
    }
    s0[p] = x, s1[p] = y;
  }
  c[0] = convert_float8((int8)(s0[0], s0[1], s0[2], s0[3], s0[4], s0[5], s0[6], s0[7]));
  c[1] = convert_float8((int8)(s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], s1[6], s1[7]));
#endif
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void hc_down2(__global const uint* restrict wq, __global const uint* restrict wh,
                       __global const char* restrict aq0, __global const float* restrict asc0,
                       __global const char* restrict aq1, __global const float* restrict asc1,
                       __global float* restrict C, int M, int K, int ldc) {
  const int g = get_group_id(0), m0 = get_global_id(1) * HD_TM, nsb = K / 256;
  __global const uint* wqp = wq + (size_t)g * nsb * (64 * SG);
  __global const uint* whp = wh + (size_t)g * nsb * (8 * SG);
  float8 r0[HD_T8], r1[HD_T8];
#pragma unroll
  for (int t = 0; t < HD_T8; ++t) r0[t] = r1[t] = (float8)(0.0f);
  for (int s = 0; s < nsb; ++s) {
    const uint8 h = intel_sub_group_block_read8(whp + s * 8 * SG);
    const float d8[8] = {as_float(h.s0), as_float(h.s1), as_float(h.s2), as_float(h.s3),
                         as_float(h.s4), as_float(h.s5), as_float(h.s6), as_float(h.s7)};
    float8 i0[HD_T8], i1[HD_T8];
#pragma unroll
    for (int t = 0; t < HD_T8; ++t) i0[t] = i1[t] = (float8)(0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __global const uint* dp = wqp + (s * 4 + j) * 16 * SG;
      const uint8 lo = intel_sub_group_block_read8(dp), hi = intel_sub_group_block_read8(dp + 8 * SG);
      const float dlo = d8[2 * j], dhi = d8[2 * j + 1];
#pragma unroll
      for (int t = 0; t < HD_T8; ++t) {
        float8 c[2];
        hd_sums(aq0 + s * 256 + j * 64, m0 + 8 * t, K, lo, hi, c);
        i0[t] = fma((float8)(dlo), c[0], fma((float8)(dhi), c[1], i0[t]));
        hd_sums(aq1 + s * 256 + j * 64, m0 + 8 * t, K, lo, hi, c);
        i1[t] = fma((float8)(dlo), c[0], fma((float8)(dhi), c[1], i1[t]));
      }
    }
#pragma unroll
    for (int t = 0; t < HD_T8; ++t) {
      r0[t] = fma(hx_scales(asc0 + (size_t)s * M + m0 + 8 * t), i0[t], r0[t]);
      r1[t] = fma(hx_scales(asc1 + (size_t)s * M + m0 + 8 * t), i1[t], r1[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < HD_T8; ++t) {
    const float8 v = r1[t] + r0[t];
    __global uint* cp = (__global uint*)(C + (size_t)(m0 + 8 * t) * ldc + g * SG);
    intel_sub_group_block_write(cp, as_uint(v.s0));
    intel_sub_group_block_write(cp + ldc, as_uint(v.s1));
    intel_sub_group_block_write(cp + 2 * ldc, as_uint(v.s2));
    intel_sub_group_block_write(cp + 3 * ldc, as_uint(v.s3));
    intel_sub_group_block_write(cp + 4 * ldc, as_uint(v.s4));
    intel_sub_group_block_write(cp + 5 * ldc, as_uint(v.s5));
    intel_sub_group_block_write(cp + 6 * ldc, as_uint(v.s6));
    intel_sub_group_block_write(cp + 7 * ldc, as_uint(v.s7));
  }
}

#ifdef HD_SG8
// hc_down2 on 8-lane sub-groups (the Arc 130T / 125H: 8-lane XMX, zero/gemm/strategies/mixer.h form 4): 16 columns a
// sub-group in two blocks of 8, the int8 products on the 8-lane DPAS (k = 32; a: component r = row r's 4 values at
// 4 * lane of the 32, b: lane n = column n, component w = its values 4w .. 4w + 3). The weight layout is gemm.cl's
// (16 columns interleaved), so a block read of 8 words gives lane l the words of column l in components 0, 2, 4, 6 and
// those of column l + 8 in 1, 3, 5, 7. The same integer sums and the same float expressions in the same order as the
// 16-lane form: bit for bit (checked at its first use).
__attribute__((intel_reqd_sub_group_size(8)))
__kernel void hc_down2_sg8(__global const uint* restrict wq, __global const uint* restrict wh,
                           __global const char* restrict aq0, __global const float* restrict asc0,
                           __global const char* restrict aq1, __global const float* restrict asc1,
                           __global float* restrict C, int M, int K, int ldc) {
  const int g = get_group_id(0), m0 = get_global_id(1) * HD_TM, nsb = K / 256;
  __global const uint* wqp = wq + (size_t)g * nsb * (64 * 16);
  __global const uint* whp = wh + (size_t)g * nsb * (8 * 16);
  float8 r0[HD_T8][2], r1[HD_T8][2];
#pragma unroll
  for (int t = 0; t < HD_T8; ++t) r0[t][0] = r0[t][1] = r1[t][0] = r1[t][1] = (float8)(0.0f);
  for (int s = 0; s < nsb; ++s) {
    // (the 8 scales of the 16 columns, as the values below: two reads of 8 words)
    const uint8 h0 = intel_sub_group_block_read8(whp + s * 8 * 16), h1 = intel_sub_group_block_read8(whp + s * 8 * 16 + 64);
    const float d0[8] = {as_float(h0.s0), as_float(h0.s2), as_float(h0.s4), as_float(h0.s6),
                         as_float(h1.s0), as_float(h1.s2), as_float(h1.s4), as_float(h1.s6)};
    const float d1[8] = {as_float(h0.s1), as_float(h0.s3), as_float(h0.s5), as_float(h0.s7),
                         as_float(h1.s1), as_float(h1.s3), as_float(h1.s5), as_float(h1.s7)};
    float8 i0[HD_T8][2], i1[HD_T8][2];
#pragma unroll
    for (int t = 0; t < HD_T8; ++t) i0[t][0] = i0[t][1] = i1[t][0] = i1[t][1] = (float8)(0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      __global const uint* dp = wqp + (s * 4 + j) * 16 * 16;
      const uint8 q0 = intel_sub_group_block_read8(dp), q1 = intel_sub_group_block_read8(dp + 64),
                  q2 = intel_sub_group_block_read8(dp + 128), q3 = intel_sub_group_block_read8(dp + 192);
      const int8 lo0 = as_int8((uint8)(q0.s0, q0.s2, q0.s4, q0.s6, q1.s0, q1.s2, q1.s4, q1.s6));
      const int8 lo1 = as_int8((uint8)(q0.s1, q0.s3, q0.s5, q0.s7, q1.s1, q1.s3, q1.s5, q1.s7));
      const int8 hi0 = as_int8((uint8)(q2.s0, q2.s2, q2.s4, q2.s6, q3.s0, q3.s2, q3.s4, q3.s6));
      const int8 hi1 = as_int8((uint8)(q2.s1, q2.s3, q2.s5, q2.s7, q3.s1, q3.s3, q3.s5, q3.s7));
      const float dlo0 = d0[2 * j], dhi0 = d0[2 * j + 1], dlo1 = d1[2 * j], dhi1 = d1[2 * j + 1];
#pragma unroll
      for (int t = 0; t < HD_T8; ++t) {
        const int mt = m0 + 8 * t;
#pragma unroll
        for (int ps = 0; ps < 2; ++ps) {
          // (8 rows' words at 4 * lane of each half of the chunk: one 2-word block read a row)
          uint2 r[8];
#pragma unroll
          for (int p = 0; p < 8; ++p)
            r[p] = intel_sub_group_block_read2(
                (__global const uint*)((ps ? aq1 : aq0) + s * 256 + j * 64 + (size_t)(mt + p) * K));
          const int8 al = (int8)(r[0].s0, r[1].s0, r[2].s0, r[3].s0, r[4].s0, r[5].s0, r[6].s0, r[7].s0);
          const int8 ah = (int8)(r[0].s1, r[1].s1, r[2].s1, r[3].s1, r[4].s1, r[5].s1, r[6].s1, r[7].s1);
          const float8 c00 = convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(al, lo0, (int8)(0)));
          const float8 c01 = convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(al, lo1, (int8)(0)));
          const float8 c02 = convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(ah, hi0, (int8)(0)));
          const float8 c03 = convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(ah, hi1, (int8)(0)));
          if (ps == 0) {
            i0[t][0] = fma((float8)(dlo0), c00, fma((float8)(dhi0), c02, i0[t][0]));
            i0[t][1] = fma((float8)(dlo1), c01, fma((float8)(dhi1), c03, i0[t][1]));
          } else {
            i1[t][0] = fma((float8)(dlo0), c00, fma((float8)(dhi0), c02, i1[t][0]));
            i1[t][1] = fma((float8)(dlo1), c01, fma((float8)(dhi1), c03, i1[t][1]));
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < HD_T8; ++t) {
      const float8 sc0 = hx_scales(asc0 + (size_t)s * M + m0 + 8 * t), sc1 = hx_scales(asc1 + (size_t)s * M + m0 + 8 * t);
      r0[t][0] = fma(sc0, i0[t][0], r0[t][0]);
      r0[t][1] = fma(sc0, i0[t][1], r0[t][1]);
      r1[t][0] = fma(sc1, i1[t][0], r1[t][0]);
      r1[t][1] = fma(sc1, i1[t][1], r1[t][1]);
    }
  }
#pragma unroll
  for (int t = 0; t < HD_T8; ++t) {
    const float8 v0 = r1[t][0] + r0[t][0], v1 = r1[t][1] + r0[t][1];
    const float f0[8] = {v0.s0, v0.s1, v0.s2, v0.s3, v0.s4, v0.s5, v0.s6, v0.s7};
    const float f1[8] = {v1.s0, v1.s1, v1.s2, v1.s3, v1.s4, v1.s5, v1.s6, v1.s7};
    __global uint* cp = (__global uint*)(C + (size_t)(m0 + 8 * t) * ldc + g * 16);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      intel_sub_group_block_write(cp + (size_t)p * ldc, as_uint(f0[p]));
      intel_sub_group_block_write(cp + (size_t)p * ldc + 8, as_uint(f1[p]));
    }
  }
}
#endif  // HD_SG8
#endif
