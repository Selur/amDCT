// SPDX-License-Identifier: GPL-2.0-or-later
// arm64 kernels (NEON): the per-block work of the DCT loop. Bit-identical to the C models in kernels_c.cpp: the same
// 16-bit saturating butterflies, and the 32-bit sums of the matrix passes (wrap-around, so their order does not
// matter) computed on the transposed block, one row per lane. The quantisers of qtype 2-4, qtype 1 and the blindPP
// filter use the C kernels.
#include <arm_neon.h>

#include "blindPPcode.h"
#include "kernels.hpp"
#include "quant/quant.h"

namespace amdct {

namespace {

inline int16x8_t mulhi(int16x8_t a, int16x8_t b) {
  return vcombine_s16(vshrn_n_s32(vmull_s16(vget_low_s16(a), vget_low_s16(b)), 16),
                      vshrn_n_s32(vmull_high_s16(a, b), 16));
}

inline void transpose8(int16x8_t r[8]) {
  const int16x8_t t0 = vtrn1q_s16(r[0], r[1]), t1 = vtrn2q_s16(r[0], r[1]);
  const int16x8_t t2 = vtrn1q_s16(r[2], r[3]), t3 = vtrn2q_s16(r[2], r[3]);
  const int16x8_t t4 = vtrn1q_s16(r[4], r[5]), t5 = vtrn2q_s16(r[4], r[5]);
  const int16x8_t t6 = vtrn1q_s16(r[6], r[7]), t7 = vtrn2q_s16(r[6], r[7]);
  const int32x4_t u0 = vtrn1q_s32(vreinterpretq_s32_s16(t0), vreinterpretq_s32_s16(t2));
  const int32x4_t u2 = vtrn2q_s32(vreinterpretq_s32_s16(t0), vreinterpretq_s32_s16(t2));
  const int32x4_t u1 = vtrn1q_s32(vreinterpretq_s32_s16(t1), vreinterpretq_s32_s16(t3));
  const int32x4_t u3 = vtrn2q_s32(vreinterpretq_s32_s16(t1), vreinterpretq_s32_s16(t3));
  const int32x4_t u4 = vtrn1q_s32(vreinterpretq_s32_s16(t4), vreinterpretq_s32_s16(t6));
  const int32x4_t u6 = vtrn2q_s32(vreinterpretq_s32_s16(t4), vreinterpretq_s32_s16(t6));
  const int32x4_t u5 = vtrn1q_s32(vreinterpretq_s32_s16(t5), vreinterpretq_s32_s16(t7));
  const int32x4_t u7 = vtrn2q_s32(vreinterpretq_s32_s16(t5), vreinterpretq_s32_s16(t7));
  r[0] = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(u0), vreinterpretq_s64_s32(u4)));
  r[4] = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(u0), vreinterpretq_s64_s32(u4)));
  r[1] = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(u1), vreinterpretq_s64_s32(u5)));
  r[5] = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(u1), vreinterpretq_s64_s32(u5)));
  r[2] = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(u2), vreinterpretq_s64_s32(u6)));
  r[6] = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(u2), vreinterpretq_s64_s32(u6)));
  r[3] = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(u3), vreinterpretq_s64_s32(u7)));
  r[7] = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(u3), vreinterpretq_s64_s32(u7)));
}

// 32-bit lanes of a*b + c*d + e*f + g*h (+ add), wrap-around, as two halves
struct Sum {
  int32x4_t lo, hi;
};

inline Sum mul4(int16x8_t a, int16x8_t b, int16x8_t c, int16x8_t d, int16x8_t e, int16x8_t f, int16x8_t g,
                int16x8_t h) {
  int32x4_t lo = vmull_s16(vget_low_s16(a), vget_low_s16(b));
  int32x4_t hi = vmull_high_s16(a, b);
  lo = vmlal_s16(lo, vget_low_s16(c), vget_low_s16(d));
  hi = vmlal_high_s16(hi, c, d);
  lo = vmlal_s16(lo, vget_low_s16(e), vget_low_s16(f));
  hi = vmlal_high_s16(hi, e, f);
  lo = vmlal_s16(lo, vget_low_s16(g), vget_low_s16(h));
  hi = vmlal_high_s16(hi, g, h);
  return {lo, hi};
}

// Coefficient tables of the matrix passes, one row of the block per lane: tab[n] lane r = table of row r, entry n.
struct LaneTables {
  int16_t f[32][8];   // fdct
  int16_t fr[8][8];   // fdct rounders: [output k][row r]
  int16_t i[32][8];   // idct
  int32_t ir[8];      // idct rounders per row
};

// The tables of kernels_c.cpp (skal's fdct_sse2/idct_sse2)
const uint16_t kFTab[4][32] = {
    {0x4000, 0x4000, 0x58c5, 0x4b42, 0xdd5d, 0xac61, 0xa73b, 0xcdb7, 0x4000, 0x4000, 0x3249, 0x11a8, 0x539f, 0x22a3,
     0x4b42, 0xee58, 0x4000, 0xc000, 0x3249, 0xa73b, 0x539f, 0xdd5d, 0x4b42, 0xa73b, 0xc000, 0x4000, 0x11a8, 0x4b42,
     0x22a3, 0xac61, 0x11a8, 0xcdb7},
    {0x58c5, 0x58c5, 0x7b21, 0x6862, 0xcff5, 0x8c04, 0x84df, 0xba41, 0x58c5, 0x58c5, 0x45bf, 0x187e, 0x73fc, 0x300b,
     0x6862, 0xe782, 0x58c5, 0xa73b, 0x45bf, 0x84df, 0x73fc, 0xcff5, 0x6862, 0x84df, 0xa73b, 0x58c5, 0x187e, 0x6862,
     0x300b, 0x8c04, 0x187e, 0xba41},
    {0x539f, 0x539f, 0x73fc, 0x6254, 0xd2bf, 0x92bf, 0x8c04, 0xbe4d, 0x539f, 0x539f, 0x41b3, 0x1712, 0x6d41, 0x2d41,
     0x6254, 0xe8ee, 0x539f, 0xac61, 0x41b3, 0x8c04, 0x6d41, 0xd2bf, 0x6254, 0x8c04, 0xac61, 0x539f, 0x1712, 0x6254,
     0x2d41, 0x92bf, 0x1712, 0xbe4d},
    {0x4b42, 0x4b42, 0x6862, 0x587e, 0xd746, 0x9dac, 0x979e, 0xc4df, 0x4b42, 0x4b42, 0x3b21, 0x14c3, 0x6254, 0x28ba,
     0x587e, 0xeb3d, 0x4b42, 0xb4be, 0x3b21, 0x979e, 0x6254, 0xd746, 0x587e, 0x979e, 0xb4be, 0x4b42, 0x14c3, 0x587e,
     0x28ba, 0x9dac, 0x14c3, 0xc4df}};
const uint16_t kITab[4][32] = {
    {0x4000, 0x539f, 0x4000, 0x22a3, 0x4000, 0xdd5d, 0x4000, 0xac61, 0x4000, 0x22a3, 0xc000, 0xac61, 0xc000, 0x539f,
     0x4000, 0xdd5d, 0x58c5, 0x4b42, 0x4b42, 0xee58, 0x3249, 0xa73b, 0x11a8, 0xcdb7, 0x3249, 0x11a8, 0xa73b, 0xcdb7,
     0x11a8, 0x4b42, 0x4b42, 0xa73b},
    {0x58c5, 0x73fc, 0x58c5, 0x300b, 0x58c5, 0xcff5, 0x58c5, 0x8c04, 0x58c5, 0x300b, 0xa73b, 0x8c04, 0xa73b, 0x73fc,
     0x58c5, 0xcff5, 0x7b21, 0x6862, 0x6862, 0xe782, 0x45bf, 0x84df, 0x187e, 0xba41, 0x45bf, 0x187e, 0x84df, 0xba41,
     0x187e, 0x6862, 0x6862, 0x84df},
    {0x539f, 0x6d41, 0x539f, 0x2d41, 0x539f, 0xd2bf, 0x539f, 0x92bf, 0x539f, 0x2d41, 0xac61, 0x92bf, 0xac61, 0x6d41,
     0x539f, 0xd2bf, 0x73fc, 0x6254, 0x6254, 0xe8ee, 0x41b3, 0x8c04, 0x1712, 0xbe4d, 0x41b3, 0x1712, 0x8c04, 0xbe4d,
     0x1712, 0x6254, 0x6254, 0x8c04},
    {0x4b42, 0x6254, 0x4b42, 0x28ba, 0x4b42, 0xd746, 0x4b42, 0x9dac, 0x4b42, 0x28ba, 0xb4be, 0x9dac, 0xb4be, 0x6254,
     0x4b42, 0xd746, 0x6862, 0x587e, 0x587e, 0xeb3d, 0x3b21, 0x979e, 0x14c3, 0xc4df, 0x3b21, 0x14c3, 0x979e, 0xc4df,
     0x14c3, 0x587e, 0x587e, 0x979e}};
const int kRowTab[8] = {0, 1, 2, 3, 0, 3, 2, 1};
const int16_t kFRnd[8][8] = {{6, 8, 8, 8, 6, 8, 8, 8},  {10, 8, 8, 8, 8, 8, 8, 8}, {8, 8, 8, 8, 8, 8, 8, 8},
                             {8, 8, 8, 8, 8, 8, 8, 8},  {6, 8, 8, 8, 6, 8, 8, 8},  {8, 8, 8, 8, 8, 8, 8, 8},
                             {8, 8, 8, 8, 8, 8, 8, 8},  {8, 8, 8, 8, 8, 8, 8, 8}};  // per row, per output
const int32_t kIRnd[8] = {65536, 3597, 2260, 1203, 0, 120, 512, 512};

const LaneTables& lanes() {
  static const LaneTables t = [] {
    LaneTables l{};
    for (int r = 0; r < 8; r++) {
      for (int n = 0; n < 32; n++) {
        l.f[n][r] = int16_t(kFTab[kRowTab[r]][n]);
        l.i[n][r] = int16_t(kITab[kRowTab[r]][n]);
      }
      for (int k = 0; k < 8; k++) l.fr[k][r] = kFRnd[r][k];
      l.ir[r] = kIRnd[r];
    }
    return l;
  }();
  return t;
}

inline int16x8_t T(const int16_t (*tab)[8], int n) { return vld1q_s16(tab[n]); }

// ---- forward DCT ----

void fdct_neon(int16_t* block) {
  const int16x8_t tan1 = vdupq_n_s16(0x32ec), tan2 = vdupq_n_s16(0x6a0a), tan3 = vdupq_n_s16(int16_t(0xab0e));
  const int16x8_t sqrt2 = vdupq_n_s16(0x5a82), one = vdupq_n_s16(1);
  int16x8_t in[8];
  for (int k = 0; k < 8; k++) in[k] = vld1q_s16(block + 8 * k);

  // vertical LLM pass (lane = column), shift 3
  int16x8_t t7 = vqsubq_s16(in[0], in[7]), t0 = vqaddq_s16(in[7], in[0]);
  int16x8_t t5 = vqsubq_s16(in[2], in[5]), t2 = vqaddq_s16(in[5], in[2]);
  int16x8_t t4 = vqsubq_s16(in[3], in[4]), t3 = vqaddq_s16(in[4], in[3]);
  int16x8_t t6 = vqsubq_s16(in[1], in[6]), t1 = vqaddq_s16(in[6], in[1]);
  int16x8_t tm03 = vqsubq_s16(t0, t3), tm12 = vqsubq_s16(t1, t2);
  t3 = vqaddq_s16(t3, t3);
  t2 = vqaddq_s16(t2, t2);
  int16x8_t tp03 = vqaddq_s16(t3, tm03), tp12 = vqaddq_s16(t2, tm12);
  t5 = vshlq_n_s16(t5, 4);
  t6 = vshlq_n_s16(t6, 4);
  tp03 = vshlq_n_s16(tp03, 3);
  tp12 = vshlq_n_s16(tp12, 3);
  tm03 = vshlq_n_s16(tm03, 3);
  tm12 = vshlq_n_s16(tm12, 3);
  t4 = vshlq_n_s16(t4, 3);
  t7 = vshlq_n_s16(t7, 3);
  int16x8_t out[8];
  out[4] = vqsubq_s16(tp03, tp12);
  const int16x8_t diff = vqsubq_s16(t6, t5);
  tp12 = vqaddq_s16(tp12, tp12);
  t5 = vqaddq_s16(t5, t5);
  out[0] = vqaddq_s16(tp12, out[4]);
  const int16x8_t sum = vqaddq_s16(t5, diff);
  out[6] = vorrq_s16(vqsubq_s16(mulhi(tan2, tm03), tm12), one);
  out[2] = vorrq_s16(vqaddq_s16(mulhi(tan2, tm12), tm03), one);
  const int16x8_t tp65 = vorrq_s16(mulhi(sum, sqrt2), one);
  const int16x8_t tm65 = mulhi(diff, sqrt2);
  const int16x8_t tm465 = vqsubq_s16(t4, tm65), tm765 = vqsubq_s16(t7, tp65);
  const int16x8_t tp765 = vqaddq_s16(tp65, t7), tp465 = vqaddq_s16(tm65, t4);
  const int16x8_t a3 = vqaddq_s16(mulhi(tm465, tan3), tm465);
  const int16x8_t a1 = mulhi(tp465, tan1);
  const int16x8_t a5 = vqaddq_s16(mulhi(tm765, tan3), tm765);
  const int16x8_t a7 = mulhi(tp765, tan1);
  out[1] = vqaddq_s16(a1, tp765);
  out[3] = vqsubq_s16(tm765, a3);
  out[5] = vqaddq_s16(tm465, a5);
  out[7] = vqsubq_s16(a7, tp465);

  // horizontal matrix pass on the transposed block (lane = row)
  transpose8(out);
  const LaneTables& L = lanes();
  int16x8_t a[4], d[4];
  for (int k = 0; k < 4; k++) {
    a[k] = vqaddq_s16(out[k], out[7 - k]);
    d[k] = vqsubq_s16(out[k], out[7 - k]);
  }
  // per output k: the four products of fdctRow() (lo = outputs 0..3, hi = outputs 4..7)
  const Sum s[8] = {
      mul4(a[0], T(L.f, 0), a[1], T(L.f, 1), a[2], T(L.f, 8), a[3], T(L.f, 9)),
      mul4(d[0], T(L.f, 2), d[1], T(L.f, 3), d[2], T(L.f, 10), d[3], T(L.f, 11)),
      mul4(a[2], T(L.f, 4), a[3], T(L.f, 5), a[0], T(L.f, 12), a[1], T(L.f, 13)),
      mul4(d[2], T(L.f, 6), d[3], T(L.f, 7), d[0], T(L.f, 14), d[1], T(L.f, 15)),
      mul4(a[2], T(L.f, 24), a[3], T(L.f, 25), a[0], T(L.f, 16), a[1], T(L.f, 17)),
      mul4(d[2], T(L.f, 26), d[3], T(L.f, 27), d[0], T(L.f, 18), d[1], T(L.f, 19)),
      mul4(a[0], T(L.f, 28), a[1], T(L.f, 29), a[2], T(L.f, 20), a[3], T(L.f, 21)),
      mul4(d[0], T(L.f, 30), d[1], T(L.f, 31), d[2], T(L.f, 22), d[3], T(L.f, 23)),
  };
  for (int k = 0; k < 8; k++) {
    const int16x8_t v = vcombine_s16(vqshrn_n_s32(s[k].lo, 16), vqshrn_n_s32(s[k].hi, 16));
    out[k] = vshrq_n_s16(vqaddq_s16(v, T(L.fr, k)), 4);
  }
  transpose8(out);
  for (int k = 0; k < 8; k++) vst1q_s16(block + 8 * k, out[k]);
}

// ---- inverse DCT ----

void idct_neon(int16_t* block) {
  const LaneTables& L = lanes();
  int16x8_t x[8];
  for (int k = 0; k < 8; k++) x[k] = vld1q_s16(block + 8 * k);

  // horizontal matrix pass on the transposed block (lane = row). An all-zero row gives the rounder >> 11 here, which
  // is what idct_sse2 stores for rows 0..2 (32, 1, 1) and 0 for the other rows.
  transpose8(x);
  const int32x4_t rlo = vld1q_s32(L.ir), rhi = vld1q_s32(L.ir + 4);
  int16x8_t r[8];
  for (int k = 0; k < 4; k++) {
    const int i = 2 * k;
    Sum a = mul4(x[0], T(L.i, i), x[2], T(L.i, i + 1), x[4], T(L.i, 8 + i), x[6], T(L.i, 9 + i));
    a.lo = vaddq_s32(a.lo, rlo);
    a.hi = vaddq_s32(a.hi, rhi);
    const Sum b = mul4(x[1], T(L.i, 16 + i), x[3], T(L.i, 17 + i), x[5], T(L.i, 24 + i), x[7], T(L.i, 25 + i));
    r[k] = vcombine_s16(vqshrn_n_s32(vaddq_s32(a.lo, b.lo), 11), vqshrn_n_s32(vaddq_s32(a.hi, b.hi), 11));
    r[7 - k] = vcombine_s16(vqshrn_n_s32(vsubq_s32(a.lo, b.lo), 11), vqshrn_n_s32(vsubq_s32(a.hi, b.hi), 11));
  }
  transpose8(r);

  // vertical LLM pass (lane = column)
  const int16x8_t tan1 = vdupq_n_s16(0x32ec), tan2 = vdupq_n_s16(0x6a0a), tan3 = vdupq_n_s16(int16_t(0xab0e));
  const int16x8_t sqrt2 = vdupq_n_s16(0x5a82);
  const int16x8_t tm35 = vqsubq_s16(vqaddq_s16(mulhi(tan3, r[3]), r[3]), r[5]);
  const int16x8_t tp35 = vqaddq_s16(vqaddq_s16(mulhi(tan3, r[5]), r[5]), r[3]);
  const int16x8_t tp17 = vqaddq_s16(mulhi(tan1, r[7]), r[1]);
  const int16x8_t tm17 = vqsubq_s16(mulhi(tan1, r[1]), r[7]);
  const int16x8_t t1 = vqsubq_s16(tp17, tp35), b3 = vqsubq_s16(tm17, tm35);
  const int16x8_t b0 = vqaddq_s16(tp35, tp17), t2 = vqaddq_s16(tm35, tm17);
  const int16x8_t m = mulhi(vqsubq_s16(t1, t2), sqrt2), p = mulhi(vqaddq_s16(t2, t1), sqrt2);
  const int16x8_t b1 = vqaddq_s16(p, p), b2 = vqaddq_s16(m, m);
  const int16x8_t tp26 = vqaddq_s16(mulhi(tan2, r[6]), r[2]);
  const int16x8_t tm26 = vqsubq_s16(mulhi(tan2, r[2]), r[6]);
  const int16x8_t tm04 = vqsubq_s16(r[0], r[4]), tp04 = vqaddq_s16(r[4], r[0]);
  const int16x8_t a3 = vqsubq_s16(tp04, tp26), a0 = vqaddq_s16(tp26, tp04);
  const int16x8_t a2 = vqsubq_s16(tm04, tm26), a1 = vqaddq_s16(tm26, tm04);
  const int16x8_t out[8] = {vqaddq_s16(b0, a0), vqaddq_s16(b1, a1), vqaddq_s16(b2, a2), vqaddq_s16(b3, a3),
                            vqsubq_s16(a3, b3), vqsubq_s16(a2, b2), vqsubq_s16(a1, b1), vqsubq_s16(a0, b0)};
  for (int k = 0; k < 8; k++) vst1q_s16(block + 8 * k, vshrq_n_s16(out[k], 6));
}

// ---- block helpers ----

void load8x8_neon(int16_t* block, const uint8_t* src, ptrdiff_t stride) {
  for (int y = 0; y < 8; y++) vst1q_s16(block + 8 * y, vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src + y * stride))));
}

void accumulate8x8_neon(uint16_t* accum, const int16_t* block, ptrdiff_t stride) {
  const int16x8_t zero = vdupq_n_s16(0), max = vdupq_n_s16(255);
  for (int y = 0; y < 8; y++) {
    const uint16x8_t v = vreinterpretq_u16_s16(vmaxq_s16(zero, vminq_s16(vld1q_s16(block + 8 * y), max)));
    uint16_t* d = accum + y * stride;
    vst1q_u16(d, vaddq_u16(vld1q_u16(d), v));
  }
}

void quantDequant14_neon(int16_t* block, const uint16_t* matrix, const uint16_t* matrix_quant) {
  const int16_t dc = block[0];
  const int32x4_t rnd = vdupq_n_s32(8192);
  for (int i = 0; i < 64; i += 8) {
    const int16x8_t x = vld1q_s16(block + i);
    const uint16x8_t m = vld1q_u16(matrix + i), mq = vld1q_u16(matrix_quant + i);
    int32x4_t lo = vmulq_s32(vmovl_s16(vget_low_s16(x)), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(m))));
    int32x4_t hi = vmulq_s32(vmovl_high_s16(x), vreinterpretq_s32_u32(vmovl_high_u16(m)));
    lo = vshrq_n_s32(vaddq_s32(lo, rnd), 14);
    hi = vshrq_n_s32(vaddq_s32(hi, rnd), 14);
    lo = vmulq_s32(lo, vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(mq))));
    hi = vmulq_s32(hi, vreinterpretq_s32_u32(vmovl_high_u16(mq)));
    const int16x8_t v = vcombine_s16(vmovn_s32(lo), vmovn_s32(hi));  // low 16 bits
    vst1q_s16(block + i, vshrq_n_s16(v, 3));
  }
  block[0] = dc;
}

void fdctBlocks_neon(int16_t* blocks, const uint8_t* src, ptrdiff_t stride, int n) {
  for (int b = 0; b < n; b++) {
    load8x8_neon(blocks + 64 * b, src + 8 * b, stride);
    fdct_neon(blocks + 64 * b);
  }
}
void idctAccumulateBlocks_neon(const int16_t* blocks, uint16_t* accum, ptrdiff_t stride, int n) {
  alignas(16) int16_t t[64];
  for (int b = 0; b < n; b++) {
    for (int i = 0; i < 64; i += 8) vst1q_s16(t + i, vld1q_s16(blocks + 64 * b + i));
    idct_neon(t);
    accumulate8x8_neon(accum + 8 * b, t, stride);
  }
}
void accumulateBlocks_neon(uint16_t* accum, const int16_t* blocks, ptrdiff_t stride, int n) {
  for (int b = 0; b < n; b++) accumulate8x8_neon(accum + 8 * b, blocks + 64 * b, stride);
}

}  // namespace

const Kernels& kernelsNEON() {
  static const Kernels k = [] {
    Kernels t = kernelsC();
    t.fdct = fdct_neon;
    t.idct = idct_neon;
    t.load8x8 = load8x8_neon;
    t.accumulate8x8 = accumulate8x8_neon;
    t.fdctBlocks = fdctBlocks_neon;
    t.idctAccumulateBlocks = idctAccumulateBlocks_neon;
    t.accumulateBlocks = accumulateBlocks_neon;
    t.quantDequant14 = quantDequant14_neon;
    return t;
  }();
  return k;
}

}  // namespace amdct
