// SPDX-License-Identifier: GPL-2.0-or-later
// C kernels: scalar models of the 16-bit SIMD arithmetic amDCT 1.4.2 used on x86 (lane by lane, with the same
// saturation, wrap-around and rounding), so that every instruction set gives the same output.
#include <cstring>

#include "blindPPcode.h"
#include "kernels.hpp"
#include "quant/quant.h"

namespace amdct {

namespace {

inline int16_t sat16(int32_t v) { return int16_t(v < -32768 ? -32768 : (v > 32767 ? 32767 : v)); }
inline int16_t adds(int16_t a, int16_t b) { return sat16(int32_t(a) + b); }
inline int16_t subs(int16_t a, int16_t b) { return sat16(int32_t(a) - b); }
inline int16_t mulhi(int16_t a, int16_t b) { return int16_t((int32_t(a) * b) >> 16); }
inline int16_t mullo(int16_t a, int16_t b) { return int16_t(uint16_t(uint32_t(int32_t(a) * b))); }
inline int16_t wrap16(int32_t v) { return int16_t(uint16_t(uint32_t(v))); }
inline int16_t shl16(int16_t a, int n) { return int16_t(uint16_t(uint16_t(a) << n)); }
// pmaddwd lane: a0*b0 + a1*b1 with 32-bit wrap-around
inline uint32_t madd(int16_t a0, int16_t b0, int16_t a1, int16_t b1) {
  return uint32_t(int32_t(a0) * b0) + uint32_t(int32_t(a1) * b1);
}
inline int32_t s32(uint32_t v) { return int32_t(v); }

// ---- forward DCT (fdct_sse2: skal's LLM vertical pass + matrix horizontal pass) ----

const int16_t kTan1 = 0x32ec, kTan2 = 0x6a0a, kTan3 = int16_t(0xab0e), kSqrt2 = 0x5a82;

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
// table and rounder per row (Fdct_Rnd0/1/2 of skal)
const int kFRowTab[8] = {0, 1, 2, 3, 0, 3, 2, 1};
const int16_t kFRnd0[8] = {6, 8, 8, 8, 6, 8, 8, 8}, kFRnd1[8] = {8, 8, 8, 8, 8, 8, 8, 8},
              kFRnd2[8] = {10, 8, 8, 8, 8, 8, 8, 8};
const int16_t* const kFRnd[8] = {kFRnd0, kFRnd2, kFRnd1, kFRnd1, kFRnd0, kFRnd1, kFRnd1, kFRnd1};

void fdctLlmColumn(int16_t* d, int c, int shift) {
  int16_t in[8];
  for (int k = 0; k < 8; k++) in[k] = d[k * 8 + c];
  int16_t t7 = subs(in[0], in[7]), t0 = adds(in[7], in[0]);
  int16_t t5 = subs(in[2], in[5]), t2 = adds(in[5], in[2]);
  int16_t t4 = subs(in[3], in[4]), t3 = adds(in[4], in[3]);
  int16_t t6 = subs(in[1], in[6]), t1 = adds(in[6], in[1]);

  int16_t tm03 = subs(t0, t3), tm12 = subs(t1, t2);
  t3 = adds(t3, t3);
  t2 = adds(t2, t2);
  int16_t tp03 = adds(t3, tm03), tp12 = adds(t2, tm12);

  t5 = shl16(t5, shift + 1);
  t6 = shl16(t6, shift + 1);
  tp03 = shl16(tp03, shift);
  tp12 = shl16(tp12, shift);
  tm03 = shl16(tm03, shift);
  tm12 = shl16(tm12, shift);
  t4 = shl16(t4, shift);
  t7 = shl16(t7, shift);

  int16_t out4 = subs(tp03, tp12);
  int16_t diff = subs(t6, t5);
  tp12 = adds(tp12, tp12);
  t5 = adds(t5, t5);
  int16_t out0 = adds(tp12, out4);
  int16_t sum = adds(t5, diff);

  int16_t out6 = subs(mulhi(kTan2, tm03), tm12);
  int16_t out2 = adds(mulhi(kTan2, tm12), tm03);
  int16_t tp65 = int16_t(mulhi(sum, kSqrt2) | 1);
  out2 = int16_t(out2 | 1);
  out6 = int16_t(out6 | 1);
  int16_t tm65 = mulhi(diff, kSqrt2);

  int16_t tm465 = subs(t4, tm65);
  int16_t tm765 = subs(t7, tp65);
  int16_t tp765 = adds(tp65, t7);
  int16_t tp465 = adds(tm65, t4);

  int16_t a3 = adds(mulhi(tm465, kTan3), tm465);
  int16_t a1 = mulhi(tp465, kTan1);
  int16_t a5 = adds(mulhi(tm765, kTan3), tm765);
  int16_t a7 = mulhi(tp765, kTan1);

  const int16_t out[8] = {out0, adds(a1, tp765), out2, subs(tm765, a3), out4, adds(tm465, a5), out6, subs(a7, tp465)};
  for (int k = 0; k < 8; k++) d[k * 8 + c] = out[k];
}

void fdctRow(int16_t* x, const uint16_t* tab, const int16_t* rnd) {
  const int16_t* c = reinterpret_cast<const int16_t*>(tab);
  // a = x0+x7, x1+x6, x2+x5, x3+x4; d = the differences (saturated)
  int16_t a[4], d[4];
  for (int k = 0; k < 4; k++) {
    a[k] = adds(x[k], x[7 - k]);
    d[k] = subs(x[k], x[7 - k]);
  }
  // v0 = a0 a1 d0 d1 a2 a3 d2 d3, v2 = a2 a3 d2 d3 a0 a1 d0 d1
  const int16_t v0[8] = {a[0], a[1], d[0], d[1], a[2], a[3], d[2], d[3]};
  const int16_t v2[8] = {a[2], a[3], d[2], d[3], a[0], a[1], d[0], d[1]};
  int16_t out[8];
  for (int k = 0; k < 4; k++) {
    const int i = 2 * k;
    const uint32_t lo = madd(v0[i], c[i], v0[i + 1], c[i + 1]) + madd(v2[i], c[8 + i], v2[i + 1], c[8 + i + 1]);
    const uint32_t hi =
        madd(v2[i], c[24 + i], v2[i + 1], c[24 + i + 1]) + madd(v0[i], c[16 + i], v0[i + 1], c[16 + i + 1]);
    out[k] = sat16(s32(lo) >> 16);
    out[4 + k] = sat16(s32(hi) >> 16);
  }
  for (int k = 0; k < 8; k++) x[k] = int16_t(adds(out[k], rnd[k]) >> 4);
}

void fdct_c(int16_t* block) {
  for (int c = 0; c < 8; c++) fdctLlmColumn(block, c, 3);
  for (int r = 0; r < 8; r++) fdctRow(block + r * 8, kFTab[kFRowTab[r]], kFRnd[r]);
}

// ---- inverse DCT (idct_sse2: skal's matrix row pass + LLM vertical pass) ----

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
const int kIRowTab[8] = {0, 1, 2, 3, 0, 3, 2, 1};
const uint32_t kIRnd[8] = {65536, 3597, 2260, 1203, 0, 120, 512, 512};

void idctRow(int16_t* x, const uint16_t* tab, uint32_t rnd) {
  const int16_t* c = reinterpret_cast<const int16_t*>(tab);
  int32_t s[4], d[4];
  for (int k = 0; k < 4; k++) {
    const int i = 2 * k;
    const uint32_t a = madd(x[0], c[i], x[2], c[i + 1]) + rnd + madd(x[4], c[8 + i], x[6], c[8 + i + 1]);
    const uint32_t b = madd(x[1], c[16 + i], x[3], c[16 + i + 1]) + madd(x[5], c[24 + i], x[7], c[24 + i + 1]);
    s[k] = s32(a + b) >> 11;
    d[k] = s32(a - b) >> 11;
  }
  for (int k = 0; k < 4; k++) {
    x[k] = sat16(s[k]);
    x[7 - k] = sat16(d[k]);
  }
}

void idctLlmColumn(int16_t* d, int c) {
  int16_t x[8];
  for (int k = 0; k < 8; k++) x[k] = d[k * 8 + c];
  int16_t tm35 = subs(adds(mulhi(kTan3, x[3]), x[3]), x[5]);
  int16_t tp35 = adds(adds(mulhi(kTan3, x[5]), x[5]), x[3]);
  int16_t tp17 = adds(mulhi(kTan1, x[7]), x[1]);
  int16_t tm17 = subs(mulhi(kTan1, x[1]), x[7]);

  int16_t t1 = subs(tp17, tp35);
  int16_t b3 = subs(tm17, tm35);
  int16_t b0 = adds(tp35, tp17);
  int16_t t2 = adds(tm35, tm17);

  int16_t m = subs(t1, t2);
  int16_t p = adds(t2, t1);
  m = mulhi(m, kSqrt2);
  p = mulhi(p, kSqrt2);
  int16_t b1 = adds(p, p);
  int16_t b2 = adds(m, m);

  int16_t tp26 = adds(mulhi(kTan2, x[6]), x[2]);
  int16_t tm26 = subs(mulhi(kTan2, x[2]), x[6]);
  int16_t tm04 = subs(x[0], x[4]);
  int16_t tp04 = adds(x[4], x[0]);

  int16_t a3 = subs(tp04, tp26);
  int16_t a0 = adds(tp26, tp04);
  int16_t a2 = subs(tm04, tm26);
  int16_t a1 = adds(tm26, tm04);

  int16_t out6 = subs(a1, b1);
  int16_t out1 = adds(b1, a1);
  int16_t out5 = subs(a2, b2);
  int16_t out2 = adds(b2, a2);
  int16_t out7 = subs(a0, b0);
  int16_t out4 = subs(a3, b3);
  int16_t out0 = adds(b0, a0);
  int16_t out3 = adds(b3, a3);

  const int16_t out[8] = {out0, out1, out2, out3, out4, out5, out6, out7};
  for (int k = 0; k < 8; k++) d[k * 8 + c] = int16_t(out[k] >> 6);
}

void idct_c(int16_t* block) {
  for (int r = 0; r < 8; r++) {
    int16_t* x = block + r * 8;
    bool zero = true;
    for (int k = 0; k < 8; k++) zero = zero && x[k] == 0;
    if (!zero) {
      idctRow(x, kITab[kIRowTab[r]], kIRnd[r]);
    } else if (r < 3) {
      for (int k = 0; k < 8; k++) x[k] = int16_t(kIRnd[r] >> 11);
    }
  }
  for (int c = 0; c < 8; c++) idctLlmColumn(block, c);
}

// ---- block copies ----

void load8x8_c(int16_t* block, const uint8_t* src, ptrdiff_t stride) {
  for (int y = 0; y < 8; y++)
    for (int x = 0; x < 8; x++) block[y * 8 + x] = src[y * stride + x];
}

void accumulate8x8_c(uint16_t* accum, const int16_t* block, ptrdiff_t stride) {
  for (int y = 0; y < 8; y++)
    for (int x = 0; x < 8; x++) {
      const int v = block[y * 8 + x];
      accum[y * stride + x] = uint16_t(accum[y * stride + x] + (v < 0 ? 0 : (v > 255 ? 255 : v)));
    }
}

// ---- qtype 1: merged quant/dequant (amDCT 1.3 asm quantDequant_xmm) ----

void quantDequant_c(int16_t* block, const uint16_t* matrix, const uint16_t* matrix_quant) {
  for (int i = 0; i < 64; i++) {
    const int16_t x = block[i];
    const bool pos = x >= 0;
    const int16_t v = pos ? x : wrap16(-int32_t(x));
    const int16_t m = int16_t(matrix[i]);
    const int16_t lo = mullo(v, m);
    int16_t level = wrap16(int32_t(mulhi(v, m)) + ((uint16_t(lo) & 0x8000) >> 15));
    level = int16_t(mullo(level, int16_t(matrix_quant[i])) >> 3);
    block[i] = pos ? level : wrap16(-int32_t(level));
  }
}

// ---- qtype 11 / expand: quant and dequant with matrices scaled for a 14-bit shift ----

void quantDequant14_c(int16_t* block, const uint16_t* matrix, const uint16_t* matrix_quant) {
  for (int i = 1; i < 64; i++) {
    const int32_t level = (int32_t(block[i]) * matrix[i] + 8192) >> 14;  // |x * matrix| < 2^31
    block[i] = int16_t(wrap16(int32_t(uint32_t(level) * matrix_quant[i])) >> 3);
  }
}

// ---- MPEG inter quantiser (quant_mpeg_inter_ssse3: reciprocal of the matrix and of 2*quant) ----

uint32_t quantMpegInter_c(int16_t* coeff, const int16_t* data, uint32_t quant, const uint16_t* matrices) {
  const int16_t divider = int16_t((1 << 17) / (quant * 2) + 1);
  int16_t sum[8] = {};
  for (int i = 0; i < 64; i++) {
    const int16_t x = data[i];
    const int16_t sgn = x < 0 ? int16_t(-1) : int16_t(0);
    int16_t v = wrap16(int32_t(int16_t(x ^ sgn)) - sgn);  // |x|, -32768 stays
    v = shl16(v, 4);
    v = wrap16(int32_t(v) + (matrices[256 + i] >> 1));
    v = mulhi(v, int16_t(matrices[384 + i]));
    if (quant == 1) {
      v = int16_t(uint16_t(v) >> 1);
    } else if (quant == 2) {
      v = int16_t(uint16_t(v) >> 2);
    } else {
      v = mulhi(v, divider);
      v = int16_t(uint16_t(v) >> 1);
    }
    sum[i & 7] = wrap16(int32_t(sum[i & 7]) + v);
    coeff[i] = wrap16(int32_t(int16_t(v ^ sgn)) - sgn);
  }
  int32_t total = 0;
  for (int k = 0; k < 8; k++) total += sum[k];
  return uint32_t(total);
}

uint32_t dequantMpegInter_c(int16_t* data, const int16_t* coeff, uint32_t quant, const uint16_t* matrices) {
  const uint16_t* inter = matrices + 4 * 64;
  uint16_t sum[8] = {};
  for (int i = 0; i < 64; i++) {
    const int16_t c = coeff[i];
    const uint16_t a = c < 0 ? uint16_t(-int32_t(c)) : uint16_t(c);  // pabsw, -32768 -> 32768
    const uint16_t level = uint16_t((uint32_t(a) << 1) + 1);
    uint32_t mul = uint32_t(level) * inter[i];
    mul = mul * quant;
    int16_t r = sat16(s32(mul) >> 4);
    const int16_t sgn = c < 0 ? int16_t(-1) : int16_t(0);
    r = wrap16(int32_t(int16_t(r ^ sgn)) - sgn);
    if (c == 0) r = 0;
    data[i] = r;
    sum[i & 7] ^= uint16_t(r);
  }
  uint16_t x = 0;
  for (int k = 0; k < 8; k++) x ^= sum[k];
  if ((x & 1) == 0) data[63] ^= 1;
  return 0;
}

void fdctBlocks_c(int16_t* blocks, const uint8_t* src, ptrdiff_t stride, int n) {
  for (int b = 0; b < n; b++) {
    load8x8_c(blocks + 64 * b, src + 8 * b, stride);
    fdct_c(blocks + 64 * b);
  }
}
void idctAccumulateBlocks_c(const int16_t* blocks, uint16_t* accum, ptrdiff_t stride, int n) {
  int16_t t[64];
  for (int b = 0; b < n; b++) {
    std::memcpy(t, blocks + 64 * b, sizeof(t));
    idct_c(t);
    accumulate8x8_c(accum + 8 * b, t, stride);
  }
}
void accumulateBlocks_c(uint16_t* accum, const int16_t* blocks, ptrdiff_t stride, int n) {
  for (int b = 0; b < n; b++) accumulate8x8_c(accum + 8 * b, blocks + 64 * b, stride);
}

}  // namespace

const Kernels& kernelsC() {
  static const Kernels k = {
      fdct_c,
      idct_c,
      load8x8_c,
      accumulate8x8_c,
      fdctBlocks_c,
      idctAccumulateBlocks_c,
      accumulateBlocks_c,
      quantDequant_c,
      quantDequant14_c,
      quant_h263_intra_c,
      dequant_h263_intra_c,
      quant_h263_inter_c,
      dequant_h263_inter_c,
      quantMpegInter_c,
      dequantMpegInter_c,
      deblock_vert_default_filter_c,
  };
  return k;
}

}  // namespace amdct
