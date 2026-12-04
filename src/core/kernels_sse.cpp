// SPDX-License-Identifier: GPL-2.0-or-later
// x86-64 kernels: the SSE2..SSE4.2 intrinsics of amDCT 1.4.2 (pinterf) and the block helpers of DctLoop.
#include <emmintrin.h>
#include <smmintrin.h>

#include "blindPPcode.h"
#include "dct_simd.hpp"
#include "kernels.hpp"
#include "quant/quant.h"
#include "vec_x86.hpp"

namespace amdct {

namespace {

void load8x8_sse2(int16_t* block, const uint8_t* src, ptrdiff_t stride) {
  const __m128i zero = _mm_setzero_si128();
  for (int y = 0; y < 8; y++) {
    const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + y * stride));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(block + y * 8), _mm_unpacklo_epi8(v, zero));
  }
}

void accumulate8x8_sse2(uint16_t* accum, const int16_t* block, ptrdiff_t stride) {
  const __m128i zero = _mm_setzero_si128();
  const __m128i max = _mm_set1_epi16(255);
  for (int y = 0; y < 8; y++) {
    const __m128i v = _mm_max_epi16(zero, _mm_min_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + y * 8)),
                                                        max));
    __m128i* d = reinterpret_cast<__m128i*>(accum + y * stride);
    _mm_storeu_si128(d, _mm_add_epi16(_mm_loadu_si128(d), v));
  }
}

// amDCT 1.3 quantDequant_xmm: |x| * matrix with rounding from the low word, * matrix_quant >> 3, sign restored.
void quantDequant_sse2(int16_t* block, const uint16_t* matrix, const uint16_t* matrix_quant) {
  const __m128i low15 = _mm_set1_epi16(0x7fff);
  const __m128i negBit = _mm_set1_epi16(int16_t(0x8000));
  const __m128i zero = _mm_setzero_si128();
  for (int i = 0; i < 64; i += 8) {
    const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + i));
    const __m128i m = _mm_loadu_si128(reinterpret_cast<const __m128i*>(matrix + i));
    const __m128i mq = _mm_loadu_si128(reinterpret_cast<const __m128i*>(matrix_quant + i));
    const __m128i pos = _mm_cmpeq_epi16(_mm_and_si128(x, low15), x);
    const __m128i v = _mm_or_si128(_mm_and_si128(pos, x), _mm_andnot_si128(pos, _mm_sub_epi16(zero, x)));
    const __m128i lo = _mm_mullo_epi16(v, m);
    __m128i level = _mm_add_epi16(_mm_mulhi_epi16(v, m), _mm_srli_epi16(_mm_and_si128(lo, negBit), 15));
    level = _mm_srai_epi16(_mm_mullo_epi16(level, mq), 3);
    const __m128i r = _mm_or_si128(_mm_and_si128(pos, level), _mm_andnot_si128(pos, _mm_sub_epi16(zero, level)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(block + i), r);
  }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((__target__("sse4.1")))
#endif
void quantDequant14_sse41(int16_t* block, const uint16_t* matrix, const uint16_t* matrix_quant) {
  const int16_t dc = block[0];
  const __m128i rnd = _mm_set1_epi32(8192);
  const __m128i zero = _mm_setzero_si128();
  for (int i = 0; i < 64; i += 8) {
    const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + i));
    const __m128i m = _mm_loadu_si128(reinterpret_cast<const __m128i*>(matrix + i));
    const __m128i mq = _mm_loadu_si128(reinterpret_cast<const __m128i*>(matrix_quant + i));
    __m128i lo = _mm_mullo_epi32(_mm_cvtepi16_epi32(x), _mm_unpacklo_epi16(m, zero));
    __m128i hi = _mm_mullo_epi32(_mm_cvtepi16_epi32(_mm_srli_si128(x, 8)), _mm_unpackhi_epi16(m, zero));
    lo = _mm_srai_epi32(_mm_add_epi32(lo, rnd), 14);
    hi = _mm_srai_epi32(_mm_add_epi32(hi, rnd), 14);
    // low 16 bits of level * matrix_quant
    lo = _mm_mullo_epi32(lo, _mm_unpacklo_epi16(mq, zero));
    hi = _mm_mullo_epi32(hi, _mm_unpackhi_epi16(mq, zero));
    lo = _mm_srai_epi32(_mm_slli_epi32(lo, 16), 16);
    hi = _mm_srai_epi32(_mm_slli_epi32(hi, 16), 16);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(block + i), _mm_srai_epi16(_mm_packs_epi32(lo, hi), 3));
  }
  block[0] = dc;
}

void fdct_sse2(int16_t* block) { dctsimd::fdct<vec::Sse>(block); }
void idct_sse2(int16_t* block) { dctsimd::idct<vec::Sse>(block); }

void fdctBlocks_sse2(int16_t* blocks, const uint8_t* src, ptrdiff_t stride, int n) {
  for (int b = 0; b < n; b++) dctsimd::fdctPixels<vec::Sse>(blocks + 64 * b, src + 8 * b, stride);
}
void idctAccumulateBlocks_sse2(const int16_t* blocks, uint16_t* accum, ptrdiff_t stride, int n) {
  for (int b = 0; b < n; b++) dctsimd::idctAccumulate<vec::Sse>(blocks + 64 * b, accum + 8 * b, stride);
}
void accumulateBlocks_sse2(uint16_t* accum, const int16_t* blocks, ptrdiff_t stride, int n) {
  for (int b = 0; b < n; b++) dctsimd::accumulate<vec::Sse>(blocks + 64 * b, accum + 8 * b, stride);
}

}  // namespace

const Kernels& kernelsSSE4() {
  static const Kernels k = {
      fdct_sse2,
      idct_sse2,
      load8x8_sse2,
      accumulate8x8_sse2,
      fdctBlocks_sse2,
      idctAccumulateBlocks_sse2,
      accumulateBlocks_sse2,
      quantDequant_sse2,
      quantDequant14_sse41,
      quant_h263_intra_sse2,
      dequant_h263_intra_sse2,
      quant_h263_inter_sse2,
      dequant_h263_inter_sse2,
      quant_mpeg_inter_ssse3,
      dequant_mpeg_inter_sse41,
      deblock_vert_default_filter_sse2,
  };
  return k;
}

}  // namespace amdct
