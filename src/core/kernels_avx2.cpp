// SPDX-License-Identifier: GPL-2.0-or-later
// AVX2 kernels: fdct (from the pixels) and idct (into the accumulator) for two blocks per register, the qtype 11 /
// expand quantiser. The other kernels are those of SSE4.2.
#define AMDCT_VEC_AVX2 1
#include <immintrin.h>

#include "dct_simd.hpp"
#include "kernels.hpp"
#include "vec_x86.hpp"

namespace amdct {

namespace {

// Pairs of blocks with AVX2, a remaining single block with SSE.
void fdctBlocks_avx2(int16_t* blocks, const uint8_t* src, ptrdiff_t stride, int n) {
  int b = 0;
  for (; b + 2 <= n; b += 2) dctsimd::fdctPixels<vec::Avx2>(blocks + 64 * b, src + 8 * b, stride);
  if (b < n) dctsimd::fdctPixels<vec::Sse>(blocks + 64 * b, src + 8 * b, stride);
}

void idctAccumulateBlocks_avx2(const int16_t* blocks, uint16_t* accum, ptrdiff_t stride, int n) {
  int b = 0;
  for (; b + 2 <= n; b += 2) dctsimd::idctAccumulate<vec::Avx2>(blocks + 64 * b, accum + 8 * b, stride);
  if (b < n) dctsimd::idctAccumulate<vec::Sse>(blocks + 64 * b, accum + 8 * b, stride);
}

void accumulateBlocks_avx2(uint16_t* accum, const int16_t* blocks, ptrdiff_t stride, int n) {
  int b = 0;
  for (; b + 2 <= n; b += 2) dctsimd::accumulate<vec::Avx2>(blocks + 64 * b, accum + 8 * b, stride);
  if (b < n) dctsimd::accumulate<vec::Sse>(blocks + 64 * b, accum + 8 * b, stride);
}

void quantDequant14_avx2(int16_t* block, const uint16_t* matrix, const uint16_t* matrix_quant) {
  const int16_t dc = block[0];
  const __m256i rnd = _mm256_set1_epi32(8192);
  for (int i = 0; i < 64; i += 8) {
    const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + i));
    const __m256i m = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(matrix + i)));
    const __m256i mq = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(matrix_quant + i)));
    __m256i level = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_cvtepi16_epi32(x), m), rnd), 14);
    level = _mm256_srai_epi32(_mm256_slli_epi32(_mm256_mullo_epi32(level, mq), 16), 16);  // low 16 bits, signed
    const __m128i v = _mm_packs_epi32(_mm256_castsi256_si128(level), _mm256_extracti128_si256(level, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(block + i), _mm_srai_epi16(v, 3));
  }
  block[0] = dc;
}

}  // namespace

const Kernels& kernelsAVX2() {
  static const Kernels k = [] {
    Kernels t = kernelsSSE4();
    t.fdctBlocks = fdctBlocks_avx2;
    t.idctAccumulateBlocks = idctAccumulateBlocks_avx2;
    t.accumulateBlocks = accumulateBlocks_avx2;
    t.quantDequant14 = quantDequant14_avx2;
    return t;
  }();
  return k;
}

}  // namespace amdct
