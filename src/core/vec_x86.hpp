// SPDX-License-Identifier: GPL-2.0-or-later
// x86 vector types for dct_simd.hpp: N blocks per register, one 128-bit lane per block. Define AMDCT_VEC_AVX2 only in
// translation units compiled for AVX2.
#pragma once

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace amdct {
namespace vec {

struct Sse {
  using T = __m128i;
  static constexpr int N = 1;
  static T loadRow(const int16_t* b, int row) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8 * row)); }
  static T loadPixels(const uint8_t* p) {
    return _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)), _mm_setzero_si128());
  }
  // accum[0..7] += clamp(v, 0, 255)
  static void accumulate(uint16_t* accum, T v) {
    v = _mm_max_epi16(_mm_setzero_si128(), _mm_min_epi16(v, _mm_set1_epi16(255)));
    __m128i* d = reinterpret_cast<__m128i*>(accum);
    _mm_storeu_si128(d, _mm_add_epi16(_mm_loadu_si128(d), v));
  }
  static void storeRow(int16_t* b, int row, T v) { _mm_storeu_si128(reinterpret_cast<__m128i*>(b + 8 * row), v); }
  static T bcast(const uint16_t* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
  static T set1(int16_t v) { return _mm_set1_epi16(v); }
  static T adds(T a, T b) { return _mm_adds_epi16(a, b); }
  static T subs(T a, T b) { return _mm_subs_epi16(a, b); }
  static T mulhi(T a, T b) { return _mm_mulhi_epi16(a, b); }
  static T or_(T a, T b) { return _mm_or_si128(a, b); }
  static T madd(T a, T b) { return _mm_madd_epi16(a, b); }
  static T add32(T a, T b) { return _mm_add_epi32(a, b); }
  static T sub32(T a, T b) { return _mm_sub_epi32(a, b); }
  static T packs32(T a, T b) { return _mm_packs_epi32(a, b); }
  static T unpacklo32(T a, T b) { return _mm_unpacklo_epi32(a, b); }
  template <int n> static T slli16(T a) { return _mm_slli_epi16(a, n); }
  template <int n> static T srai16(T a) { return _mm_srai_epi16(a, n); }
  template <int n> static T srai32(T a) { return _mm_srai_epi32(a, n); }
  template <int i> static T shufflelo(T a) { return _mm_shufflelo_epi16(a, i); }
  template <int i> static T shufflehi(T a) { return _mm_shufflehi_epi16(a, i); }
  template <int i> static T shuffle32(T a) { return _mm_shuffle_epi32(a, i); }
};

#if defined(AMDCT_VEC_AVX2)
struct Avx2 {
  using T = __m256i;
  static constexpr int N = 2;
  static T loadRow(const int16_t* b, int row) {
    return _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8 * row))),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 64 + 8 * row)), 1);
  }
  static T loadPixels(const uint8_t* p) {
    return _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
  }
  static void accumulate(uint16_t* accum, T v) {
    v = _mm256_max_epi16(_mm256_setzero_si256(), _mm256_min_epi16(v, _mm256_set1_epi16(255)));
    __m256i* d = reinterpret_cast<__m256i*>(accum);
    _mm256_storeu_si256(d, _mm256_add_epi16(_mm256_loadu_si256(d), v));
  }
  static void storeRow(int16_t* b, int row, T v) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(b + 8 * row), _mm256_castsi256_si128(v));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(b + 64 + 8 * row), _mm256_extracti128_si256(v, 1));
  }
  static T bcast(const uint16_t* p) {
    return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
  }
  static T set1(int16_t v) { return _mm256_set1_epi16(v); }
  static T adds(T a, T b) { return _mm256_adds_epi16(a, b); }
  static T subs(T a, T b) { return _mm256_subs_epi16(a, b); }
  static T mulhi(T a, T b) { return _mm256_mulhi_epi16(a, b); }
  static T or_(T a, T b) { return _mm256_or_si256(a, b); }
  static T madd(T a, T b) { return _mm256_madd_epi16(a, b); }
  static T add32(T a, T b) { return _mm256_add_epi32(a, b); }
  static T sub32(T a, T b) { return _mm256_sub_epi32(a, b); }
  static T packs32(T a, T b) { return _mm256_packs_epi32(a, b); }
  static T unpacklo32(T a, T b) { return _mm256_unpacklo_epi32(a, b); }
  template <int n> static T slli16(T a) { return _mm256_slli_epi16(a, n); }
  template <int n> static T srai16(T a) { return _mm256_srai_epi16(a, n); }
  template <int n> static T srai32(T a) { return _mm256_srai_epi32(a, n); }
  template <int i> static T shufflelo(T a) { return _mm256_shufflelo_epi16(a, i); }
  template <int i> static T shufflehi(T a) { return _mm256_shufflehi_epi16(a, i); }
  template <int i> static T shuffle32(T a) { return _mm256_shuffle_epi32(a, i); }
};
#endif


}  // namespace vec
}  // namespace amdct
