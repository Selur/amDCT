// SPDX-License-Identifier: GPL-2.0-or-later
// skal's SSE2 fdct/idct of xvid (fdct_sse2_skal.asm, as rewritten in intrinsics by pinterf for amDCT 1.4.2) for
// V::N blocks at once: every 128-bit lane of a V register holds the same row of one block, and all shuffles of the
// algorithm stay within a lane, so each lane computes exactly what the SSE2 code computes for its block.
// Included by kernels_sse.cpp (N = 1) and kernels_avx2.cpp (N = 2). (Four blocks per AVX-512 register were measured
// slower than AVX2 on Zen 4: 512-bit operations run as two halves there, and the rows of four blocks need more
// shuffling.)
// The idct row pass has no zero-row shortcut: for an all-zero row it gives the rounder >> 11, which is the constant
// idct_sse2 stores there (32, 1, 1 for rows 0..2, 0 below).
#pragma once

#include <cstddef>
#include <cstdint>

namespace amdct {
namespace dctsimd {

alignas(16) const uint16_t kFTab[4][32] = {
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
alignas(16) const uint16_t kITab[4][32] = {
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
alignas(16) const uint16_t kFRnd0[8] = {6, 8, 8, 8, 6, 8, 8, 8};
alignas(16) const uint16_t kFRnd1[8] = {8, 8, 8, 8, 8, 8, 8, 8};
alignas(16) const uint16_t kFRnd2[8] = {10, 8, 8, 8, 8, 8, 8, 8};
alignas(16) const uint32_t kIRnd[8][4] = {{65536, 65536, 65536, 65536}, {3597, 3597, 3597, 3597},
                                          {2260, 2260, 2260, 2260},     {1203, 1203, 1203, 1203},
                                          {0, 0, 0, 0},                 {120, 120, 120, 120},
                                          {512, 512, 512, 512},         {512, 512, 512, 512}};
const int kRowTab[8] = {0, 1, 2, 3, 0, 3, 2, 1};

template <class V>
inline void fdctRow(typename V::T* r, int row) {
  using T = typename V::T;
  static const uint16_t* const rnd[8] = {kFRnd0, kFRnd2, kFRnd1, kFRnd1, kFRnd0, kFRnd1, kFRnd1, kFRnd1};
  const uint16_t* c = kFTab[kRowTab[row]];
  T x0 = r[row];
  T x1 = V::template shufflehi<0x1B>(x0);
  x0 = V::template shuffle32<0x44>(x0);
  x1 = V::template shuffle32<0xEE>(x1);
  T x2 = V::subs(x0, x1);
  x0 = V::adds(x0, x1);
  x0 = V::unpacklo32(x0, x2);
  x2 = V::template shuffle32<0x4E>(x0);
  const T t1 = V::madd(x2, V::bcast(c + 8));
  const T t2 = V::madd(x0, V::bcast(c + 16));
  const T t3 = V::madd(x2, V::bcast(c + 24));
  const T t4 = V::madd(x0, V::bcast(c));
  x0 = V::template srai32<16>(V::add32(t4, t1));
  x2 = V::template srai32<16>(V::add32(t3, t2));
  r[row] = V::template srai16<4>(V::adds(V::packs32(x0, x2), V::bcast(rnd[row])));
}

// fdct of N horizontally adjacent blocks whose rows are given by load(k), stored one after the other in blocks
template <class V, class Load>
inline void fdctCore(int16_t* blocks, Load load) {
  using T = typename V::T;
  T r[8];
  for (int k = 0; k < 8; k++) r[k] = load(k);
  const T tan1 = V::set1(0x32ec), tan2 = V::set1(0x6a0a), tan3 = V::set1(int16_t(0xab0e));
  const T sqrt2 = V::set1(0x5a82), one = V::set1(1);

  // vertical LLM pass, shift 3
  T t7 = V::subs(r[0], r[7]), t0 = V::adds(r[7], r[0]);
  T t5 = V::subs(r[2], r[5]), t2 = V::adds(r[5], r[2]);
  T t4 = V::subs(r[3], r[4]), t3 = V::adds(r[4], r[3]);
  T t6 = V::subs(r[1], r[6]), t1 = V::adds(r[6], r[1]);
  T tm03 = V::subs(t0, t3), tm12 = V::subs(t1, t2);
  t3 = V::adds(t3, t3);
  t2 = V::adds(t2, t2);
  T tp03 = V::adds(t3, tm03), tp12 = V::adds(t2, tm12);
  t5 = V::template slli16<4>(t5);
  t6 = V::template slli16<4>(t6);
  tp03 = V::template slli16<3>(tp03);
  tp12 = V::template slli16<3>(tp12);
  tm03 = V::template slli16<3>(tm03);
  tm12 = V::template slli16<3>(tm12);
  t4 = V::template slli16<3>(t4);
  t7 = V::template slli16<3>(t7);
  r[4] = V::subs(tp03, tp12);
  const T diff = V::subs(t6, t5);
  tp12 = V::adds(tp12, tp12);
  t5 = V::adds(t5, t5);
  r[0] = V::adds(tp12, r[4]);
  const T sum = V::adds(t5, diff);
  r[6] = V::or_(V::subs(V::mulhi(tan2, tm03), tm12), one);
  r[2] = V::or_(V::adds(V::mulhi(tan2, tm12), tm03), one);
  const T tp65 = V::or_(V::mulhi(sum, sqrt2), one);
  const T tm65 = V::mulhi(diff, sqrt2);
  const T tm465 = V::subs(t4, tm65), tm765 = V::subs(t7, tp65);
  const T tp765 = V::adds(tp65, t7), tp465 = V::adds(tm65, t4);
  const T a3 = V::adds(V::mulhi(tm465, tan3), tm465);
  const T a1 = V::mulhi(tp465, tan1);
  const T a5 = V::adds(V::mulhi(tm765, tan3), tm765);
  const T a7 = V::mulhi(tp765, tan1);
  r[1] = V::adds(a1, tp765);
  r[3] = V::subs(tm765, a3);
  r[5] = V::adds(tm465, a5);
  r[7] = V::subs(a7, tp465);

  for (int k = 0; k < 8; k++) fdctRow<V>(r, k);
  for (int k = 0; k < 8; k++) V::storeRow(blocks, k, r[k]);
}

template <class V>
inline void fdct(int16_t* blocks) {
  fdctCore<V>(blocks, [blocks](int k) { return V::loadRow(blocks, k); });
}

// fdct straight from the pixels: N adjacent blocks of 8 bytes per row (src points to the top left pixel)
template <class V>
inline void fdctPixels(int16_t* blocks, const uint8_t* src, ptrdiff_t stride) {
  fdctCore<V>(blocks, [src, stride](int k) { return V::loadPixels(src + k * stride); });
}

// idct of N blocks; store(k, row) receives the output rows
template <class V, class Store>
inline void idctCore(const int16_t* blocks, Store store) {
  using T = typename V::T;
  T r[8];
  for (int k = 0; k < 8; k++) {
    // row pass (iMTX_MULT)
    const uint16_t* c = kITab[kRowTab[k]];
    T x = V::template shufflelo<0xD8>(V::loadRow(blocks, k));
    x = V::template shufflehi<0xD8>(x);
    T a = V::madd(V::template shuffle32<0x00>(x), V::bcast(c));
    const T b5 = V::madd(V::template shuffle32<0xAA>(x), V::bcast(c + 8));
    T b = V::madd(V::template shuffle32<0x55>(x), V::bcast(c + 16));
    const T b7 = V::madd(V::template shuffle32<0xFF>(x), V::bcast(c + 24));
    a = V::add32(V::add32(a, V::bcast(reinterpret_cast<const uint16_t*>(kIRnd[k]))), b5);
    b = V::add32(b, b7);
    const T s = V::template srai32<11>(V::add32(a, b));
    const T d = V::template srai32<11>(V::sub32(a, b));
    r[k] = V::template shufflehi<0x1B>(V::packs32(s, d));
  }

  // vertical LLM pass
  const T tan1 = V::set1(0x32ec), tan2 = V::set1(0x6a0a), tan3 = V::set1(int16_t(0xab0e));
  const T sqrt2 = V::set1(0x5a82);
  const T tm35 = V::subs(V::adds(V::mulhi(tan3, r[3]), r[3]), r[5]);
  const T tp35 = V::adds(V::adds(V::mulhi(tan3, r[5]), r[5]), r[3]);
  const T tp17 = V::adds(V::mulhi(tan1, r[7]), r[1]);
  const T tm17 = V::subs(V::mulhi(tan1, r[1]), r[7]);
  const T t1 = V::subs(tp17, tp35), b3 = V::subs(tm17, tm35);
  const T b0 = V::adds(tp35, tp17), t2 = V::adds(tm35, tm17);
  const T m = V::mulhi(V::subs(t1, t2), sqrt2), p = V::mulhi(V::adds(t2, t1), sqrt2);
  const T b1 = V::adds(p, p), b2 = V::adds(m, m);
  const T tp26 = V::adds(V::mulhi(tan2, r[6]), r[2]);
  const T tm26 = V::subs(V::mulhi(tan2, r[2]), r[6]);
  const T tm04 = V::subs(r[0], r[4]), tp04 = V::adds(r[4], r[0]);
  const T a3 = V::subs(tp04, tp26), a0 = V::adds(tp26, tp04);
  const T a2 = V::subs(tm04, tm26), a1 = V::adds(tm26, tm04);
  store(0, V::template srai16<6>(V::adds(b0, a0)));
  store(1, V::template srai16<6>(V::adds(b1, a1)));
  store(2, V::template srai16<6>(V::adds(b2, a2)));
  store(3, V::template srai16<6>(V::adds(b3, a3)));
  store(4, V::template srai16<6>(V::subs(a3, b3)));
  store(5, V::template srai16<6>(V::subs(a2, b2)));
  store(6, V::template srai16<6>(V::subs(a1, b1)));
  store(7, V::template srai16<6>(V::subs(a0, b0)));
}

template <class V>
inline void idct(int16_t* blocks) {
  idctCore<V>(blocks, [blocks](int k, typename V::T v) { V::storeRow(blocks, k, v); });
}

// idct, then the rows clamped to 0..255 are added to the accumulator (8 * N adjacent values per row)
template <class V>
inline void idctAccumulate(const int16_t* blocks, uint16_t* accum, ptrdiff_t stride) {
  idctCore<V>(blocks, [accum, stride](int k, typename V::T v) { V::accumulate(accum + k * stride, v); });
}

// accumulate without transform (the coefficients shown by showMask 18/19)
template <class V>
inline void accumulate(const int16_t* blocks, uint16_t* accum, ptrdiff_t stride) {
  for (int k = 0; k < 8; k++) V::accumulate(accum + k * stride, V::loadRow(blocks, k));
}

}  // namespace dctsimd
}  // namespace amdct
