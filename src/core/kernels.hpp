// SPDX-License-Identifier: GPL-2.0-or-later
// Kernels with an instruction set specific implementation, selected at runtime (opt). Every implementation gives
// bit-identical results to the C one (kernels_c.cpp), which models the 16-bit SIMD arithmetic of amDCT 1.4.2.
#pragma once

#include <cstddef>
#include <cstdint>

namespace amdct {

struct Kernels {
  // 8x8 block transforms, in place (skal's 16-bit LLM fdct / idct of xvid)
  void (*fdct)(int16_t* block);
  void (*idct)(int16_t* block);
  // block[64] = src (8x8 bytes, stride)
  void (*load8x8)(int16_t* block, const uint8_t* src, ptrdiff_t stride);
  // accum[x] += clamp(block[x], 0, 255) for the 8x8 block (accum stride in elements)
  void (*accumulate8x8)(uint16_t* accum, const int16_t* block, ptrdiff_t stride);
  // A row of n horizontally adjacent blocks (blocks: 64 coefficients each, one after the other):
  // blocks = fdct(pixels at src), accum += clamp(idct(blocks), 0, 255), accum += clamp(blocks, 0, 255)
  void (*fdctBlocks)(int16_t* blocks, const uint8_t* src, ptrdiff_t stride, int n);
  void (*idctAccumulateBlocks)(const int16_t* blocks, uint16_t* accum, ptrdiff_t stride, int n);
  void (*accumulateBlocks)(uint16_t* accum, const int16_t* blocks, ptrdiff_t stride, int n);
  // qtype 1: merged quant/dequant with precomputed matrices (amDCT 1.3 asm)
  void (*quantDequant)(int16_t* block, const uint16_t* matrix, const uint16_t* matrix_quant);
  // qtype 11 and the expand pass: for coefficients 1..63, level = (x * matrix + 8192) >> 14, then
  // int16(level * matrix_quant) >> 3 (coefficient 0 is kept)
  void (*quantDequant14)(int16_t* block, const uint16_t* matrix, const uint16_t* matrix_quant);
  // xvid quantisers (coeff = quantised, data = dct coefficients)
  uint32_t (*quantH263Intra)(int16_t* coeff, const int16_t* data, uint32_t quant, uint32_t dcscalar,
                             const uint16_t* matrices);
  uint32_t (*dequantH263Intra)(int16_t* data, const int16_t* coeff, uint32_t quant, uint32_t dcscalar,
                               const uint16_t* matrices);
  uint32_t (*quantH263Inter)(int16_t* coeff, const int16_t* data, uint32_t quant, const uint16_t* matrices);
  uint32_t (*dequantH263Inter)(int16_t* data, const int16_t* coeff, uint32_t quant, const uint16_t* matrices);
  uint32_t (*quantMpegInter)(int16_t* coeff, const int16_t* data, uint32_t quant, const uint16_t* matrices);
  uint32_t (*dequantMpegInter)(int16_t* data, const int16_t* coeff, uint32_t quant, const uint16_t* matrices);
  // blindPP vertical deblocking filter (Adapt)
  void (*deblockVertDefault)(uint8_t* v, int stride, int QP);
};

enum class Isa { C, SSE4, AVX2, NEON };

const Kernels& kernelsC();
#if defined(_M_X64) || defined(__x86_64__)
#define AMDCT_X86 1
const Kernels& kernelsSSE4();
const Kernels& kernelsAVX2();
#elif defined(__aarch64__) || defined(_M_ARM64)
#define AMDCT_NEON 1
const Kernels& kernelsNEON();
#endif

// opt: -1 = best available, 0 = C, 1 = SSE4.2, 2 = AVX2, 3 = NEON. Returns false if not available.
bool selectIsa(int opt, Isa* isa);
const Kernels& kernelsFor(Isa isa);
const char* isaName(Isa isa);

// The kernels of the frame being processed by this thread (set by the engine and the internal worker threads).
const Kernels& K();
void setThreadKernels(const Kernels* k);

}  // namespace amdct
