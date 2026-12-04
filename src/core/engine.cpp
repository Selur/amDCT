// SPDX-License-Identifier: GPL-2.0-or-later
#include "engine.hpp"

#include <algorithm>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "amDCT.h"

namespace amdct {

Engine::Engine(const Params& p, int width, int height, int bits)
    : p_(p), width_(width), height_(height), bits_(bits) {
  if (width < 16 || height < 16) throw std::runtime_error("amDCT: width and height must be at least 16");
  if (width % 8 || height % 8)
    throw std::runtime_error("amDCT: width (" + std::to_string(width) + ") and height (" + std::to_string(height) +
                             ") must be multiples of 8");
  if (width > 32768 || height > 32768) throw std::runtime_error("amDCT: width and height must be at most 32768");
  if (bits < 8 || bits > 16) throw std::runtime_error("amDCT: 8 to 16 bit integer samples are supported");
  work_width_ = (width + 15) & ~15;
  if (!selectIsa(p.opt, &isa_)) throw std::runtime_error("amDCT: opt=" + std::to_string(p.opt) + " is not available");
  kernels_ = &kernelsFor(isa_);
}

void Engine::process8(const uint8_t* src, ptrdiff_t src_stride, uint8_t* dst, ptrdiff_t dst_stride) const {
  const uint8_t* s = src;
  ptrdiff_t ss = src_stride;
  uint8_t* d = dst;
  ptrdiff_t ds = dst_stride;
  std::vector<uint8_t> padded, out;
  if (work_width_ != width_ || (src_stride % 16) || (dst_stride % 16)) {
    // The core works on rows of a multiple of 16 bytes: extend each row by mirroring its last columns.
    ss = ds = work_width_;
    padded.resize(size_t(ss) * height_);
    out.resize(size_t(ds) * height_);
    for (int y = 0; y < height_; y++) {
      uint8_t* row = padded.data() + size_t(y) * ss;
      std::memcpy(row, src + y * src_stride, width_);
      for (int x = width_; x < work_width_; x++) row[x] = row[2 * width_ - 1 - x];
    }
    s = padded.data();
    d = out.data();
  }
  int r;
  try {
    r = amDCTmain(s, d, height_, work_width_, unsigned(ss), height_, work_width_, unsigned(ds), p_.quant, p_.adapt,
                  p_.shift, p_.matrix, p_.qtype, p_.expand, p_.sharpWPos, p_.sharpWAmt, p_.sharpTPos, p_.sharpTAmt,
                  p_.quality, p_.brightStart, p_.brightAmt, p_.darkStart, p_.darkAmt, p_.showMask, p_.T2, p_.ncpu);
  } catch (const std::bad_alloc&) {
    r = 1;
  }
  if (r == 1) throw std::runtime_error("amDCT: could not allocate memory");
  if (r != 0) throw std::runtime_error("amDCT: internal error " + std::to_string(r));
  if (d != dst)
    for (int y = 0; y < height_; y++) std::memcpy(dst + y * dst_stride, d + size_t(y) * ds, width_);
}

void Engine::process(const void* src, ptrdiff_t src_stride, void* dst, ptrdiff_t dst_stride) const {
  setThreadKernels(kernels_);
  PoolLease lease(pools_);
  if (bits_ == 8) {
    process8(static_cast<const uint8_t*>(src), src_stride, static_cast<uint8_t*>(dst), dst_stride);
    return;
  }

  // 9-16 bit: the filter works on the rounded 8-bit plane; its change (output - input, in 8-bit steps) is added to the
  // full precision source. Blocking and ringing are far above the low bits, which are kept as they are.
  const int shift = bits_ - 8;
  const int maxv = (1 << bits_) - 1;
  const ptrdiff_t ws = work_width_;
  std::vector<uint8_t> in8(size_t(ws) * height_), out8(size_t(ws) * height_);
  for (int y = 0; y < height_; y++) {
    const uint16_t* s = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(src) + y * src_stride);
    uint8_t* row = in8.data() + size_t(y) * ws;
    for (int x = 0; x < width_; x++) row[x] = uint8_t(std::min(255, (s[x] + (1 << (shift - 1))) >> shift));
    for (int x = width_; x < work_width_; x++) row[x] = row[2 * width_ - 1 - x];
  }
  process8(in8.data(), ws, out8.data(), ws);
  for (int y = 0; y < height_; y++) {
    const uint16_t* s = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(src) + y * src_stride);
    uint16_t* d = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(dst) + y * dst_stride);
    const uint8_t* i8 = in8.data() + size_t(y) * ws;
    const uint8_t* o8 = out8.data() + size_t(y) * ws;
    for (int x = 0; x < width_; x++) {
      const int v = s[x] + (int(o8[x]) - int(i8[x])) * (1 << shift);
      d[x] = uint16_t(std::min(maxv, std::max(0, v)));
    }
  }
}

}  // namespace amdct
