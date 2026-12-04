// SPDX-License-Identifier: GPL-2.0-or-later
// amDCT engine: processes the luma (first) plane of one frame. Shared by the AviSynth+ and VapourSynth interfaces.
#pragma once

#include <cstddef>
#include <cstdint>

#include "kernels.hpp"
#include "params.hpp"
#include "pool.hpp"

namespace amdct {

class Engine {
 public:
  // width and height of the plane: multiples of 8, 16..32768. bits: 8..16 (integer samples).
  Engine(const Params& p, int width, int height, int bits);
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Filters one plane (uint8_t samples for 8 bit, uint16_t above; strides in bytes). Thread-safe: may be called for
  // several frames at once.
  void process(const void* src, ptrdiff_t src_stride, void* dst, ptrdiff_t dst_stride) const;

  Isa isa() const { return isa_; }

 private:
  void process8(const uint8_t* src, ptrdiff_t src_stride, uint8_t* dst, ptrdiff_t dst_stride) const;

  Params p_;
  int width_, height_, bits_;
  int work_width_;  // width rounded up to a multiple of 16
  Isa isa_;
  const Kernels* kernels_;
  mutable PoolSet pools_;  // work buffers of the frames in progress, reused by the next frames
};

}  // namespace amdct
