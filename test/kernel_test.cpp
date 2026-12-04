// SPDX-License-Identifier: GPL-2.0-or-later
// Every instruction set of the runner against the C kernels (scalar models of the SIMD arithmetic) on random data.
// Exit code 0 = all identical. Run by `meson test`.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "core/kernels.hpp"
#include "core/quant/quant_matrix.h"

using namespace amdct;

namespace {

std::mt19937 rng(12345);
int failures = 0;
std::map<std::string, int> failed;  // kernel -> failing checks

int rnd(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }

void report(const char* isa, const std::string& what, bool ok) {
  if (!ok) {
    failures++;
    failed[std::string(isa) + " " + what]++;
  }
}

// A block of pixels: noise, flat, edges or extremes.
void pixels(uint8_t* p, int n, int kind) {
  const int base = rnd(0, 255), amp = rnd(0, 255);
  for (int i = 0; i < n; i++) {
    switch (kind % 4) {
      case 0: p[i] = uint8_t(rnd(0, 255)); break;
      case 1: p[i] = uint8_t(std::min(255, std::max(0, base + rnd(-amp / 8, amp / 8)))); break;
      case 2: p[i] = uint8_t((i % 8) < 4 ? base : 255 - base); break;
      default: p[i] = uint8_t(rnd(0, 1) ? 255 : 0); break;
    }
  }
}

void coeffs(int16_t* c, int kind) {
  for (int i = 0; i < 64; i++) {
    switch (kind % 4) {
      case 0: c[i] = int16_t(rnd(-2048, 2047)); break;
      case 1: c[i] = int16_t(i < 10 || rnd(0, 3) == 0 ? rnd(-300, 300) : 0); break;
      case 2: c[i] = int16_t(rnd(-32768, 32767)); break;
      default: c[i] = int16_t(rnd(0, 7) == 0 ? rnd(-50, 50) : 0); break;
    }
  }
  if (kind % 8 == 5) std::memset(c + 8 * rnd(0, 7), 0, 16);  // a zero row (idct shortcut)
}

template <typename T>
bool same(const T* a, const T* b, size_t n) {
  return std::memcmp(a, b, n * sizeof(T)) == 0;
}

void testIsa(const char* name, const Kernels& t) {
  const Kernels& c = kernelsC();
  const int N = 20000;
  alignas(16) int16_t a[64], b[64], ca[64], cb[64];
  alignas(16) uint8_t px[64];

  for (int it = 0; it < N; it++) {
    pixels(px, 64, it);
    for (int i = 0; i < 64; i++) a[i] = b[i] = px[i];
    c.fdct(a);
    t.fdct(b);
    report(name, "fdct", same(a, b, 64));
    if (it % 2) {
      coeffs(a, it / 2);
      std::memcpy(b, a, sizeof(a));
    }
    c.idct(a);
    t.idct(b);
    report(name, "idct", same(a, b, 64));
  }

  for (int it = 0; it < N; it++) {
    alignas(16) uint16_t m[64], mq[64];
    coeffs(a, it);
    std::memcpy(b, a, sizeof(a));
    for (int i = 0; i < 64; i++) {
      m[i] = uint16_t(it % 3 ? rnd(0, 32767) : rnd(0, 65535));
      mq[i] = uint16_t(it % 3 ? rnd(0, 255) : rnd(0, 65535));
    }
    c.quantDequant(a, m, mq);
    t.quantDequant(b, m, mq);
    report(name, "quantDequant", same(a, b, 64));
    coeffs(a, it + 1);
    std::memcpy(b, a, sizeof(a));
    c.quantDequant14(a, m, mq);
    t.quantDequant14(b, m, mq);
    report(name, "quantDequant14", same(a, b, 64));
  }

  // Rows of n blocks (fdct from pixels, idct into the accumulator, accumulate), n = 1..9: every remainder of 2 and 4
  {
    const int W = 80, H = 16;
    std::vector<uint8_t> img(W * H);
    std::vector<int16_t> ba(64 * 9), bb(64 * 9);
    std::vector<uint16_t> acc_a(8 * W), acc_b(8 * W);
    for (int it = 0; it < N / 4; it++) {
      const int n = 1 + it % 9;
      pixels(img.data(), W * H, it);
      c.fdctBlocks(ba.data(), img.data() + 1, W, n);
      t.fdctBlocks(bb.data(), img.data() + 1, W, n);
      report(name, "fdctBlocks", same(ba.data(), bb.data(), size_t(64) * n));
      if (it % 2)
        for (int b = 0; b < n; b++) coeffs(ba.data() + 64 * b, it + b);
      for (size_t i = 0; i < acc_a.size(); i++) acc_a[i] = acc_b[i] = uint16_t(rnd(0, 65535));
      c.idctAccumulateBlocks(ba.data(), acc_a.data() + 3, W, n);
      t.idctAccumulateBlocks(ba.data(), acc_b.data() + 3, W, n);
      report(name, "idctAccumulateBlocks", acc_a == acc_b);
      for (size_t i = 0; i < acc_a.size(); i++) acc_a[i] = acc_b[i] = uint16_t(rnd(0, 65535));
      c.accumulateBlocks(acc_a.data() + 3, ba.data(), W, n);
      t.accumulateBlocks(acc_b.data() + 3, ba.data(), W, n);
      report(name, "accumulateBlocks", acc_a == acc_b);
    }
  }

  std::vector<uint16_t> matrices(8 * 64);
  for (int it = 0; it < N; it++) {
    const uint32_t q = uint32_t(rnd(1, 31));
    uint8_t mat[64];
    for (int i = 0; i < 64; i++) mat[i] = uint8_t(rnd(3, 255));
    std::fill(matrices.begin(), matrices.end(), 0);
    set_intra_matrix(matrices.data(), mat);
    set_inter_matrix(matrices.data(), mat);
    alignas(16) int16_t d[64];
    for (int i = 0; i < 64; i++) d[i] = int16_t(rnd(-2047, 2047) >> rnd(0, 6));
    uint32_t ra, rb;
    ra = c.quantH263Intra(ca, d, q, 1, matrices.data());
    rb = t.quantH263Intra(cb, d, q, 1, matrices.data());
    report(name, "quantH263Intra", same(ca, cb, 64) && ra == rb);
    ra = c.dequantH263Intra(a, ca, q, 1, matrices.data());
    rb = t.dequantH263Intra(b, ca, q, 1, matrices.data());
    report(name, "dequantH263Intra", same(a, b, 64) && ra == rb);
    ra = c.quantH263Inter(ca, d, q, matrices.data());
    rb = t.quantH263Inter(cb, d, q, matrices.data());
    report(name, "quantH263Inter", same(ca, cb, 64) && ra == rb);
    ra = c.dequantH263Inter(a, ca, q, matrices.data());
    rb = t.dequantH263Inter(b, ca, q, matrices.data());
    report(name, "dequantH263Inter", same(a, b, 64) && ra == rb);
    ra = c.quantMpegInter(ca, d, q, matrices.data());
    rb = t.quantMpegInter(cb, d, q, matrices.data());
    report(name, "quantMpegInter", same(ca, cb, 64) && ra == rb);
    if (it % 2)
      for (int i = 0; i < 64; i++) ca[i] = int16_t(rnd(-32768, 32767) >> rnd(0, 15));
    ra = c.dequantMpegInter(a, ca, q, matrices.data());
    rb = t.dequantMpegInter(b, ca, q, matrices.data());
    report(name, "dequantMpegInter", same(a, b, 64) && ra == rb);
  }

  // Block helpers and the blindPP vertical deblocking, on a 64x64 image (stride 80) with the block in the middle.
  const int W = 80, H = 64;
  std::vector<uint8_t> img(W * H), ia(W * H), ib(W * H);
  for (int it = 0; it < N; it++) {
    pixels(img.data(), W * H, it);
    if (it % 3 == 1)  // blocky: flat 8x8 blocks with small steps
      for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) img[y * W + x] = uint8_t(100 + ((x / 8 + y / 8) % 3) * rnd(0, 6));
    const int QP = rnd(1, 30);
    uint8_t* va = ia.data() + 24 * W + 24;
    uint8_t* vb = ib.data() + 24 * W + 24;

    alignas(16) uint16_t acc_a[8 * 16], acc_b[8 * 16];
    for (int i = 0; i < 8 * 16; i++) acc_a[i] = acc_b[i] = uint16_t(rnd(0, 65535));
    coeffs(a, it);
    c.accumulate8x8(acc_a, a, 16);
    t.accumulate8x8(acc_b, a, 16);
    report(name, "accumulate8x8", same(acc_a, acc_b, 8 * 16));
    c.load8x8(a, img.data() + 3, W);
    t.load8x8(b, img.data() + 3, W);
    report(name, "load8x8", same(a, b, 64));

    ia = img;
    ib = img;
    c.deblockVertDefault(va, W, QP);
    t.deblockVertDefault(vb, W, QP);
    report(name, "deblockVertDefault", ia == ib);
  }
  for (const auto& f : failed) std::printf("FAIL  %s: %d of %d\n", f.first.c_str(), f.second, N);
  failed.clear();
  std::printf("%s: %s\n", name, failures ? "FAILURES" : "identical to C");
}

}  // namespace

int main() {
  for (int opt = 1; opt <= 3; opt++) {
    Isa isa;
    if (!selectIsa(opt, &isa)) continue;
    const int before = failures;
    testIsa(isaName(isa), kernelsFor(isa));
    if (failures > before) std::printf("%s: %d failing checks\n", isaName(isa), failures - before);
  }
  return failures ? 1 : 0;
}
