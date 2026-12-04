// SPDX-License-Identifier: GPL-2.0-or-later
// Parameters of amDCT (names and defaults of amDCT 1.4.2), shared by the AviSynth+ and VapourSynth interfaces.
#pragma once

#include <stdexcept>
#include <string>

namespace amdct {

// Named argument access of a host.
class Args {
 public:
  virtual ~Args() = default;
  virtual bool has(const char* name) const = 0;
  virtual int i(const char* name, int def) const = 0;
};

// 255 marks "not given" for the four sharpening arguments: their defaults depend on each other.
constexpr int kUnset = 255;

struct Params {
  int quant = 0;
  int adapt = 0;
  int shift = 3;
  int matrix = 1;
  int qtype = 1;
  int sharpWPos = kUnset;
  int sharpWAmt = kUnset;
  int expand = 0;
  int sharpTPos = kUnset;
  int sharpTAmt = kUnset;
  int quality = 2;
  int brightStart = 255;
  int brightAmt = 0;
  int darkStart = 0;
  int darkAmt = 0;
  int showMask = 0;
  int T2 = 0;
  int ncpu = 1;
  int opt = -1;  // -1 = best instruction set, 0 = C, 1 = SSE4.2, 2 = AVX2, 3 = NEON
};

// Resolves the sharpening defaults the way amDCT 1.4.2 did: a missing position takes the other one, or 5 (W) and
// 7 (T) when both are missing; a missing amount takes the other one; nothing given means no sharpening.
inline void resolveSharp(Params& p) {
  int& wp = p.sharpWPos;
  int& tp = p.sharpTPos;
  int& wa = p.sharpWAmt;
  int& ta = p.sharpTAmt;
  if (wp == kUnset && tp != kUnset) wp = tp;
  if (tp == kUnset && wp != kUnset) tp = wp;
  if (wp == kUnset && tp == kUnset && wa != kUnset) wp = 5;
  if (wp == kUnset && tp == kUnset && ta != kUnset) tp = 7;
  if (wa == kUnset && ta != kUnset) wa = ta;
  if (ta == kUnset && wa != kUnset) ta = wa;
  if ((wa == kUnset && ta == kUnset) || (wp == kUnset && tp == kUnset)) {
    wa = ta = wp = tp = 0;
  }
  if (tp == kUnset && wp != kUnset) {
    tp = wp;
    ta = wa;
  }
  if (tp != kUnset && wp == kUnset) {
    wp = tp;
    wa = ta;
  }
}

inline Params buildParams(const Args& a) {
  Params p;
  p.quant = a.i("quant", p.quant);
  p.adapt = a.i("adapt", p.adapt);
  p.shift = a.i("shift", p.shift);
  p.matrix = a.i("matrix", p.matrix);
  p.qtype = a.i("qtype", p.qtype);
  p.sharpWPos = a.i("sharpWPos", p.sharpWPos);
  p.sharpWAmt = a.i("sharpWAmt", p.sharpWAmt);
  p.expand = a.i("expand", p.expand);
  p.sharpTPos = a.i("sharpTPos", p.sharpTPos);
  p.sharpTAmt = a.i("sharpTAmt", p.sharpTAmt);
  p.quality = a.i("quality", p.quality);
  p.brightStart = a.i("brightStart", p.brightStart);
  p.brightAmt = a.i("brightAmt", p.brightAmt);
  p.darkStart = a.i("darkStart", p.darkStart);
  p.darkAmt = a.i("darkAmt", p.darkAmt);
  p.showMask = a.i("showMask", p.showMask);
  p.T2 = a.i("T2", p.T2);
  p.ncpu = a.i("ncpu", p.ncpu);
  p.opt = a.i("opt", p.opt);

  auto range = [](int v, int lo, int hi, const char* name) {
    if (v < lo || v > hi)
      throw std::runtime_error(std::string("amDCT: ") + name + " must be from " + std::to_string(lo) + " to " +
                               std::to_string(hi));
  };
  range(p.quant, 0, 31, "quant");
  range(p.adapt, 0, 31, "adapt");
  range(p.shift, 0, 5, "shift");
  range(p.matrix, 0, 255, "matrix");
  range(p.qtype, 1, 24, "qtype");
  if (p.sharpWPos != kUnset) range(p.sharpWPos, 0, 7, "sharpWPos");
  if (p.sharpWAmt != kUnset) range(p.sharpWAmt, 0, 31, "sharpWAmt");
  range(p.expand, 0, 31, "expand");
  if (p.sharpTPos != kUnset) range(p.sharpTPos, 0, 7, "sharpTPos");
  if (p.sharpTAmt != kUnset) range(p.sharpTAmt, 0, 31, "sharpTAmt");
  range(p.quality, 1, 6, "quality");
  if (p.sharpTPos != 0 && p.sharpTPos != kUnset && p.sharpWPos != 0 && p.sharpWPos != kUnset &&
      p.sharpWPos > p.sharpTPos)
    throw std::runtime_error("amDCT: sharpTPos must be 0 or >= sharpWPos");
  range(p.brightStart, 0, 255, "brightStart");
  range(p.brightAmt, 0, 31, "brightAmt");
  range(p.darkStart, 0, 255, "darkStart");
  range(p.darkAmt, 0, 31, "darkAmt");
  range(p.showMask, 0, 255, "showMask");
  range(p.T2, 0, 255, "T2");
  range(p.ncpu, 1, 4, "ncpu");
  range(p.opt, -1, 3, "opt");

  resolveSharp(p);
  // quality 5 and 6 were unfinished in amDCT 1.4.2 (5: the frame was never written, 6: an internal mask without any
  // other argument): both work as 4.
  if (p.quality > 4) p.quality = 4;
  if (p.brightStart >= 255) p.brightAmt = 0;
  if (p.darkStart <= 0) p.darkAmt = 0;
  return p;
}

}  // namespace amdct
