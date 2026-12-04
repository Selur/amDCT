// SPDX-License-Identifier: GPL-2.0-or-later
// AviSynth+ interface: amDCT with the argument list of amDCT 1.4.2 plus opt. Y and planar YUV(A), 8-16 bit integer;
// only the luma plane is filtered, the other planes are copied.
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "avisynth.h"
#include "core/engine.hpp"
#include "params.hpp"
#include "version.hpp"

using namespace amdct;

namespace {

// pf1 and bf1 (motion compensated neighbour frames) were never implemented; they are accepted and ignored.
const char* const kSignature =
    "c[pf1]c[bf1]c[quant]i[adapt]i[shift]i[matrix]i[qtype]i[sharpWPos]i[sharpWAmt]i[expand]i[sharpTPos]i"
    "[sharpTAmt]i[quality]i[brightStart]i[brightAmt]i[darkStart]i[darkAmt]i[showMask]i[T2]i[ncpu]i[opt]i";

class AmDctAvs : public GenericVideoFilter {
 public:
  AmDctAvs(PClip child, const Params& p, IScriptEnvironment* env) : GenericVideoFilter(child) {
    try {
      env->CheckVersion(8);
      has_v8_ = true;
    } catch (const AvisynthError&) {
      has_v8_ = false;
    }
    try {
      engine_ = std::make_unique<Engine>(p, vi.width, vi.height, vi.BitsPerComponent());
    } catch (const std::exception& e) {
      env->ThrowError("%s", e.what());
    }
  }

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override {
    PVideoFrame src = child->GetFrame(n, env);
    PVideoFrame dst = has_v8_ ? env->NewVideoFrameP(vi, &src) : env->NewVideoFrame(vi);
    try {
      engine_->process(src->GetReadPtr(PLANAR_Y), src->GetPitch(PLANAR_Y), dst->GetWritePtr(PLANAR_Y),
                       dst->GetPitch(PLANAR_Y));
    } catch (const std::exception& e) {
      env->ThrowError("%s", e.what());
    }
    static const int planes[3] = {PLANAR_U, PLANAR_V, PLANAR_A};
    for (int pl : planes) {
      if (pl == PLANAR_A ? !vi.IsYUVA() : vi.IsY()) continue;
      env->BitBlt(dst->GetWritePtr(pl), dst->GetPitch(pl), src->GetReadPtr(pl), src->GetPitch(pl),
                  src->GetRowSize(pl), src->GetHeight(pl));
    }
    return dst;
  }

  int __stdcall SetCacheHints(int cachehints, int frame_range) override {
    (void)frame_range;
    return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
  }

 private:
  bool has_v8_ = false;
  std::unique_ptr<Engine> engine_;
};

// Named access to the positional AVSValue array, indexed by the signature.
class AvsArgs : public Args {
 public:
  explicit AvsArgs(const AVSValue& a) : a_(a) {}
  bool has(const char* name) const override {
    const int k = index(name);
    return k >= 0 && a_[k].Defined();
  }
  int i(const char* name, int def) const override { return has(name) ? a_[index(name)].AsInt() : def; }

 private:
  static int index(const char* name) {
    int k = 0;
    for (const char* c = kSignature; *c; k++) {
      if (*c == '[') {
        const char* e = std::strchr(c, ']');
        if (size_t(e - c - 1) == std::strlen(name) && std::strncmp(c + 1, name, size_t(e - c - 1)) == 0) return k;
        c = e + 2;
      } else {
        c++;
      }
    }
    return -1;
  }
  const AVSValue& a_;
};

AVSValue __cdecl Create(AVSValue a, void*, IScriptEnvironment* env) {
  PClip child = a[0].AsClip();
  const VideoInfo& vi = child->GetVideoInfo();
  if (!(vi.IsY() || (vi.IsPlanar() && (vi.IsYUV() || vi.IsYUVA()))) || vi.BitsPerComponent() > 16)
    env->ThrowError("amDCT: input must be Y or planar YUV(A) with 8-16 bit integer samples");
  Params p;
  try {
    p = buildParams(AvsArgs(a));
  } catch (const std::exception& e) {
    env->ThrowError("%s", e.what());
  }
  return new AmDctAvs(child, p, env);
}

}  // namespace

#ifdef _WIN32
#define AMDCT_AVS_EXPORT extern "C" __declspec(dllexport)
#else
#define AMDCT_AVS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

const AVS_Linkage* AVS_linkage = nullptr;

AMDCT_AVS_EXPORT const char* __stdcall AvisynthPluginInit3(IScriptEnvironment* env, const AVS_Linkage* const vectors) {
  AVS_linkage = vectors;
  env->AddFunction("amDCT", kSignature, Create, nullptr);
  return "amDCT " AMDCT_VERSION;
}
