// SPDX-License-Identifier: GPL-2.0-or-later
// VapourSynth (API 4) interface: amdct.amDCT with the parameters of the AviSynth+ function (without pf1/bf1).
// Gray and YUV, 8-16 bit integer; only the luma plane is filtered, the other planes are taken over.
#include <memory>
#include <stdexcept>
#include <string>

#include "VSHelper4.h"
#include "VapourSynth4.h"
#include "core/engine.hpp"
#include "params.hpp"
#include "version.hpp"

using namespace amdct;

namespace {

struct FilterData {
  VSNode* node = nullptr;
  VSVideoInfo vi;
  std::unique_ptr<Engine> engine;
};

class VsArgs : public Args {
 public:
  VsArgs(const VSMap* in, const VSAPI* vsapi) : in_(in), vsapi_(vsapi) {}
  bool has(const char* name) const override { return vsapi_->mapNumElements(in_, name) > 0; }
  int i(const char* name, int def) const override {
    if (!has(name)) return def;
    const int64_t v = vsapi_->mapGetInt(in_, name, 0, nullptr);
    if (v < -1000000 || v > 1000000) throw std::runtime_error(std::string("amDCT: ") + name + " is out of range");
    return int(v);
  }

 private:
  const VSMap* in_;
  const VSAPI* vsapi_;
};

const VSFrame* VS_CC getFrame(int n, int reason, void* instance, void**, VSFrameContext* ctx, VSCore* core,
                              const VSAPI* vsapi) {
  auto* d = static_cast<FilterData*>(instance);
  if (reason == arInitial) {
    vsapi->requestFrameFilter(n, d->node, ctx);
    return nullptr;
  }
  if (reason != arAllFramesReady) return nullptr;

  const VSFrame* src = vsapi->getFrameFilter(n, d->node, ctx);
  const VSFrame* srcs[3] = {nullptr, src, src};
  const int planes[3] = {0, 1, 2};
  VSFrame* dst = vsapi->newVideoFrame2(&d->vi.format, d->vi.width, d->vi.height, srcs, planes, src, core);
  try {
    d->engine->process(vsapi->getReadPtr(src, 0), vsapi->getStride(src, 0), vsapi->getWritePtr(dst, 0),
                       vsapi->getStride(dst, 0));
  } catch (const std::exception& e) {
    vsapi->setFilterError(e.what(), ctx);
    vsapi->freeFrame(dst);
    vsapi->freeFrame(src);
    return nullptr;
  }
  vsapi->freeFrame(src);
  return dst;
}

void VS_CC freeFilter(void* instance, VSCore*, const VSAPI* vsapi) {
  auto* d = static_cast<FilterData*>(instance);
  vsapi->freeNode(d->node);
  delete d;
}

void VS_CC create(const VSMap* in, VSMap* out, void*, VSCore* core, const VSAPI* vsapi) {
  auto d = std::make_unique<FilterData>();
  d->node = vsapi->mapGetNode(in, "clip", 0, nullptr);
  auto fail = [&](const std::string& msg) {
    vsapi->mapSetError(out, (msg.rfind("amDCT", 0) == 0 ? msg : "amDCT: " + msg).c_str());
    vsapi->freeNode(d->node);
  };

  const VSVideoInfo* vi = vsapi->getVideoInfo(d->node);
  const VSVideoFormat& vf = vi->format;
  if (!vsh::isConstantVideoFormat(vi)) return fail("only constant format input is supported");
  if ((vf.colorFamily != cfGray && vf.colorFamily != cfYUV) || vf.sampleType != stInteger || vf.bitsPerSample > 16)
    return fail("use Gray or YUV with 8-16 bit integer samples");
  d->vi = *vi;
  try {
    const Params p = buildParams(VsArgs(in, vsapi));
    d->engine = std::make_unique<Engine>(p, vi->width, vi->height, vf.bitsPerSample);
  } catch (const std::exception& ex) {
    return fail(ex.what());
  }

  VSFilterDependency deps[1] = {{d->node, rpStrictSpatial}};
  const VSVideoInfo outvi = d->vi;
  vsapi->createVideoFilter(out, "amDCT", &outvi, getFrame, freeFilter, fmParallel, deps, 1, d.release(), core);
}

}  // namespace

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* vspapi) {
  vspapi->configPlugin("io.github.selur.amdct", "amdct", "amDCT " AMDCT_VERSION,
                       VS_MAKE_VERSION(AMDCT_VERSION_MAJOR, AMDCT_VERSION_MINOR), VAPOURSYNTH_API_VERSION, 0, plugin);
  vspapi->registerFunction(
      "amDCT",
      "clip:vnode;quant:int:opt;adapt:int:opt;shift:int:opt;matrix:int:opt;qtype:int:opt;sharpWPos:int:opt;"
      "sharpWAmt:int:opt;expand:int:opt;sharpTPos:int:opt;sharpTAmt:int:opt;quality:int:opt;brightStart:int:opt;"
      "brightAmt:int:opt;darkStart:int:opt;darkAmt:int:opt;showMask:int:opt;T2:int:opt;ncpu:int:opt;opt:int:opt;",
      "clip:vnode;", create, nullptr, plugin);
}
