
#include <algorithm>
#include <cstdlib>
#include <math.h>

#include "amDCTtypedefs.h"
#include "Utilities.h"
#include "Memory.h"
#include "FrameInfo.h"


#include "smoothFilters.h"
#include "MaxMinFilter.h"





// Window filters on a whole (bordered) frame: every window is centred on its pixel and clamped to the frame. (amDCT
// 1.4.2 placed the windows one pixel off centre, let them run past the row and frame end and made the "vertical"
// SAD pass a second horizontal one.)

namespace {

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

template <bool Max>
void windowH(const uint8_t* src, uint8_t* dst, int width, int height, int r) {
  for (int h = 0; h < height; h++) {
    const uint8_t* s = src + size_t(h) * width;
    uint8_t* d = dst + size_t(h) * width;
    for (int w = 0; w < width; w++) {
      const int a = clampi(w - r, 0, width - 1), b = clampi(w + r, 0, width - 1);
      uint8_t v = s[a];
      for (int k = a + 1; k <= b; k++) v = Max ? (s[k] > v ? s[k] : v) : (s[k] < v ? s[k] : v);
      d[w] = v;
    }
  }
}

template <bool Max>
void windowV(const uint8_t* src, uint8_t* dst, int width, int height, int r) {
  for (int h = 0; h < height; h++) {
    const int a = clampi(h - r, 0, height - 1), b = clampi(h + r, 0, height - 1);
    uint8_t* d = dst + size_t(h) * width;
    for (int w = 0; w < width; w++) {
      uint8_t v = src[size_t(a) * width + w];
      for (int k = a + 1; k <= b; k++) {
        const uint8_t x = src[size_t(k) * width + w];
        v = Max ? (x > v ? x : v) : (x < v ? x : v);
      }
      d[w] = v;
    }
  }
}

uint8_t frameMax(const uint8_t* src, size_t n) {
  uint8_t v = 0;
  for (size_t i = 0; i < n; i++) v = src[i] > v ? src[i] : v;
  return v;
}

uint8_t frameMin(const uint8_t* src, size_t n) {
  uint8_t v = 255;
  for (size_t i = 0; i < n; i++) v = src[i] < v ? src[i] : v;
  return v;
}

}  // namespace

void sadWindow(FrameInfo_args* FrameInfoArgs, uint8_t* src, uint8_t* dst, uint8_t* mean, uint8_t radiusX, uint8_t radiusY) {
  const int width = FrameInfoArgs->src_width, height = FrameInfoArgs->src_height;
  uint8_t* sadH = FrameInfoArgs->MemoryArgs->DctLoopArgs[0].BF_tmp_8P;

  // horizontal: mean absolute difference of the window to the mean of its centre pixel
  const int wsx = 2 * radiusX + 1, wsy = 2 * radiusY + 1;
  for (int h = 0; h < height; h++)
    for (int w = 0; w < width; w++) {
      const size_t c = size_t(h) * width + w;
      int sad = 0;
      for (int k = -int(radiusX); k <= int(radiusX); k++)
        sad += abs(int(src[size_t(h) * width + clampi(w + k, 0, width - 1)]) - mean[c]);
      sadH[c] = uint8_t(std::min(255, sad / wsx));
    }
  // vertical, averaged with the horizontal result
  for (int h = 0; h < height; h++)
    for (int w = 0; w < width; w++) {
      const size_t c = size_t(h) * width + w;
      int sad = 0;
      for (int k = -int(radiusY); k <= int(radiusY); k++)
        sad += abs(int(src[size_t(clampi(h + k, 0, height - 1)) * width + w]) - mean[c]);
      const int temp = (int)ROUND_TOINT(((sad / wsy) + sadH[c]) / 2.0F);
      dst[c] = uint8_t(std::min(255, std::max(0, temp)));
    }
}

void maxFrame(FrameInfo_args* FrameInfoArgs, uint8_t* src, uint8_t* dst, uint8_t radiusX, uint8_t radiusY) {
  const int width = FrameInfoArgs->src_width, height = FrameInfoArgs->src_height;
  uint8_t* tmp = FrameInfoArgs->MemoryArgs->DctLoopArgs[0].BF_tmp_8P;
  FrameInfoArgs->brightMax = frameMax(src, size_t(width) * height);
  windowH<true>(src, tmp, width, height, radiusX);
  windowV<true>(tmp, dst, width, height, radiusY);
}

void minFrame(FrameInfo_args* FrameInfoArgs, uint8_t* src, uint8_t* dst, uint8_t radiusX, uint8_t radiusY) {
  const int width = FrameInfoArgs->src_width, height = FrameInfoArgs->src_height;
  uint8_t* tmp = FrameInfoArgs->MemoryArgs->DctLoopArgs[0].BF_tmp_8P;
  FrameInfoArgs->brightMin = frameMin(src, size_t(width) * height);
  windowH<false>(src, tmp, width, height, radiusX);
  windowV<false>(tmp, dst, width, height, radiusY);
}
