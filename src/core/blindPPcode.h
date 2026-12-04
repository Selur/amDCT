#ifndef _BLINDPPCODE_H_
#define _BLINDPPCODE_H_

#include "amDCTtypedefs.h"

void deblock_horiz(uint8_t* image, int height, int width, int stride, int quant);
void deblock_vert(uint8_t* image, int height, int width, int stride, int quant);

int deblock_horiz_default_filter(uint8_t* v, int stride, int QP);
void deblock_vert_default_filter_c(uint8_t* v, int stride, int QP);
#ifdef INTEL_INTRINSICS
void deblock_vert_default_filter_sse2(uint8_t* v, int stride, int QP);
#endif

#endif // _BLINDPPCODE_H_
