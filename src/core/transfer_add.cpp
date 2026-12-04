#include "transfer_add.h"

void copy_add_16to16_c(uint16_t* dst, const uint16_t* src, uint32_t len) {
  for (uint32_t x = 0; x < len; x++) dst[x] = uint16_t(dst[x] + src[x]);
}

void copy_add3_16to16_c(uint16_t* dst, const uint16_t* src1, const uint16_t* src2, uint32_t len) {
  for (uint32_t x = 0; x < len; x++) dst[x] = uint16_t(dst[x] + src1[x] + src2[x]);
}

void copy_add4_16to16_c(uint16_t* dst, const uint16_t* src1, const uint16_t* src2, const uint16_t* src3, uint32_t len) {
  for (uint32_t x = 0; x < len; x++) dst[x] = uint16_t(dst[x] + src1[x] + src2[x] + src3[x]);
}
