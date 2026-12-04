#ifndef _TRANSFER_ADD_H_
#define _TRANSFER_ADD_H_

#include "amDCTtypedefs.h"

// Sum of the accumulators of the internal threads (16-bit wrap-around, as the SIMD adds of 1.4.2).
void copy_add_16to16_c(uint16_t* dst, const uint16_t* src, uint32_t len);
void copy_add3_16to16_c(uint16_t* dst, const uint16_t* src1, const uint16_t* src2, uint32_t len);
void copy_add4_16to16_c(uint16_t* dst, const uint16_t* src1, const uint16_t* src2, const uint16_t* src3, uint32_t len);

#endif // _TRANSFER_ADD_H_
