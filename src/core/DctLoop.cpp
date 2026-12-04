#include "avs/config.h"
#include <math.h>

#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <vector>


#include "amDCTtypedefs.h"

#include "DctLoop.h"

#include "LumaBlockInfo.h"
#include "Utilities.h"
#include "FitRange.h"
#include "transfer_add.h"

#include "Matrix.h"

#include "quant/quant.h"
#include "quant/quant_matrix.h"
#include "kernels.hpp"

using amdct::K;

void init_intra_matrixF(uint16_t* mpeg_quant_matrices, float quant);

void quantDequant_sharp(int16_t* dct_block, const uint8_t* quant_sharp_preComp);




#define SCALEBITS 17

// There are 3 buffers that the primary smoothing algorithm uses.
// 1: The uint8_t source buffer BF_src.  The values in this are never changed.
//    The source buffer is copied into the shifted position of the work buffer.
// 2: The uint8_t work buffer BF_work. The primary smoothing algorithm outputs uint16_t
//    values which are added with the existing values in the accumulator buffer. 
// 3: The uint16_t accumulator buffer BF_accum. 
//
//uint8_t  BF_src      The source      buffer
//uint8_t  BF_work     The work        buffer
//uint16_t BF_accum    The accumulator buffer
//
//uint8_t  *BF_srcP    The source      buffer pointer
//uint8_t  *BF_workP   The work        buffer pointer
//uint16_t *BF_accumP  The accumulator buffer pointer


namespace {

// The quantisation of one block between fdct and idct: the block adaptive strength selects the matrices, then
// sharpening, range expansion and the quant/dequant pair of the qtype.
void quantBlock(int16_t* dct_block, int blkNum, const DctLoop_args* args, const amdct::Kernels& k) {
  alignas(16) int16_t coeff_block[64];
  uint8_t qtype = args->qtype;
  const uint8_t quant = args->quant;
  const uint8_t doDCTadapt = args->doDCTadapt;  // 1: block adaptive smooth, expand and sharp strength
  const uint8_t expand = args->expand;
  const uint8_t sharpWAmt = args->sharpWAmt, sharpTAmt = args->sharpTAmt;
  uint16_t* quant_intra_matrix = args->quant_intra_matrix;
  uint16_t* quant_inter_matrix = args->quant_inter_matrix;

  // Get the quant value for the block we are processing.
  // 31 matrices, corresponding to 31 strengths, have been computed for each type of processing.
  // The 31 strengths implement 31 levels of smoothing between the user argument quant and the computed frameQuant
  // (which ranges from quant to adapt).
  uint8_t blkQuantVal = args->blkAdaptSmoothAmt[blkNum];
  if (doDCTadapt == 0 || qtype == 5) blkQuantVal = quant;
  if (blkQuantVal > 30) blkQuantVal = 30;
  const uint16_t* qtype1_matrix_quant = args->qtype1_matrix_quant[blkQuantVal];
  const uint16_t* qtype1_matrix = args->qtype1_matrix[blkQuantVal];
  const uint16_t* qtype11_matrix_quant = args->qtype11_matrix_quant[blkQuantVal];
  const uint16_t* qtype11_matrix = args->qtype11_matrix[blkQuantVal];
  if (blkQuantVal <= 5 && qtype == 1) qtype = 11;  // qtype == 1 needs quant > 4 to work.

  // The range expansion matrices for this block (31 strengths from 0 to expand).
  uint8_t blkExpandVal = args->blkAdaptExpandAmt[blkNum];
  if (doDCTadapt == 0) blkExpandVal = expand;
  if (blkExpandVal >= 30) blkExpandVal = 30;
  const uint16_t* qtype1_matrix_quant_range = args->qtype1_matrix_quant_range[blkExpandVal];
  const uint16_t* qtype1_matrix_range = args->qtype1_matrix_range[blkExpandVal];

  // Sharpening: block adaptive sharpening did not work well and is off; the strength is max(sharpWAmt, sharpTAmt).
  const uint8_t* quant_sharp_preComp = args->quant_sharp_preComp[args->sharpMaxWT];

  // doing sharp before range expand gives slightly better results than doing range expand first.
  if (qtype < 20 && (sharpWAmt > 0 || sharpTAmt > 0)) quantDequant_sharp(dct_block, quant_sharp_preComp);
  if (qtype < 20 && expand > 0) k.quantDequant14(dct_block, qtype1_matrix_range, qtype1_matrix_quant_range);

  // qtype 21-23 are the internal sharpen / expand passes (quant 0); without quant there is nothing to quantise
  // (amDCT 1.4.2 divided by zero for qtype 24 with quant=0).
  if (!(quant > 0 || (qtype >= 21 && qtype <= 23))) return;

  // The quant dequant pairs, from weakest to strongest: mpeg intra, h263 intra, mpeg inter, h263 inter
  // (qtype 1-4). 11-14 are the C versions of xvid (11 is also used for qtype 1, see above).
  switch (qtype) {
    case 1: {
      const int16_t dbzero = dct_block[0];
      k.quantDequant(dct_block, qtype1_matrix, qtype1_matrix_quant);
      dct_block[0] = dbzero;
      break;
    }
    case 2:
      k.quantH263Intra(coeff_block, dct_block, quant, 1, quant_intra_matrix);
      k.dequantH263Intra(dct_block, coeff_block, quant, 1, quant_intra_matrix);
      break;
    case 3:
      k.quantMpegInter(coeff_block, dct_block, quant, quant_inter_matrix);
      k.dequantMpegInter(dct_block, coeff_block, quant, quant_inter_matrix);
      break;
    case 4:
      k.quantH263Inter(coeff_block, dct_block, quant, quant_intra_matrix);
      k.dequantH263Inter(dct_block, coeff_block, quant, quant_intra_matrix);
      break;
    case 11:  // with differently scaled shift and rounder
      k.quantDequant14(dct_block, qtype11_matrix, qtype11_matrix_quant);
      break;
    case 12:
      quant_h263_intra_c(coeff_block, dct_block, quant, 1, quant_intra_matrix);
      dequant_h263_intra_c(dct_block, coeff_block, quant, 1, quant_intra_matrix);
      break;
    case 13:
      quant_mpeg_inter_c(coeff_block, dct_block, quant, quant_inter_matrix);
      dequant_mpeg_inter_c(dct_block, coeff_block, quant, quant_inter_matrix);
      break;
    case 14:
      quant_h263_inter_c(coeff_block, dct_block, quant, quant_intra_matrix);
      dequant_h263_inter_c(dct_block, coeff_block, quant, quant_intra_matrix);
      break;
    case 21:  // sharpening in its own pass
      quantDequant_sharp(dct_block, quant_sharp_preComp);
      break;
    case 22:  // range expansion in its own pass
      k.quantDequant14(dct_block, qtype1_matrix_range, qtype1_matrix_quant_range);
      break;
    case 23:  // combined range expand and sharpening
      quantDequant_sharp(dct_block, quant_sharp_preComp);
      k.quantDequant14(dct_block, qtype1_matrix_range, qtype1_matrix_quant_range);
      break;
    default:  // like 2
      k.quantH263Intra(coeff_block, dct_block, quant, 1, quant_intra_matrix);
      k.dequantH263Intra(dct_block, coeff_block, quant, 1, quant_intra_matrix);
      break;
  }
}

// showMask 18/19: shows the DCT coefficients of the block as pixels (18 before, 19 after the quantisation),
// transposed so that horizontal and vertical structures look horizontal and vertical.
void showDctBlock(int16_t* dct_block, int T2) {
  int16_t tmp[64];
  memcpy(tmp, dct_block, sizeof(tmp));
  const float gamma = T2 == 25 ? 1.0f : (T2 == 26 ? 4.0f : 2.0f);
  for (int x = 0; x < 8; x++)
    for (int y = 0; y < 8; y++) {
      if (x == 0 && y == 0) continue;
      const int16_t temp = tmp[x * 8 + y];
      dct_block[y * 8 + x] = temp < 0 ? (int16_t)(255 - Int_fitRangeGamma_Int(abs(temp), 0, 640, gamma, 128, 255))
                                      : (int16_t)Int_fitRangeGamma_Int(temp, 0, 640, gamma, 128, 255);
    }
  // dct_block[0] holds the average luma of the block
  dct_block[0] = (int16_t)Int_FitRange_Int(tmp[0], 0, 2044, 0, 255);
}

}  // namespace


// The core of the amDCT algorithm, which is based directly on SmoothD2, based on SmoothD, based on "JPEG
// Post-Processing through Re-application of JPEG" by Aria Nosratinia (see "JPEG resampling paper.pdf" in the
// documentation folder): one shift position. The frame is copied to the work buffer at the offset (starti, startj),
// every 8x8 block is transformed, quantised and transformed back, and the clipped result is added to the
// accumulator. The blocks of a block row go through each step together (load, fdct, quantisation per block, idct,
// accumulate), so that the SIMD kernels can work on several blocks at once.
void DctLoop(int starti, int startj, DctLoop_args* args) {
  const amdct::Kernels& k = K();
  const uint32_t numBlocks_wide = args->numBlocks_wide;
  const uint32_t numBlocks_high = args->numBlocks_high;
  const uint32_t src_width = args->src_width;
  const uint32_t src_height = args->src_height;
  const int showMask = args->showMask;

  const ptrdiff_t offset = ptrdiff_t(startj) * BLKSIZE * numBlocks_wide + starti;
  const ptrdiff_t rowStride = ptrdiff_t(numBlocks_wide) << 3;  // pixels per row of the work buffer
  const ptrdiff_t blkStride = ptrdiff_t(numBlocks_wide) << 6;  // pixels per block row

  // Copy the source to its shifted position in the work buffer.
  {
    const uint8_t* s = args->BF_srcP;
    uint8_t* w = args->BF_workP + offset;
    for (uint32_t h = 0; h < src_height; h++) {
      MY_MEMCPY(w, s, src_width);
      s += src_width;
      w += rowStride;
    }
  }

  // The blocks also cover work buffer pixels outside the shifted frame (left/top of the offset, right/bottom of the
  // frame). Fill them by replicating the frame edge, so that they do not hold what an earlier shift of this thread
  // left there: otherwise the result would depend on the order of the shifts and on ncpu.
  {
    const size_t ws = size_t(rowStride);
    const size_t wrows = size_t(numBlocks_high + 1) << 3;
    uint8_t* w = args->BF_workP;
    const size_t c0 = size_t(starti), c1 = size_t(starti) + src_width;  // copied columns [c0, c1)
    const size_t r0 = size_t(startj), r1 = std::min(wrows, size_t(startj) + src_height);
    for (size_t r = r0; r < r1; r++) {
      uint8_t* row = w + r * ws;
      memset(row, row[c0], c0);
      if (c1 < ws) memset(row + c1, row[c1 - 1], ws - c1);
    }
    for (size_t r = 0; r < r0; r++) memcpy(w + r * ws, w + r0 * ws, ws);
    for (size_t r = r1; r < wrows; r++) memcpy(w + r * ws, w + (r1 - 1) * ws, ws);
  }

  // The accumulator is addressed in frame coordinates: block (row, col) adds to accum[row * blkStride + col * 8 -
  // offset]; blocks whose position lies before the start of the accumulator (the top-left corner) are skipped.
  std::vector<int16_t> storage(size_t(numBlocks_wide) * 64 + 32);
  int16_t* blocks = reinterpret_cast<int16_t*>((reinterpret_cast<uintptr_t>(storage.data()) + 63) & ~uintptr_t(63));
  const bool showDct = showMask == 18 || showMask == 19;

  for (uint32_t row = 0; row < numBlocks_high; row++) {
    const ptrdiff_t rowAccum = ptrdiff_t(row) * blkStride - offset;  // accumulator index of block 0 of this row
    const int first = rowAccum >= 0 ? 0 : int((-rowAccum + 7) / 8);
    const int n = int(numBlocks_wide) - first;
    if (n <= 0) continue;
    const uint8_t* work = args->BF_workP + ptrdiff_t(row) * blkStride + ptrdiff_t(first) * 8;
    uint16_t* accum = args->BF_accumP + rowAccum + ptrdiff_t(first) * 8;
    const int blkNum0 = int(row * numBlocks_wide) + first;

    k.fdctBlocks(blocks, work, rowStride, n);
    for (int b = 0; b < n; b++) {
      int16_t* blk = blocks + 64 * b;
      if (showMask != 18) quantBlock(blk, blkNum0 + b, args, k);
      if (showDct) showDctBlock(blk, args->T2);
    }
    if (showDct)
      k.accumulateBlocks(accum, blocks, rowStride, n);  // showMask 18/19 show the coefficients
    else
      k.idctAccumulateBlocks(blocks, accum, rowStride, n);
  }
}




static const uint8_t sharpTestmatrix[64] = {
      1, 1, 1, 1, 1, 2, 2, 2,
      1, 1, 1, 1, 2, 2, 2, 1,
      1, 1, 1, 2, 2, 2, 1, 1,
      1, 1, 2, 2, 2, 1, 1, 1,
      1, 2, 2, 2, 1, 1, 1, 1,
      2, 2, 2, 1, 1, 1, 1, 1,
      2, 2, 1, 1, 1, 1, 1, 1,
      2, 1, 1, 1, 1, 1, 1, 1
};



//  When doing sharpening the values in quant_sharp_preComp
//  have been set so that the amount of sharpening wanted is done at each position within a block.
//  We use the "sharp" matrices because sharpening is a range expansion for a particular
//  set of positions within a block.    
void quantDequant_sharp(
  int16_t* dct_block,
  const uint8_t* quant_sharp_preComp) {

  int     i;
  int32_t level, absLevel, absLevelOrig;
  uint8_t row, r;
  uint8_t col;
  // The table holds 64 values per coefficient (Sharp.cpp); amDCT 1.4.2 looked up 70 (MAX_LEVEL_IDX), so levels 64..69
  // read the next coefficient's entries. Its loops also stopped at row 6 and column 6, missing (0,7) and (7,0).
  int   levelCutoff = 64;

  for (row = 0; row < 8; row++) {
    r = row << 3;
    for (col = 0; col < 8; col++) {    // if row==0 col goes from 5-7 (5 to 5+2)   row==1 col goes from 4-6 (4 to 4+2)
      i = r + col;

      if (sharpTestmatrix[i] == 1) continue;

      level = dct_block[i];

      if (level == 0) continue;

      absLevelOrig = abs(level);
      if (absLevelOrig >= levelCutoff) continue;   // Since we are sharpening we know that the level will get larger therefor level needs to be < levelCutoff to have headroom for sharpening.
      absLevel = absLevelOrig;

      // 64 is the 64 pixels in an 8x8 block.  MAX_LEVEL_IDX are the 64 resulting 8 bit values for each position in the 8x8 block, which are obtained from precomputing the new DCT values. 
      // They are accessed as a 64x64 array with the first index being the pixel location and the second being the resulting values.
      // quant_sharp_preComp[0][j][i*64 + absLevel]    [0]=NCPU  [j]=BLOCK_ADAPT   [i*64 + absLevel]=  i= row*8 + col the DCT position     k=0...63 is the input DCT value, the cell contains the returned DCT value

       //absLevel = quant_sharp_preComp[i*64 + absLevel]; 
      absLevel = quant_sharp_preComp[(i << 6) + absLevel];

      if (absLevel == 0) continue;  // No change in value.

      if (row == 0 || col == 0) {  // This keeps us from over sharpening horizontal or vertical lines.
        //absLevel = (absLevel + absLevelOrig + 1)>>1;
        absLevel = (absLevel + absLevelOrig) >> 1;
      }

      if (level > 0)  level = absLevel;
      else            level = -absLevel;

      dct_block[i] = (int16_t)level;
    }
  }

  return;
}
