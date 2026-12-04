// blindPP deblocking (default mode only), used by Adapt for the adaptive deblocking of the source.
#include <cstdlib>
#ifdef INTEL_INTRINSICS
#include <emmintrin.h>
#endif

#include "blindPPcode.h"
#include "amDCTPortab.h"
#include "kernels.hpp"

#define ABS_MACRO(X)  (((X)>0)?(X) : 0-(X))
#define ABS(X)  (((X)>0)?(X) : 0-(X))


/***************************
 * The code that follows in this file is a copy of several routines from blindPP.
 * The routines are only slightly modified from the original.
 * Most changes are in the arguments to make it easier to call from within amDCT - Jim Conklin 1-20-2013
 *
 * I found the following names in PostProcess.cpp, which is were blindPP is found, and History.text in the dgdecode158scr
 *
 *        Thank You All and the others I don't know about for this great piece of code.
 *
 "tritical"
 Donald A. Graft
 MarcFD
 Vlad59
 Tom Barry
 These source-files are changes to the mpeg2dec_dll.zip file from www.davetech.org/software2.htm

liaor@iname.com
http://members.tripod.com/~liaor
 ***************************
 */


// Horizontal deblocking filter: smooths the vertical block edges, four rows at a time. Only the default mode of
// blindPP is used (amDCT never enabled its DC mode).
void deblock_horiz(uint8_t* image, int height, int width, int stride, int quant) {
  if (quant < 1 || quant > 30) return;
  for (int y = 0; y < height; y += 4)
    for (int x = 8; x < width; x += 8) deblock_horiz_default_filter(&image[y * stride + x] - 5, stride, quant);
}

// Vertical deblocking filter: smooths the horizontal block edges, eight columns at a time.
void deblock_vert(uint8_t* image, int height, int width, int stride, int quant) {
  if (quant < 1 || quant > 30) return;
  const amdct::Kernels& k = amdct::K();
  for (int y = 8; y < height; y += 8)
    for (int x = 0; x < width; x += 8) k.deblockVertDefault(&image[y * stride + x] - 5 * stride, stride, quant);
}

/* horizontal deblocking filter used in default (non-DC) mode */
// QP is strength
int deblock_horiz_default_filter(uint8_t* v, int stride, int QP)
{
  int a3_0, a3_1, a3_2, d;
  int q1, q;
  int y;
  //  int maxPix = 160;
  //  int minPix = 64;
  //  long int amt = 0;  
  //  long int amt1 = 0;  
  //  long int amt2 = 0;  

  for (y = 0; y < 4; y++) {

    //if (v[1] > maxPix || v[2] > maxPix || v[3] > maxPix || v[4] > maxPix || v[5] > maxPix || v[6] > maxPix || v[7] > maxPix || v[8] > maxPix) {
    //    v += stride;
    //    continue;
    //}
    //if (v[1] < minPix || v[2] < minPix || v[3] < minPix || v[4] < minPix || v[5] < minPix || v[6] < minPix || v[7] < minPix || v[8] < minPix) {
    //    v += stride;
    //    continue;
    //}
    q1 = v[4] - v[5];
    q = q1 / 2;
    if (q) {

      a3_0 = q1;
      a3_0 += a3_0 << 2;
      a3_0 = 2 * (v[3] - v[6]) - a3_0;

      /* apply the 'delta' function first and check there is a difference to avoid wasting time */
      if (ABS_MACRO(a3_0) < 8 * QP) {
        a3_1 = v[3] - v[2];
        a3_2 = v[7] - v[8];
        a3_1 += a3_1 << 2;
        a3_2 += a3_2 << 2;
        a3_1 += (v[1] - v[4]) << 1;
        a3_2 += (v[5] - v[8]) << 1;
        d = ABS_MACRO(a3_0) - MIN(ABS_MACRO(a3_1), ABS_MACRO(a3_2));

        //amt1 += abs(d);    
        if (d > 0) { /* energy across boundary is greater than in one or both of the blocks */
          d += d << 2;
          d = (d + 32) >> 6;

          //amt2 += abs(d);
          if (d > 0) {
            //amt2 += abs(d);  
            //d *= SIGN(-a3_0);

            /* clip d in the range 0 ... q */
            if (q > 0) {
              if (a3_0 < 0) {
                //d = d<0 ? 0 : d;
                d = d > q ? q : d;
                //amt2 += abs(d);
                v[4] -= (uint8_t)d;
                v[5] += (uint8_t)d;
              }
            }
            else {
              if (a3_0 > 0) {
                //d = d>0 ? 0 : d;
                d = (-d) < q ? q : (-d);
                //amt2 += abs(d);                
                v[4] -= (uint8_t)d;
                v[5] += (uint8_t)d;
              }
            }
          }
        }
      }
    }

    v += stride;
  }

  //if (amt1 > amt2) amt = amt1 - amt2;
  //if (amt1 < amt2) amt = amt2 - amt1;
  //amt = abs(amt1 - amt2);
  return(1);
}


#ifdef INTEL_INTRINSICS
/* Vertical deblocking filter for use in non-flat picture regions */
// converted by PF to intrinsics
void deblock_vert_default_filter_sse2(uint8_t* v, int stride, int QP) {

  __m128i mm_0020 = _mm_set1_epi16(0x0020);
  __m128i mm_8_x_QP = _mm_set1_epi16(0x0008 * QP);
  __m128i mm7 = _mm_setzero_si128();
  __m128i mm6, mm1;
  __m128i mm0, mm2, mm3, mm4, mm5;
  int i;

  /* working in 4-pixel wide columns, left to right */
  /*i=0 in left, i=1 in right */
  for (i = 0; i < 2; i++) {
    /* v should be 64-bit aligned here */
    uint8_t* pmm1 = &(v[4 * i]);
    /* pmm1 will be 32-bit aligned but this doesn't matter as we'll use movd not movq */

    pmm1 += stride;
    mm0 = _mm_cvtsi32_si128(*(int*)pmm1);
    mm0 = _mm_unpacklo_epi8(mm0, mm7);

    pmm1 += stride;
    mm1 = _mm_cvtsi32_si128(*(int*)pmm1);
    mm1 = _mm_unpacklo_epi8(mm1, mm7);

    pmm1 += stride;
    mm2 = _mm_cvtsi32_si128(*(int*)pmm1);
    mm2 = _mm_unpacklo_epi8(mm2, mm7);

    pmm1 += stride;
    mm3 = _mm_cvtsi32_si128(*(int*)pmm1);
    mm3 = _mm_unpacklo_epi8(mm3, mm7);

    mm1 = _mm_sub_epi16(mm1, mm2);
    mm4 = mm1;
    mm1 = _mm_slli_epi16(mm1, 2);
    mm1 = _mm_add_epi16(mm1, mm4);
    mm0 = _mm_sub_epi16(mm0, mm3);
    mm0 = _mm_slli_epi16(mm0, 1);
    mm0 = _mm_sub_epi16(mm0, mm1);

    mm1 = _mm_setzero_si128();
    mm1 = _mm_cmpgt_epi16(mm1, mm0);
    mm0 = _mm_xor_si128(mm0, mm1);
    mm0 = _mm_sub_epi16(mm0, mm1);

    pmm1 += stride;
    mm1 = _mm_cvtsi32_si128(*(int*)pmm1);
    mm1 = _mm_unpacklo_epi8(mm1, mm7);

    mm3 = _mm_sub_epi16(mm3, mm1);

    pmm1 += stride;
    mm4 = _mm_cvtsi32_si128(*(int*)pmm1);
    mm4 = _mm_unpacklo_epi8(mm4, mm7);

    pmm1 += stride;
    mm5 = _mm_cvtsi32_si128(*(int*)pmm1);
    mm5 = _mm_unpacklo_epi8(mm5, mm7);

    mm2 = _mm_sub_epi16(mm2, mm4);
    mm5 = _mm_sub_epi16(mm5, mm4);
    mm4 = mm5;
    mm4 = _mm_slli_epi16(mm4, 2);
    mm5 = _mm_add_epi16(mm5, mm4);

    pmm1 += stride;
    mm4 = _mm_cvtsi32_si128(*(int*)pmm1);
    mm4 = _mm_unpacklo_epi8(mm4, mm7);

    mm1 = _mm_sub_epi16(mm1, mm4);
    mm1 = _mm_slli_epi16(mm1, 1);
    mm1 = _mm_add_epi16(mm1, mm5);

    mm4 = _mm_setzero_si128();
    mm4 = _mm_cmpgt_epi16(mm4, mm1);
    mm1 = _mm_xor_si128(mm1, mm4);
    mm1 = _mm_sub_epi16(mm1, mm4);
    /* at this point, mm0 = ABS(a3_1), mm1 = ABS(a3_2), mm2 = v3 - v6, mm3 = v4 - v5 */
    mm4 = mm1;
    mm1 = _mm_cmpgt_epi16(mm1, mm0);
    mm0 = _mm_and_si128(mm0, mm1);
    mm1 = _mm_andnot_si128(mm1, mm4);
    mm0 = _mm_or_si128(mm0, mm1);
    /* at this point, mm0 = MIN( ABS(a3_1), ABS(a3_2), mm2 = v3 - v6, mm3 = v4 - v5 */
    mm1 = mm3;
    mm3 = _mm_slli_epi16(mm3, 2);
    mm3 = _mm_add_epi16(mm3, mm1);
    mm2 = _mm_slli_epi16(mm2, 1);
    mm2 = _mm_sub_epi16(mm2, mm3);
    /* at this point, mm0 = MIN( ABS(a3_1), ABS(a3_2), mm1 = v4 - v5, mm2 = a3_0 */
    mm4 = mm2;
    mm3 = _mm_setzero_si128();
    mm3 = _mm_cmpgt_epi16(mm3, mm2);
    mm4 = _mm_xor_si128(mm4, mm3);
    mm4 = _mm_sub_epi16(mm4, mm3);
    /* compare a3_0 against 8*QP */
    mm2 = mm_8_x_QP;
    mm2 = _mm_cmpgt_epi16(mm2, mm4);
    mm2 = _mm_and_si128(mm2, mm4);

    mm4 = mm2;
    /* at this point, mm0 = MIN( ABS(a3_1), ABS(a3_2), mm1 = v4 - v5, mm2 = a3_0 , mm3 = SGN(a3_0), mm4 = ABS(a3_0) */
    mm4 = _mm_subs_epu16(mm4, mm0);
    mm0 = mm4;
    mm0 = _mm_slli_epi16(mm0, 2);
    mm0 = _mm_add_epi16(mm0, mm4);
    mm0 = _mm_add_epi16(mm0, mm_0020);
    mm0 = _mm_srai_epi16(mm0, 6);
    /* at this point, mm0 = ABS(d), mm1 = v4 - v5, mm3 = SGN(a3_0) */
    mm2 = _mm_setzero_si128();
    mm2 = _mm_cmpgt_epi16(mm2, mm1);
    mm1 = _mm_xor_si128(mm1, mm2);
    mm1 = _mm_sub_epi16(mm1, mm2);
    mm1 = _mm_srai_epi16(mm1, 1);
    /* OK at this point, mm0 = ABS(d), mm1 = ABS(q), mm2 = SGN(q), mm3 = SGN(-d) */
    mm4 = mm2;
    mm4 = _mm_xor_si128(mm4, mm3);
    mm5 = mm0;
    mm5 = _mm_cmpgt_epi16(mm5, mm1);
    mm1 = _mm_and_si128(mm1, mm5);
    mm5 = _mm_andnot_si128(mm5, mm0);
    mm1 = _mm_or_si128(mm1, mm5);
    mm1 = _mm_and_si128(mm1, mm4);
    mm1 = _mm_xor_si128(mm1, mm2);
    mm1 = _mm_sub_epi16(mm1, mm2);
    /* at this point we have d in mm1 */
    if (i == 0) {
      mm6 = mm1;
    }
  }
  /* add d to rows l4 and l5 in memory... */
  uint8_t* pmm1 = &(v[4 * stride]);
  mm6 = _mm_packs_epi16(mm6, mm1); // no panic on warning, mm6 was filled in the first i==0 loop
  // Shuffle the packed result to place the second argument's packed values in the correct position
  // since the original MMX case packed the second argument's 0-63 into the target's 32-63 bits
  mm6 = _mm_shuffle_epi32(mm6, _MM_SHUFFLE(3, 1, 2, 0));
  mm0 = _mm_loadl_epi64((__m128i*)pmm1);
  mm0 = _mm_sub_epi8(mm0, mm6);
  _mm_storel_epi64((__m128i*)pmm1, mm0);

  pmm1 += stride;
  mm6 = _mm_add_epi8(mm6, _mm_loadl_epi64((__m128i*)pmm1));
  _mm_storel_epi64((__m128i*)pmm1, mm6);

}
#endif

/* Vertical deblocking filter for use in non-flat picture regions */
// obtained from _ORIGINAL, self_check case
// plus define SIGN macro
#define SIGN(X)   (((X)>0)?1:-1)

void deblock_vert_default_filter_c(uint8_t* v, int stride, int QP)
{
  //  int i;

    /* define semi-constants to enable us to move up and down the picture easily... */
  int l1 = 1 * stride;
  int l2 = 2 * stride;
  int l3 = 3 * stride;
  int l4 = 4 * stride;
  int l5 = 5 * stride;
  int l6 = 6 * stride;
  int l7 = 7 * stride;
  int l8 = 8 * stride;
  int a3_0_SC, a3_1_SC, a3_2_SC, d_SC, q_SC;
  //uint8_t selfcheck[8][2];

    /* compute selfcheck matrix for later comparison */
  for (int x = 0; x < 8; x++)
  {
    a3_0_SC = 2 * v[l3 + x] - 5 * v[l4 + x] + 5 * v[l5 + x] - 2 * v[l6 + x];
    a3_1_SC = 2 * v[l1 + x] - 5 * v[l2 + x] + 5 * v[l3 + x] - 2 * v[l4 + x];
    a3_2_SC = 2 * v[l5 + x] - 5 * v[l6 + x] + 5 * v[l7 + x] - 2 * v[l8 + x];
    q_SC = (v[l4 + x] - v[l5 + x]) / 2;

    if (ABS(a3_0_SC) < 8 * QP)
    {

      d_SC = ABS(a3_0_SC) - MIN(ABS(a3_1_SC), ABS(a3_2_SC));
      if (d_SC < 0) d_SC = 0;

      d_SC = (5 * d_SC + 32) >> 6;
      d_SC *= SIGN(-a3_0_SC);

      //printf("d_SC[%d] preclip=%d\n", x, d_SC);
      /* clip d in the range 0 ... q */
      if (q_SC > 0)
      {
        d_SC = d_SC < 0 ? 0 : d_SC;
        d_SC = d_SC > q_SC ? q_SC : d_SC;
      }
      else
      {
        d_SC = d_SC > 0 ? 0 : d_SC;
        d_SC = d_SC < q_SC ? q_SC : d_SC;
      }
    }
    else
    {
      d_SC = 0;
    }

    v[l4 + x + 0 * stride] = v[l4 + x] - d_SC;
    v[l4 + x + 1 * stride] = v[l5 + x] + d_SC;
    //selfcheck[x][0] = v[l4 + x] - d_SC;
    //selfcheck[x][1] = v[l5 + x] + d_SC;
  }

  /* do selfcheck */
  /*
  for (x = 0; x < 8; x++)
  {
    for (y = 0; y < 2; y++)
    {
      v[l4 + x + y * stride] = selfcheck[x][y];
    }
  }
  */
}
