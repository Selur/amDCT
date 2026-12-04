#include "amDCTtypedefs.h"

#include "DispatchLoop.h"
#include "DctLoop.h"
#include "Threading.h"

// Runs the DCT loop once per shift position (block grid offset) of the shift argument:
// 0 = 1 pass, 1 = 4, 2 = 8, 3 = 16, 4 = 32, 5 = 64 passes. The offsets are (l, u) = shift left / up by l, u pixels.
// One table per shift for every number of threads: the passes only add into the accumulator, so the output does not
// depend on ncpu. For shift=3 amDCT 1.4.2 had two tables: ncpu=1 used (3,5) and (0,1), ncpu > 1 (3,6) and (0,2) as its
// comments say. The ncpu=1 table is kept (the default output stays the same; it also deblocks slightly better).
int DispatchLoop(FrameInfo_args* FrameInfoArgs) {
  static const uint8_t shift1[4][2] = {{6, 2}, {5, 4}, {3, 3}, {1, 5}};
  static const uint8_t shift2[8][2] = {{6, 0}, {2, 1}, {7, 2}, {1, 3}, {4, 4}, {0, 5}, {5, 6}, {3, 7}};  // 8 queens
  // 4 queens in each quadrant
  static const uint8_t shift3[16][2] = {{7, 5}, {7, 1}, {6, 7}, {6, 3}, {5, 4}, {5, 0}, {4, 6}, {4, 2},
                                        {3, 5}, {3, 1}, {2, 7}, {2, 3}, {1, 4}, {1, 1}, {0, 6}, {0, 1}};

  const uint8_t ncpu = FrameInfoArgs->ncpu;
  const int starti = BLKSIZE, startj = BLKSIZE;
  uint8_t list[64][2];
  int n = 0;

  switch (FrameInfoArgs->shift) {
    case 0:
      list[n][0] = 0;
      list[n][1] = 0;
      n = 1;
      break;
    case 1:
      for (const auto& s : shift1) {
        list[n][0] = s[0];
        list[n++][1] = s[1];
      }
      break;
    case 2:
      for (const auto& s : shift2) {
        list[n][0] = s[0];
        list[n++][1] = s[1];
      }
      break;
    case 3:
      for (const auto& s : shift3) {
        list[n][0] = s[0];
        list[n++][1] = s[1];
      }
      break;
    case 4:  // 32 shifts: quincunx (checkerboard); odd rows use j = 1..8
      for (int i = 0; i < BLKSIZE; i++)
        for (int j = (i % 2); j < BLKSIZE + (i % 2); j += 2) {
          list[n][0] = uint8_t(i);
          list[n++][1] = uint8_t(j);
        }
      break;
    case 5:  // all 64 shifts
      for (int i = 0; i < BLKSIZE; i++)
        for (int j = 0; j < BLKSIZE; j++) {
          list[n][0] = uint8_t(i);
          list[n++][1] = uint8_t(j);
        }
      break;
    default:
      return 0;
  }

  DctLoop_args* DctLoopArgs = &FrameInfoArgs->MemoryArgs->DctLoopArgs[0];
  if (ncpu <= 1 || n == 1) {
    for (int k = 0; k < n; k++) DctLoop(starti - list[k][0], startj - list[k][1], DctLoopArgs);
  } else {
    for (int k = 0; k < n; k++) setShift(uint8_t(starti - list[k][0]), uint8_t(startj - list[k][1]), FrameInfoArgs);
    startDctLoop(FrameInfoArgs);
  }
  return 0;
}
