# amDCT — adaptive DCT deblocking, sharpening and smoothing for AviSynth+ and VapourSynth

amDCT is an adaptive filter for deblocking, sharpening, local range expansion, smoothing and bright noise removal in
a single filter. Each 8x8 block of the frame is transformed, quantised, dequantised and transformed back at several
shifted block positions, and the results are averaged (the "re-application of JPEG" idea of A. Nosratinia). The
strength adapts per frame, per block and per pixel. Based on amDCT 1.3 by Jim Conklin (2017-2019) and the 1.4.2
modernisation by Ferenc Pintér; one plugin binary serves AviSynth+ and VapourSynth on Windows, Linux and macOS.

The original documentation (`documentation/amDCT.pdf`) describes the parameters and how to tune them; the table below
gives the values this version accepts and uses.

## Formats

| Host | Formats |
|---|---|
| AviSynth+ (3.7+) | Y, planar YUV/YUVA: 8, 10, 12, 14, 16 bit |
| VapourSynth (API 4, R55+) | Gray, YUV: 8-16 bit integer |

Only the luma plane is filtered; chroma and alpha are copied. Width and height must be multiples of 8 (at least 16).
Above 8 bit the filter works on the rounded 8-bit luma and adds its change (in 8-bit steps) to the full precision
source, so the low bits of unprocessed detail stay as they are; a 16-bit clip whose low 8 bits are zero gives exactly
the 8-bit result shifted up. Float, RGB and packed formats are not supported.

Chroma: `misc/amDCTc.avs` deblocks U and V by running amDCT on them as luma (`UToY`/`VToY`). In VapourSynth the same
works with `std.ShufflePlanes`.

## Usage

```avs
# AviSynth+
amDCT(quant=4)                                   # deblock / smooth
amDCT(quant=0, adapt=20)                         # fast adaptive edge-of-block deblocking only
amDCT(quant=4, adapt=12, quality=4, sharpWAmt=6) # adaptive smoothing with sharpening
amDCT(brightStart=220, brightAmt=8)              # only the bright noise
```

```python
# VapourSynth
clip = core.amdct.amDCT(clip, quant=4)
clip = core.amdct.amDCT(clip, quant=4, adapt=12, quality=4, sharpWAmt=6)
```

## Parameters

Names, defaults and ranges as in amDCT 1.4.2 (VapourSynth uses the same names; `pf1`/`bf1`, never implemented,
exist only in AviSynth+ and are ignored).

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| quant | 0 | 0..31 | minimum smoothing strength; 0 = no smoothing |
| adapt | 0 | 0..31 | maximum adaptive strength (frame and block level); with quant=0 a fast edge-of-block deblocking |
| shift | 3 | 0..5 | shifted block positions: 1, 4, 8, 16, 32, 64 (speed vs. quality) |
| matrix | 1 | 0..255 | smoothing matrix; 1-4 strength 1, 5-8 strength 6 (see the documentation); unknown numbers use the MPEG matrix |
| qtype | 1 | 1..24 | 1 mpeg intra, 2 h263 intra, 3 mpeg inter, 4 h263 inter (weakest to strongest); 11-14 the xvid C versions of 1-4; other values work as 2 (21-23 are internal passes) |
| quality | 2 | 1..6 | 1 no adaptivity, 2 fast adaptivity, 3 block level adaptivity, 4 separate passes and halo reduction; 5 and 6 work as 4 |
| sharpWPos, sharpTPos | 5, 7 | 0..7 | first / last DCT diagonal to sharpen (only 5..7 have an effect); one given: the other takes its value |
| sharpWAmt, sharpTAmt | 0 | 0..31 | sharpening strength at sharpWPos / sharpTPos (ramp in between); one given: the other takes its value |
| expand | 0 | 0..31 | local range expansion |
| brightStart | 255 | 0..255 | luma from which bright areas get extra smoothing; also the limit for sharpening and expansion |
| brightAmt | 0 | 0..31 | extra smoothing at luma 255 (decreasing to brightStart) |
| darkStart | 0 | 0..255 | luma up to which dark detail is protected from smoothing |
| darkAmt | 0 | 0..31 | dark detail protection at luma 0 |
| showMask | 0 | 0..255 | debug views of internal frames and masks (most need quality >= 3); 18/19 show the DCT coefficients |
| T2 | 0 | 0..255 | test value (25/26 change the gamma of showMask 18/19) |
| ncpu | 1 | 1..4 | threads per frame (split over the shift positions); the output does not depend on it |
| opt | -1 | -1..3 | instruction set: -1 best, 0 C, 1 SSE4.2, 2 AVX2, 3 NEON; all give identical results |

Thread-safe: AviSynth+ MT_NICE_FILTER, VapourSynth fmParallel. With frame threading of the host, `ncpu=1` is best.

## Differences from amDCT 1.4.2

Checked sample by sample against the 1.4.2 x64 DLL; it equals a rebuilt 1.3 (32-bit) on every tested setting.

- Output is the same as 1.4.2 except:
  - the 8 border rows mirrored around the frame were off by one column (the top-right and bottom-left corners kept
    the fill value 128): a few hundred samples per frame near those corners differ;
  - quality 5 and 6 returned an unwritten frame (garbage, different on every run) and quality 6 without any other
    argument a mask: both work as quality 4;
  - quality 3/4 with adapt: the block statistics read a frame that only existed with bright/sharp/expand (otherwise a
    constant), a protection table was written and read with different indices, the 9x9 max/min and 3x3 SAD masks were
    one pixel off centre, ran past the row and frame end, and the "vertical" SAD pass was horizontal, the 3x3 mean
    overwrote the smoothed frame;
  - sharpening: the lookup ran 6 entries into the next coefficient's table, coefficients (0,7)/(7,0) were never
    sharpened, and different sharpWAmt/sharpTAmt gave the middle columns the end value instead of a ramp;
  - bright smoothing statistics counted every pixel twice (the average wrapped above 127) and the bright pixel count
    was always 0; tables lacked their last row/column and were read past their end for differences above 127;
  - ncpu > 1: threads 2-4 got an all-zero MPEG inter matrix (qtype 3 was forced to one thread, qtype 13 crashed), the
    shift positions for shift=3 differed from ncpu=1, and the work buffer kept pixels of the previous shift (all
    fixed: every ncpu gives the ncpu=1 result);
  - widths that are a multiple of 8 but not 16 read 8 bytes of row padding as picture (now mirrored edge columns);
  - qtype 24 with quant=0 divided by zero.
  - The adaptive deblocking for adapt > 0 still runs twice per frame as in 1.4.2 (running it once deblocks less;
    adapt is tuned to it).
- Measured on an MPEG-2 encode (PSNR against the source and an 8x8 grid metric, 15 settings): equal to 1.4.2 within
  0.003 dB.
- New: VapourSynth, 9-16 bit, Linux and macOS (arm64), runtime instruction set selection (SSE4.2, AVX2, NEON; the C
  code is an exact model of the SIMD arithmetic, so every platform gives the same output; before, C builds differed
  in about 4 % of the samples and added the negative ringing of the inverse DCT as white), `opt`.
- Speed (1080p, Ryzen 9 7950X, one instance): quant=4 14.6 -> 51 fps, quant=8 adapt=8 quality=4 sharpWAmt=8
  4.2 -> 7.4 fps. The work buffers are reused instead of allocated for every frame; the DCT loop transforms a row of
  blocks at a time (two blocks per AVX2 register). AVX-512 (four blocks per register) was measured slower than AVX2
  on Zen 4 and is not used.

## Building

```
meson setup build
meson compile -C build
meson test -C build        # SIMD kernels against C
```

Windows: `build.bat` (meson + ninja, clang-cl if found, else MSVC; static runtime). macOS builds `libamDCT.dylib`.
A VapourSynth wheel: `pip wheel .` (installs into `site-packages/vapoursynth/plugins`).

Tests: `test/test_amdct.py` (VapourSynth: formats, instruction sets, threads, high bit depth, errors, output digests
that are the same on every platform), `test/compare_original.py` (AviSynth+: against the 1.4.2 DLL),
`test/compare_hosts.py` (VapourSynth = AviSynth+).

## License

GNU General Public License v2 or later, see `COPYING.txt` and `Source_License_Info.txt`. The vendored AviSynth+ and
VapourSynth headers keep their own licenses (`include/`).

## Credits

- amDCT: Jim Conklin (2017-2019); 1.4 modernisation, intrinsics and 64 bit: Ferenc Pintér (2024)
- Method: A. Nosratinia, "Enhancement of JPEG-Compressed Images by Re-application of JPEG" (2001); SmoothD by Tobias
  Bergmann
- DCT and quantisation: xvidcore (fdct/idct by Pascal Massimino "skal")
- blindPP deblocking: tritical, Donald A. Graft, MarcFD, Vlad59, Tom Barry (DGDecode)
- Box blur / max / min filters after Ivan Kutskir

## History

- 2.0.0 (2026): AviSynth+ and VapourSynth plugin, meson, Linux/macOS, runtime SIMD, 9-16 bit, bug fixes (above).
- 1.4.2 (2024-12, Ferenc Pintér): intrinsics instead of the external assembler, any 8-bit planar YUV(A)/Y, frame
  properties, clear error for sizes not divisible by 8, CMake/gcc builds.
- 1.4.1 (2024-11, Ferenc Pintér): AviSynth 2.6 interface, 64 bit, inline MMX replaced by intrinsics.
- 1.3 (2019-07, Jim Conklin): fixed freeing memory twice. 1.2 (2019-06): fixed anomalies with brightStart.
  1.1 (2019-03). 1.0 (2017-03).
