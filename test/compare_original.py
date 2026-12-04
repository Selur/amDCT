#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Compares the port with the amDCT 1.4.2 DLL inside AviSynth+ (Windows).

Both scripts read the same y4m file with BestSource. For each colour format and parameter set the luma of every
frame is compared; the report gives the number of differing samples, the largest difference and how many of them lie
outside the two corners whose border mirroring 1.4.2 got wrong (top right / bottom left, 16x16 pixels). Settings that
only use the fixed paths (see README, differences) are expected to differ in the corners only.

Usage: python -I compare_original.py --original amDCT-1.4.2.dll --plugin build/amDCT.dll --avs2yuv avs2yuv64.exe
       --avs-bestsource BestSource.dll [--work DIR] [--frames N] CLIP.y4m...
Width and height of the clips must be multiples of 8.
"""
import argparse
import concurrent.futures
import os
import subprocess
import sys

import numpy as np

FORMATS = {
    "YV12": "",
    "YV16": "ConvertToYV16()",
    "YV24": "ConvertToYV24()",
    "Y8": "ConvertToY8()",
}

# parameter set -> True if only the corners may differ
PARAMS = {
    "": True,
    "quant=4": True,
    "quant=8, adapt=8": True,
    "quant=12, adapt=16": True,
    "quant=4, qtype=2": True,
    "quant=4, qtype=3": True,
    "quant=4, qtype=4": True,
    "quant=5, qtype=14": True,
    "quant=4, expand=4": True,
    "quant=6, shift=5, matrix=8": True,
    "quant=4, shift=0": True,
    "quant=4, quality=1": True,
    "adapt=10": True,
    "quant=4, brightStart=200, brightAmt=10, darkStart=40, darkAmt=8": True,
    "quant=4, sharpWAmt=10": False,                 # sharpening table fixes
    "quant=8, adapt=12, quality=4": False,          # block statistics and mask fixes
    "quant=4, expand=6, quality=4": False,
    "quant=4, ncpu=4": False,                       # 1.4.2 used other shift positions with ncpu > 1
    "quant=4, qtype=3, ncpu=4": True,               # 1.4.2 forced ncpu=1 there
}
ALL_FORMAT_PARAMS = {"quant=4", "quant=8, adapt=12, quality=4"}


def fwd(p):
    return os.path.abspath(p).replace("\\", "/")


def luma(avs2yuv, path, text, w, h, chroma):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    p = subprocess.run([avs2yuv, "-nstdr", "-raw", path, "-o", "-"], capture_output=True)
    fsize = w * h + chroma
    if p.returncode != 0 or not p.stdout or len(p.stdout) % fsize:
        raise RuntimeError("%s: rc=%d %s" % (path, p.returncode, p.stderr.decode(errors="replace").strip()[-400:]))
    a = np.frombuffer(p.stdout, np.uint8).reshape(-1, fsize)[:, :w * h]
    return a.reshape(-1, h, w).astype(np.int16)


def header(clip):
    with open(clip, "rb") as f:
        line = f.readline().decode()
    w = int(next(t[1:] for t in line.split() if t[0] == "W"))
    h = int(next(t[1:] for t in line.split() if t[0] == "H"))
    return w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", required=True)
    ap.add_argument("--plugin", required=True)
    ap.add_argument("--work", default="compare_original_work")
    ap.add_argument("--avs2yuv", required=True, help="avs2yuv64 executable")
    ap.add_argument("--avs-bestsource", required=True, help="BestSource plugin for AviSynth+")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("clips", nargs="+")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)

    cases = []
    for ci, clip in enumerate(a.clips):
        w, h = header(clip)
        for fmt, conv in FORMATS.items():
            for prm, corners_only in PARAMS.items():
                if fmt != "YV12" and prm not in ALL_FORMAT_PARAMS:
                    continue
                cases.append((ci, clip, w, h, fmt, conv, prm, corners_only))

    chroma = {"YV12": lambda w, h: w * h // 2, "YV16": lambda w, h: w * h, "YV24": lambda w, h: 2 * w * h,
              "Y8": lambda w, h: 0}

    def one(idx_case):
        idx, (ci, clip, w, h, fmt, conv, prm, corners_only) = idx_case
        head = 'LoadPlugin("%s")\nLoadPlugin("%%s")\nBSVideoSource("%s")\n%s\nTrim(0, %d)\n' % (
            fwd(a.avs_bestsource), fwd(clip), conv, a.frames - 1)
        o = luma(a.avs2yuv, os.path.join(a.work, "o%04d.avs" % idx),
                 head % fwd(a.original) + "amDCT(%s)\n" % prm, w, h, chroma[fmt](w, h))
        n = luma(a.avs2yuv, os.path.join(a.work, "p%04d.avs" % idx),
                 head % fwd(a.plugin) + "amDCT(%s)\n" % prm, w, h, chroma[fmt](w, h))
        d = np.abs(o - n)
        corner = np.zeros((h, w), bool)
        corner[:16, w - 16:] = True
        corner[h - 16:, :16] = True
        outside = int((d[:, ~corner] > 0).sum())
        return ci, fmt, prm, corners_only, int((d > 0).sum()), int(d.max()), outside

    failures = 0
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex:
        for ci, fmt, prm, corners_only, nd, mx, outside in ex.map(one, enumerate(cases)):
            ok = outside == 0 or not corners_only
            failures += not ok
            print("%s clip%d %-5s amDCT(%s): %d samples differ (max %d), %d outside the corners%s" % (
                "ok  " if ok else "FAIL", ci, fmt, prm, nd, mx, outside,
                "" if corners_only else " (fixes expected)"))
    print("%d unexpected differences" % failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
