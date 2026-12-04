#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""VapourSynth test of amDCT: formats, instruction sets, threads, high bit depth, errors and output digests.

Usage: python test_amdct.py [PLUGIN] [--update]
Without PLUGIN the plugin installed with the wheel (site-packages/vapoursynth/plugins) is used.
The digests are the MD5 of the filtered luma of a synthetic blocky clip; every instruction set and every system must
give the same bytes (--update prints the current digests).
"""
import argparse
import hashlib
import sys

import numpy as np
import vapoursynth as vs

core = vs.core
failures = []

# (arguments, MD5 of the luma of the 8 bit 320x240 clip, 3 frames)
CASES = [
    ({}, "bbee4c7571b5170b64d6137986092a0d"),
    ({"quant": 4}, "40afc34a3492dff29a4bf3f4360faebc"),
    ({"quant": 8, "adapt": 8}, "5a17e6f84f9e43c97d25a85e0430d667"),
    ({"quant": 12, "adapt": 16, "quality": 4}, "bf80a15e6d17d9f7a34db30685352700"),
    ({"quant": 4, "qtype": 2}, "ef76956037bb70feba0022db21065b08"),
    ({"quant": 4, "qtype": 3}, "64c0805b9360eefe82ebe1515195d9e7"),
    ({"quant": 4, "qtype": 4}, "53347c03f30a67a7002577d999757bf3"),
    ({"quant": 5, "qtype": 13}, "6e4b8002b2fb194e809ccd9aea43036d"),
    ({"quant": 4, "sharpWAmt": 10}, "46cf78378c641a4f18d48cbb910c0d3c"),
    ({"quant": 4, "sharpWAmt": 4, "sharpTAmt": 12, "quality": 4}, "be764e8fa1171c8c4b66cf6bf3a73ae5"),
    ({"quant": 4, "expand": 6, "quality": 3}, "5e8b1d23c47585794848fa5ae4f7cdb5"),
    ({"quant": 6, "brightStart": 180, "brightAmt": 10, "darkStart": 40, "darkAmt": 8, "quality": 4}, "b4311dfaa1283803ffb05beab8ce8374"),
    ({"quant": 6, "shift": 0}, "7ac3975f7a00ea9c41d919dcaa781932"),
    ({"quant": 6, "shift": 5, "matrix": 8}, "d53a97ed7ad54232bd1d3670ee628b38"),
    ({"adapt": 10, "quality": 4}, "7f00aadef35aa713ac50442ba748e965"),
    ({"quant": 4, "showMask": 9, "quality": 4}, "665aa8121a217878bfb107c8a930bcd8"),
]
DIGESTS = {}


def check(ok, what):
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


def image(h, w, seed):
    """Blocky picture: 8x8 blocks with flat levels and steps, a few edges and noise (8 bit values as float)."""
    rng = np.random.default_rng(seed)
    blocks = np.kron(rng.integers(40, 200, (h // 8 + 1, w // 8 + 1)), np.ones((8, 8)))[:h, :w]
    y, x = np.mgrid[0:h, 0:w]
    edges = 60.0 * ((x + 2 * y) % 97 < 30) + 30.0 * np.sin(x / 9.0) * np.cos(y / 13.0)
    return np.clip(blocks * 0.7 + edges + rng.normal(0, 3, (h, w)), 0, 255)


def source(fmt, w=320, h=240, frames=3, scale=None):
    """Clip of the format; luma from image(), chroma a smooth gradient. scale: integer factor for the samples
    (default: full range of the bit depth)."""
    clip = core.std.BlankClip(width=w, height=h, format=fmt, length=frames)
    bits = clip.format.bits_per_sample

    def fill(n, f):
        out = f.copy()
        for p in range(out.format.num_planes):
            a = np.asarray(out[p])
            ph, pw = a.shape
            v = image(ph, pw, 10 * n) if p == 0 else np.fromfunction(lambda i, j: 60 + (i + 2 * j) % 120, (ph, pw))
            if scale is None:
                v = np.rint(v * ((1 << bits) - 1) / 255.0)
            else:
                v = np.rint(v) * scale
            a[...] = v.astype(a.dtype)
        return out

    return core.std.ModifyFrame(clip, clip, fill)


def planes(frame):
    return [np.asarray(frame[p]).copy() for p in range(frame.format.num_planes)]


def digest(clip):
    h = hashlib.md5()
    for i in range(clip.num_frames):
        h.update(np.ascontiguousarray(np.asarray(clip.get_frame(i)[0])).tobytes())
    return h.hexdigest()


def available_opts():
    out = [0]
    src = source(vs.GRAY8, frames=1)
    for opt in (1, 2, 3):
        try:
            core.amdct.amDCT(src, opt=opt).get_frame(0)
            out.append(opt)
        except vs.Error:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plugin", nargs="?")
    ap.add_argument("--update", action="store_true")
    a = ap.parse_args()
    if a.plugin:
        core.std.LoadPlugin(a.plugin)

    opts = available_opts()
    print("instruction sets: opt " + ", ".join(map(str, opts)))
    gray = source(vs.GRAY8)

    # Digests, the same for every instruction set and thread count
    for args, expected in CASES:
        name = ", ".join("%s=%s" % kv for kv in args.items()) or "defaults"
        d = digest(core.amdct.amDCT(gray, **args))
        DIGESTS[name] = d
        for opt in opts:
            check(digest(core.amdct.amDCT(gray, opt=opt, **args)) == d, "%s: opt=%d" % (name, opt))
        if "ncpu" not in args:
            check(digest(core.amdct.amDCT(gray, ncpu=4, **args)) == d, "%s: ncpu=4" % name)
        if expected is not None and not a.update:
            check(d == expected, "%s: digest %s" % (name, d))
    if a.update:
        for k, v in DIGESTS.items():
            print('    "%s": "%s",' % (k, v))

    # Formats: luma like Gray, other planes untouched, properties kept
    args = {"quant": 6, "adapt": 8, "quality": 4}
    ref = planes(core.amdct.amDCT(gray, **args).get_frame(1))[0]
    for fmt in (vs.YUV420P8, vs.YUV422P8, vs.YUV444P8, vs.YUV410P8, vs.YUV411P8):
        src = source(fmt)
        src = core.std.SetFrameProps(src, TestProp=7)
        f = core.amdct.amDCT(src, **args).get_frame(1)
        s = src.get_frame(1)
        out, inp = planes(f), planes(s)
        check(np.array_equal(out[0], ref), "%s: luma as Gray" % src.format.name)
        check(all(np.array_equal(out[p], inp[p]) for p in (1, 2)), "%s: chroma untouched" % src.format.name)
        check(f.props.get("TestProp") == 7, "%s: frame properties kept" % src.format.name)

    # High bit depth: the 8-bit result, scaled, for inputs without low bits; changes stay in range otherwise
    out8 = planes(core.amdct.amDCT(gray, **args).get_frame(1))[0].astype(np.int64)
    for fmt, bits in ((vs.GRAY10, 10), (vs.GRAY12, 12), (vs.GRAY16, 16), (vs.YUV420P10, 10)):
        exact = source(fmt, scale=1 << (bits - 8))
        o = planes(core.amdct.amDCT(exact, **args).get_frame(1))[0].astype(np.int64)
        check(np.array_equal(o, out8 << (bits - 8)), "%s: = 8 bit result << %d" % (exact.format.name, bits - 8))
        full = source(fmt)
        f = core.amdct.amDCT(full, **args).get_frame(1)
        o, i = planes(f)[0].astype(np.int64), planes(full.get_frame(1))[0].astype(np.int64)
        check(o.max() < (1 << bits) and o.min() >= 0 and np.abs(o - i).max() > 0,
              "%s: changed, in range" % full.format.name)

    # Sizes: width not a multiple of 16, height + 16 not a multiple of 16, smallest frame
    for w, h in ((328, 248), (16, 16), (24, 40)):
        src = source(vs.GRAY8, w, h)
        d = digest(core.amdct.amDCT(src, quant=6, quality=4))
        check(all(digest(core.amdct.amDCT(src, quant=6, quality=4, opt=o)) == d for o in opts) and
              digest(core.amdct.amDCT(src, quant=6, quality=4, ncpu=3)) == d, "%dx%d: tiers and threads agree" % (w, h))

    # Errors
    def fails(make, what):
        try:
            make().get_frame(0)
            check(False, "error expected: " + what)
        except vs.Error:
            check(True, "error: " + what)

    fails(lambda: core.amdct.amDCT(source(vs.GRAY8, 324, 240)), "width not a multiple of 8")
    fails(lambda: core.amdct.amDCT(source(vs.GRAY8, 8, 8)), "smaller than 16x16")
    fails(lambda: core.amdct.amDCT(core.std.BlankClip(format=vs.GRAYS, width=320, height=240)), "float")
    fails(lambda: core.amdct.amDCT(core.std.BlankClip(format=vs.RGB24, width=320, height=240)), "RGB")
    fails(lambda: core.amdct.amDCT(gray, quant=32), "quant=32")
    fails(lambda: core.amdct.amDCT(gray, sharpWPos=7, sharpTPos=5, sharpWAmt=4), "sharpTPos < sharpWPos")
    fails(lambda: core.amdct.amDCT(gray, opt=4), "opt=4")

    print("%d failure(s)" % len(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
