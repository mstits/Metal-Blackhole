#!/usr/bin/env python3
"""Read and diff the app's bit-exact EXR output.

The app's writer (include/exr_out.h) is nonstandard in ways the EXR spec
will NOT tell you about — do not rewrite this decoder from the spec:

  * ZIP-16 chunks (compression code 3), one chunk per 16 scanlines, each
    chunk payload zlib-compressed;
  * within a chunk, channels are stored CHANNEL-PLANAR per scanline in
    B,G,R order (B plane, then G, then R), half-float little-endian;
  * the byte stream is then even/odd-shuffled: s[2k] is the first half of
    the samples, s[2j+1] the second half;
  * a delta predictor mod 256 runs over the shuffled stream:
        dec[i] = (cumsum(raw)[i] - 128*i) & 0xFF
    (byte 0 carries no offset).

The proven in-suite decoder lives in validate_physics.py::_exr_fate_map;
this module is its general-value port plus a diff CLI for the golden-image
regression harness (scripts/regress.sh):

    python3 tests/exr_read.py show FILE                 -> summary
    python3 tests/exr_read.py diff A B [--tol T]        -> max |A-B|, count of
                                                           differing pixels
                                                           (exit 1 if > tol)

Both files must be same-size RGB HALF ZIP EXRs written by the app.
"""

import struct
import sys
import zlib
from itertools import accumulate


def read_exr(path):
    """Return (width, height, rows) where rows[y][x] = (r, g, b) floats."""
    d = open(path, 'rb').read()
    if d[:4] != b'\x76\x2f\x31\x01':
        raise ValueError(f"{path}: not an EXR (magic {d[:4].hex()})")
    p = 8
    datawin = None
    while d[p:p + 1] != b'\x00':
        e = d.index(b'\x00', p); aname = d[p:e].decode(); p = e + 1
        e = d.index(b'\x00', p); p = e + 1          # attribute type (unused)
        sz = struct.unpack('<i', d[p:p + 4])[0]; p += 4
        val = d[p:p + sz]; p += sz
        if aname == 'dataWindow':
            datawin = struct.unpack('<iiii', val)
    p += 1                                          # header terminator
    if datawin is None:
        raise ValueError(f"{path}: no dataWindow attribute")
    # dataWindow is (xmin, ymin, xmax, ymax) — NOT (x0, x1, y0, y1).
    w = datawin[2] - datawin[0] + 1
    h = datawin[3] - datawin[1] + 1
    nchunk = (h + 15) // 16
    offs = struct.unpack(f'<{nchunk}Q', d[p:p + 8 * nchunk])
    rows = [[None] * w for _ in range(h)]
    for ci in range(nchunk):
        o = int(offs[ci])
        y0, dsz = struct.unpack('<ii', d[o:o + 8])
        raw = zlib.decompress(d[o + 8:o + 8 + dsz])
        nl = min(16, h - y0)
        if len(raw) != w * nl * 3 * 2:
            raise ValueError(f"{path}: chunk {ci} payload {len(raw)} bytes, "
                             f"expected {w * nl * 3 * 2}")
        acc = list(accumulate(raw))
        dec = bytes((a - 128 * i) & 0xFF for i, a in enumerate(acc))
        half_n = len(dec) // 2
        lo = dec[:half_n]
        hi = dec[half_n:]
        # uint16 sample stream: sample k = lo[k] | hi[k]<<8, line-major,
        # within a line [B plane][G plane][R plane].
        samples = [lo[i] | (hi[i] << 8) for i in range(half_n)]
        for ly in range(nl):
            base = ly * 3 * w
            row = [None] * w
            for x in range(w):
                b16 = samples[base + x]
                g16 = samples[base + w + x]
                r16 = samples[base + 2 * w + x]
                row[x] = (
                    _half_to_float(r16),
                    _half_to_float(g16),
                    _half_to_float(b16),
                )
            rows[y0 + ly] = row
    return w, h, rows


def _half_to_float(h16):
    """IEEE 754 binary16 -> float (handles subnormals, inf, nan)."""
    sign = -1.0 if h16 & 0x8000 else 1.0
    exp = (h16 >> 10) & 0x1F
    man = h16 & 0x3FF
    if exp == 0:
        return sign * man * 2.0 ** -24          # subnormal: 2^-14 * man/1024
    if exp == 31:
        return sign * (float('inf') if man == 0 else float('nan'))
    return sign * (1.0 + man / 1024.0) * 2.0 ** (exp - 15)


def diff(path_a, path_b):
    wa, ha, ra = read_exr(path_a)
    wb, hb, rb = read_exr(path_b)
    if (wa, ha) != (wb, hb):
        raise ValueError(f"size mismatch: {wa}x{ha} vs {wb}x{hb}")
    max_d = 0.0
    ndiff = 0
    for y in range(ha):
        for x in range(wa):
            pa, pb = ra[y][x], rb[y][x]
            for k in range(3):
                dd = abs(pa[k] - pb[k])
                if dd > 0.0:
                    ndiff += 1
                    if dd > max_d:
                        max_d = dd
    return max_d, ndiff, wa * ha * 3


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    if argv[1] == 'show' and len(argv) >= 3:
        w, h, rows = read_exr(argv[2])
        vals = [v for row in rows for px in row for v in px]
        peak = max(vals)
        print(f"{argv[2]}: {w}x{h}, peak {peak:.4f}, "
              f"{sum(1 for v in vals if v > 1.0)} samples > 1.0")
        return 0
    if argv[1] == 'diff' and len(argv) >= 4:
        tol = 0.0
        if '--tol' in argv:
            tol = float(argv[argv.index('--tol') + 1])
        max_d, ndiff, total = diff(argv[2], argv[3])
        print(f"diff {argv[2]} vs {argv[3]}: "
              f"max |A-B| = {max_d:.6g}, {ndiff}/{total} samples differ")
        if max_d > tol:
            print(f"FAIL: exceeds tolerance {tol}")
            return 1
        print("OK")
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
