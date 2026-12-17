"""Measured contention sensitivity. Only replace execution after plans are committed."""

from math import isclose

from copace import require

from .loader import readers


def interpolate(points, b):
    for (x, y), (right, z) in zip(points, points[1:]):
        if x <= b <= right:
            return y + (z - y) * (b - x) / (right - x)
    raise ValueError("Share outside response domain")


def actual(curve, clock, ratio, choice, alloc):
    if not choice.pipe:
        return choice
    pipe = choice.pipe
    hosts = len(alloc)
    width = alloc[0][1]
    counts, div = readers("ends", choice.ap, hosts, width)
    one, two = clock[pipe]
    pts = curve[pipe] + ([[2, two]] if two is not None else [])
    measured = []
    expected = []
    for cnt, (_, w, c, _) in zip(counts, sorted(alloc), strict=True):
        require(w == width, "nonuniform layout")
        if not cnt:
            continue
        b = min(c * ratio, cnt, 1 if two is None else 2)
        original = b * one if b <= 1 else one + (two - one) * (b - 1)
        expected.append(original * div / cnt)
        measured.append(interpolate(pts, b) * div / cnt)
    require(isclose(min(expected), choice.limit, rel_tol=1e-9), "Different reader rule")
    cap = min(measured)
    return choice._replace(speed=min(choice.gpu * choice.fraction, cap), limit=cap)
