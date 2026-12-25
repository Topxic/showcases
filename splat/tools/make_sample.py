#!/usr/bin/env python3
"""Makes config/sample.spz: a small cherry tree in a glazed pot, as Gaussians placed by hand-written rules.

It stands in until there is a splat made from a real video. Needs numpy. Also a second, independent writer of the
SPZ format (version 3), which keeps the C++ reader honest.
Usage: make_sample.py [out.spz]
"""
import gzip
import pathlib
import struct
import sys

import numpy as np

rng = np.random.default_rng(7)
LIGHT = np.array([0.45, 0.8, 0.4]) / np.linalg.norm([0.45, 0.8, 0.4])
parts = []


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def frame(normal):
    """Rotation matrices whose third column is `normal`, turned at random about it."""
    helper = np.where(np.abs(normal[:, 1:2]) < 0.9, [[0.0, 1, 0]], [[1.0, 0, 0]])
    a = unit(np.cross(helper, normal))
    b = np.cross(normal, a)
    t = rng.random(len(normal))[:, None] * 2 * np.pi
    return np.stack([a * np.cos(t) + b * np.sin(t), b * np.cos(t) - a * np.sin(t), normal], -1)


def add(position, axes, size, color, opacity, normal=None, gloss=0.0):
    """`gloss`: how much brighter a surface is when seen from where it mirrors the light."""
    n = len(position)
    sh = np.zeros((n, 3))
    if gloss:
        mirrored = unit(2 * (normal @ LIGHT)[:, None] * normal - LIGHT)
        # Degree 1 of a lobe around the direction from which the mirrored light is seen, camera to surface.
        toward = -mirrored * gloss
        sh = np.stack([-toward[:, 1], toward[:, 2], -toward[:, 0]], -1)
    parts.append((position, axes, np.broadcast_to(size, (n, 3)), np.clip(color, 0, 1),
                  np.broadcast_to(opacity, n), sh))


def shade(normal, ambient=0.45):
    return (ambient + (1 - ambient) * np.clip(normal @ LIGHT, 0, 1))[:, None]


def noise(p, scale):
    """Smooth, cheap and good enough for stains."""
    q = p * scale
    return (np.sin(q[:, 0] * 1.7 + 2 * np.sin(q[:, 2])) * np.sin(q[:, 1] * 1.3 + q[:, 0])
            * np.sin(q[:, 2] * 1.9 + 1.5 * np.sin(q[:, 1])))


def table():
    n = 26000
    r, a = 1.9 * np.sqrt(rng.random(n)), rng.random(n) * 2 * np.pi
    p = np.stack([r * np.cos(a), np.full(n, -0.62), r * np.sin(a)], -1)
    normal = np.tile([0.0, 1, 0], (n, 1))
    plank = np.floor(p[:, 0] / 0.38)
    grain = 0.5 + 0.5 * np.sin(p[:, 0] * 60 + 3 * np.sin(p[:, 2] * 2.2 + plank * 5))
    color = np.array([0.42, 0.27, 0.17]) * (0.8 + 0.25 * grain + 0.12 * np.sin(plank * 12.9))[:, None]
    color *= np.where(np.abs(p[:, 0] / 0.38 - np.round(p[:, 0] / 0.38)) < 0.02, 0.45, 1)[:, None]
    shadow = np.exp(-((p[:, 0] + 0.25) ** 2 + (p[:, 2] + 0.22) ** 2) / 0.45)
    color *= (1 - 0.6 * shadow)[:, None]
    axes = np.tile(np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float).T, (n, 1, 1))
    axes = np.stack([np.tile([0.0, 0, 1], (n, 1)), np.tile([1.0, 0, 0], (n, 1)), normal], -1)
    fade = np.clip((1.9 - r) / 0.25, 0.05, 1)
    add(p, axes, [0.024, 0.010, 0.002], color, 0.9 * fade, normal, 0.05)


def pot():
    n = 22000
    # Radius and height along the outline, from the foot over the rim to the inside.
    outline = np.array([[0.30, -0.62], [0.33, -0.60], [0.45, -0.42], [0.50, -0.22], [0.47, -0.08], [0.53, -0.05],
                        [0.53, 0.0], [0.45, 0.0], [0.43, -0.09]])
    steps = np.linalg.norm(np.diff(outline, axis=0), axis=1)
    along = np.sort(rng.random(n)) * steps.sum()
    i = np.clip(np.searchsorted(np.cumsum(steps), along), 0, len(steps) - 1)
    t = ((along - np.concatenate([[0], np.cumsum(steps)])[i]) / steps[i])[:, None]
    ry = outline[i] * (1 - t) + outline[i + 1] * t
    d = outline[i + 1] - outline[i]
    a = rng.random(n) * 2 * np.pi
    out = unit(np.stack([d[:, 1], -d[:, 0]], -1))
    p = np.stack([ry[:, 0] * np.cos(a), ry[:, 1], ry[:, 0] * np.sin(a)], -1)
    normal = np.stack([out[:, 0] * np.cos(a), out[:, 1], out[:, 0] * np.sin(a)], -1)
    glaze = np.clip((ry[:, 1] + 0.36 + 0.05 * np.sin(5 * a) + 0.03 * np.sin(13 * a)) * 14, 0, 1)[:, None]
    color = glaze * [0.10, 0.36, 0.42] + (1 - glaze) * [0.55, 0.36, 0.25]
    color = color * (1 + 0.15 * noise(p, 14))[:, None] * shade(normal)
    add(p, frame(normal), [0.013, 0.013, 0.002], color, 0.95, normal, 0.22)


def soil():
    n = 9000
    r, a = 0.44 * np.sqrt(rng.random(n)), rng.random(n) * 2 * np.pi
    p = np.stack([r * np.cos(a), -0.07 + 0.05 * np.cos(r * 3.4) + 0.012 * rng.standard_normal(n), r * np.sin(a)], -1)
    normal = unit(rng.standard_normal((n, 3)) * 0.5 + [0, 1, 0])
    moss = (noise(p, 9) > -0.12)[:, None]
    color = np.where(moss, [0.28, 0.42, 0.13], [0.20, 0.14, 0.09]) * rng.uniform(0.6, 1.25, (n, 1)) * shade(normal)
    add(p, frame(normal), [0.012, 0.008, 0.005], color, 0.85)


tips = []


def branch(start, direction, length, radius, depth):
    steps = max(4, int(length / 0.03))
    points = [start]
    for _ in range(steps):
        # Wander, and lean towards the light.
        direction = unit(direction + rng.normal(0, 0.13, 3) + [0, 0.035, 0])
        points.append(points[-1] + direction * length / steps)
    points = np.array(points)
    count = int(2600 * length * (radius / 0.05) ** 0.6) + 40
    s = rng.random(count) * steps
    i = np.minimum(s.astype(int), steps - 1)
    f = (s - i)[:, None]
    middle = points[i] * (1 - f) + points[i + 1] * f
    along = unit(points[i + 1] - points[i])
    side = frame(along)[:, :, 0]
    width = radius * (1 - 0.45 * s / steps)
    bark = 0.72 + 0.28 * np.sin(s * 5 + 7 * side[:, 0]) + 0.15 * rng.standard_normal(count)
    color = np.array([0.33, 0.23, 0.18]) * bark[:, None] * shade(side)
    axes = np.stack([along, np.cross(side, along), side], -1)
    size = np.stack([np.full(count, 0.016), np.maximum(0.3 * width, 0.003), np.full(count, 0.003)], -1)
    add(middle + side * width[:, None], axes, size, color, 0.95)
    if depth == 0:
        tips.extend(points[1:])
        return
    if depth <= 1:
        tips.extend(points[steps // 2:])
    for k in range(3 if depth > 1 else 4):
        at = points[int(steps * (0.5 + 0.5 * (k + 1) / 4))] if k else points[-1]
        spread = 0.75 if k else 0.3
        branch(at, unit(direction + rng.normal(0, spread, 3) + [0, 0.1, 0]), length * rng.uniform(0.55, 0.8),
               radius * 0.55, depth - 1)


def blossoms():
    centers = np.array(tips)
    centers = centers[rng.integers(len(centers), size=21000)] + rng.normal(0, 0.06, (21000, 3))
    middle = centers.mean(0)
    facing = unit(unit(centers - middle) + rng.normal(0, 0.6, (len(centers), 3)))
    turn = frame(facing)
    size = rng.uniform(0.013, 0.021, len(centers))
    tint = rng.random((len(centers), 1))
    inside = np.clip(np.linalg.norm(centers - middle, axis=1) / 0.55, 0.55, 1.1)[:, None]
    for k in range(5):
        a = 2 * np.pi * k / 5
        out = turn[:, :, 0] * np.cos(a) + turn[:, :, 1] * np.sin(a)
        normal = unit(facing - 0.45 * out)
        axes = np.stack([unit(np.cross(normal, np.cross(out, normal))), unit(np.cross(normal, out)), normal], -1)
        color = (tint * [0.98, 0.72, 0.80] + (1 - tint) * [1.0, 0.90, 0.93]) * shade(normal, 0.62) * inside
        add(centers + out * size[:, None], axes, np.stack([size * 0.55, size * 0.42, size * 0.07], -1), color, 0.9)
    add(centers + facing * 0.003, turn, [0.0035, 0.0035, 0.0025], np.tile([0.90, 0.62, 0.25], (len(centers), 1)), 0.9)


def fallen():
    n = 420
    r, a = 0.55 + 0.9 * rng.random(n) ** 1.5, rng.random(n) * 2 * np.pi
    p = np.stack([r * np.cos(a), np.full(n, -0.612), r * np.sin(a)], -1)
    normal = unit(rng.normal(0, 0.2, (n, 3)) + [0, 1, 0])
    add(p, frame(normal), [0.012, 0.008, 0.0015], np.array([[0.97, 0.78, 0.84]]) * shade(normal, 0.6), 0.92)


def quaternions(m):
    """x y z w of rotation matrices, by the largest of the four."""
    d = np.stack([m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], -1)
    squares = np.stack([1 + d[:, 0] - d[:, 1] - d[:, 2], 1 - d[:, 0] + d[:, 1] - d[:, 2],
                        1 - d[:, 0] - d[:, 1] + d[:, 2], 1 + d.sum(1)], -1)
    x, y, z = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    xy, xz, yz = m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1]
    rows = np.stack([np.stack([squares[:, 0], xy, xz, x], -1), np.stack([xy, squares[:, 1], yz, y], -1),
                     np.stack([xz, yz, squares[:, 2], z], -1), np.stack([x, y, z, squares[:, 3]], -1)], 1)
    return unit(rows[np.arange(len(m)), squares.argmax(1)])


def write_spz(path, position, axes, size, color, opacity, sh):
    n, fraction = len(position), 14
    fixed = np.round(position * (1 << fraction)).astype(np.int32)
    q = quaternions(axes)
    largest = np.abs(q).argmax(1)
    q *= np.where(q[np.arange(n), largest] < 0, -1, 1)[:, None]
    bits = largest.astype(np.uint32)
    for k in range(4):
        value = np.minimum(511 * np.abs(q[:, k]) * np.sqrt(2) + 0.5, 511).astype(np.uint32)
        bits = np.where(largest == k, bits, (bits << np.uint32(10)) | ((q[:, k] < 0).astype(np.uint32) << np.uint32(9)) | value)
    byte = lambda v: np.clip(np.round(v), 0, 255).astype(np.uint8)
    body = b"".join([
        struct.pack("<IIIBBBB", 0x5053474E, 3, n, 1, fraction, 0, 0),
        fixed.astype("<i4").view(np.uint8).reshape(n, 3, 4)[:, :, :3].tobytes(),
        byte(opacity * 255).tobytes(),
        byte(((color - 0.5) / 0.28209479177387814 * 0.15 + 0.5) * 255).tobytes(),
        byte((np.log(size) + 10) * 16).tobytes(),
        bits.astype("<u4").tobytes(),
        np.repeat(np.clip((np.round(sh * 128) + 128 + 4) // 8 * 8, 0, 255).astype(np.uint8)[:, :, None], 3, 2).tobytes(),
    ])
    pathlib.Path(path).write_bytes(gzip.compress(body, 9, mtime=0))


def main():
    table(), pot(), soil()
    branch(np.array([0.02, -0.06, 0.0]), unit(np.array([0.25, 1, 0.1])), 0.62, 0.062, 3)
    blossoms(), fallen()
    columns = [np.concatenate(c) for c in zip(*parts)]
    # Along a space-filling curve: neighbours have similar bytes, so the file gets smaller.
    cell = ((columns[0] - columns[0].min(0)) / np.ptp(columns[0], axis=0).max() * 1023).astype(np.uint64)
    code = np.zeros(len(cell), np.uint64)
    for b in range(10):
        for k in range(3):
            code |= ((cell[:, k] >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + k)
    order = np.argsort(code, kind="stable")
    out = sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parent.parent / "config" / "sample.spz"
    write_spz(out, *[c[order] for c in columns])
    print(f"{len(order)} Gaussians, {pathlib.Path(out).stat().st_size / 1e6:.2f} MB")


main()
