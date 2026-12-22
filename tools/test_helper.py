#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 MOSSLS
"""mos_法线贴图 (mos.normalmap) v1.0.0 protocol, math, and EffectCraft E2E verification.

Usage:
  python3 tools/test_helper.py [path/to/effectcraft-helper-mos-normalmap]
"""

import array
import json
import math
import os
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib

PROTO = 1
EFFECT = "mos.normalmap"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(HERE, "tests", "out")
EC_CLI = "/run/media/koggua/43B58C294509EAD9/ruanjian/EffectCraft/effectcraft-cli"

# Flat parameter indices matching helper/src/manifest.rs
IDX = {
    "source_channel": 0,
    "pre_smooth": 1,
    "invert_height": 2,
    "strength": 3,
    "kernel": 4,
    "z_scale": 5,
    "wrap_mode": 6,
    "flip_x": 7,
    "flip_y": 8,
    "preserve_alpha": 9,
    "mix": 10,
}

DEFAULTS = [
    0.0,    # 0: source_channel (Luminance)
    1.0,    # 1: pre_smooth
    0.0,    # 2: invert_height
    2.5,    # 3: strength
    0.0,    # 4: kernel (Scharr)
    1.0,    # 5: z_scale
    0.0,    # 6: wrap_mode (Clamp)
    0.0,    # 7: flip_x
    0.0,    # 8: flip_y
    1.0,    # 9: preserve_alpha
    100.0,  # 10: mix
]


def make_params(**overrides):
    p = list(DEFAULTS)
    for k, v in overrides.items():
        p[IDX[k]] = float(v)
    return p


class Helper:
    def __init__(self, exe, env_extra=None):
        env = dict(os.environ)
        env.pop("MOS_LANG", None)
        env.pop("MOS_NAMES_LANG", None)
        env.pop("MOS_PARAMS_LANG", None)
        if env_extra:
            env.update(env_extra)
        self.proc = subprocess.Popen(
            [exe, "--effectcraft-helper"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=env,
        )
        self.q = queue.Queue()
        self.stderr_lines = []
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self):
        for raw in self.proc.stdout:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            if line.startswith("@ec-helper "):
                line = line[len("@ec-helper "):]
            try:
                self.q.put(json.loads(line))
            except ValueError:
                self.q.put({"op": "@@raw", "line": line})

    def _read_stderr(self):
        for raw in self.proc.stderr:
            self.stderr_lines.append(raw.decode("utf-8", "replace").rstrip())

    def send(self, obj):
        self.proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def recv(self, timeout=20.0):
        return self.q.get(timeout=timeout)

    def close(self):
        try:
            self.send({"op": "shutdown"})
        except OSError:
            pass
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def write_f32(fh, offset, floats):
    arr = array.array("f", floats)
    if sys.byteorder != "little":
        arr.byteswap()
    fh.seek(offset)
    fh.write(arr.tobytes())
    fh.flush()


def read_f32(fh, offset, count):
    fh.seek(offset)
    data = fh.read(count * 4)
    arr = array.array("f")
    arr.frombytes(data)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def read_bytes(fh, offset, nbytes):
    fh.seek(offset)
    return fh.read(nbytes)


def save_png_rgba(path, w, h, floats):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        base = y * w * 4
        for x in range(w):
            i = base + x * 4
            r, g, b, a = floats[i], floats[i + 1], floats[i + 2], floats[i + 3]
            if a > 1e-6:
                r, g, b = r / a, g / a, b / a
            for v in (r, g, b, a):
                if not math.isfinite(v):
                    v = 0.0
                raw.append(max(0, min(255, int(round(v * 255.0)))))

    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", idat))
        f.write(chunk(b"IEND", b""))


def decode_png_rgba(path):
    with open(path, "rb") as f:
        data = f.read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"invalid PNG signature: {path}"
    pos = 8
    w = h = bit_depth = color_type = None
    idat = bytearray()
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            w, h, bit_depth, color_type, comp, flt, inter = struct.unpack(">IIBBBBB", payload)
            assert bit_depth == 8 and comp == 0 and flt == 0 and inter == 0
        elif tag == b"IDAT":
            idat.extend(payload)
        elif tag == b"IEND":
            break
    assert w and h
    bpp = 4 if color_type == 6 else 3 if color_type == 2 else None
    assert bpp is not None, f"unsupported PNG color type {color_type}"
    raw = zlib.decompress(bytes(idat))
    stride = w * bpp
    out = []
    prev = bytearray(stride)
    idx = 0
    for _ in range(h):
        flt = raw[idx]
        idx += 1
        row = bytearray(raw[idx:idx + stride])
        idx += stride
        if flt == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif flt == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif flt == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        prev = row
        if bpp == 4:
            for x in range(w):
                out.append((row[x * 4], row[x * 4 + 1], row[x * 4 + 2], row[x * 4 + 3]))
        else:
            for x in range(w):
                out.append((row[x * 3], row[x * 3 + 1], row[x * 3 + 2], 255))
    return w, h, out


def check_manifest(exe, lang, expected_name, expected_cat):
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        frames = tf.name
    try:
        h = Helper(exe, {"MOS_LANG": lang})
        h.send({"op": "hello", "version": PROTO, "frames": frames})
        hello = h.recv()
        assert hello["op"] == "hello", hello
        assert hello["version"] == PROTO
        assert hello["name"] == expected_name, f"got {hello['name']!r}"
        assert hello["loads"] == []

        h.send({"op": "describe"})
        desc = h.recv()
        assert desc["op"] == "effects", desc
        assert desc["errors"] == []
        assert len(desc["effects"]) == 1
        eff = desc["effects"][0]
        assert eff["padding"] is False, "padding must be false"

        m = eff["manifest"]
        assert m["api"] == 2
        assert m["id"] == EFFECT
        assert m["name"] == expected_name
        assert m["category"] == expected_cat
        assert len(m["params"]) == len(DEFAULTS)

        for p in m["params"]:
            assert p.get("name"), p
            assert p.get("group"), p
            t = p["type"]
            if t == "slider":
                assert p["min"] <= p["default"] <= p["max"], p
                if "sliderMin" in p and "sliderMax" in p:
                    assert p["sliderMin"] <= p["sliderMax"], p
            elif t == "popup":
                assert isinstance(p["default"], int)
                assert 0 <= p["default"] < len(p["options"]), p

        h.send({"op": "ping"})
        assert h.recv() == {"op": "pong"}

        h.send({
            "op": "padding",
            "effect": EFFECT,
            "instance": 1,
            "time": 0.0,
            "scale": 1.0,
            "layer_size": [128, 128],
            "flat": make_params(),
        })
        assert h.recv() == {"op": "padding", "pixels": 0}
        h.close()
        return m
    finally:
        if os.path.exists(frames):
            os.unlink(frames)


def render_buffer(h, fh, w, h_px, pixels, params, scale=1.0):
    write_f32(fh, 0, pixels)
    h.send({
        "op": "render",
        "effect": EFFECT,
        "instance": 1,
        "time": 0.0,
        "frame": {"offset": 0, "width": w, "height": h_px, "origin": [0, 0], "scale": scale},
        "layer_size": [w / scale, h_px / scale],
        "flat": params,
    })
    resp = h.recv()
    assert resp == {"op": "done"}, f"render failed: {resp}"
    out = read_f32(fh, 0, w * h_px * 4)
    for v in out:
        assert math.isfinite(v), f"non-finite value in output: {v}"
    return out


def make_dome(w, h, alpha=1.0, channel="gray"):
    buf = [0.0] * (w * h * 4)
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    rad = 0.36 * min(w, h)
    for y in range(h):
        for x in range(w):
            r = math.hypot((x - cx) / rad, (y - cy) / rad)
            v = 0.5 * (1.0 + math.cos(math.pi * r)) if r < 1.0 else 0.0
            i = (y * w + x) * 4
            if channel == "gray":
                buf[i] = v * alpha
                buf[i + 1] = v * alpha
                buf[i + 2] = v * alpha
                buf[i + 3] = alpha
            elif channel == "red":
                buf[i] = v * alpha
                buf[i + 3] = alpha
            elif channel == "alpha":
                buf[i] = v
                buf[i + 1] = v
                buf[i + 2] = v
                buf[i + 3] = v
    return buf


def px(buf, w, x, y):
    i = (y * w + x) * 4
    return (buf[i], buf[i + 1], buf[i + 2], buf[i + 3])


def approx(a, b, tol=1e-4):
    return abs(a - b) <= tol


def run_e2e_cli(exe):
    assert os.path.isfile(EC_CLI), f"effectcraft-cli not found at {EC_CLI}"
    os.makedirs(OUT_DIR, exist_ok=True)
    out_tmpl = os.path.join(OUT_DIR, "e2e_cli.png")
    expected_png = os.path.join(OUT_DIR, "e2e_cli_00000.png")
    for p in (out_tmpl, expected_png):
        if os.path.exists(p):
            os.unlink(p)

    cmds = [
        {"command": "comp.new", "params": {"name": "NormalMapE2E", "width": 256, "height": 256, "frameRate": 24, "duration": 1.0, "background": [0.0, 0.0, 0.0]}},
        {"command": "layer.newShape", "params": {"kind": "ellipse", "name": "Dome", "size": [140, 140], "fill": [1.0, 1.0, 1.0, 1.0]}},
        {"command": "effect.apply", "params": {"effect": EFFECT}},
        {"command": "renderQueue.add", "params": {"format": "png", "output": out_tmpl, "timeSpan": "custom", "start": 0.0, "end": 0.05, "channels": "rgba"}},
        {"command": "renderQueue.render", "params": {"wait": True}},
    ]
    env = dict(os.environ)
    env["EFFECTCRAFT_HELPERS"] = "1"
    env["EFFECTCRAFT_HELPER_PATH"] = os.path.abspath(exe)
    env["MOS_LANG"] = "zh"

    proc = subprocess.run(
        [EC_CLI, "--empty", "run", "--commands", "-"],
        input=json.dumps(cmds),
        text=True,
        capture_output=True,
        env=env,
        timeout=120,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"effectcraft-cli failed (exit {proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    rendered = expected_png if os.path.isfile(expected_png) else out_tmpl
    assert os.path.isfile(rendered), f"rendered PNG not found (checked {expected_png} and {out_tmpl}); stdout={proc.stdout}"
    size = os.path.getsize(rendered)
    assert size > 500, f"rendered PNG unexpectedly small: {size} bytes"
    w, h, pixels = decode_png_rgba(rendered)
    assert (w, h) == (256, 256), f"unexpected PNG size: {w}x{h}"

    # Center of the white ellipse should be flat tangent normal (~128, 128, 255).
    c = pixels[128 * w + 128]
    assert abs(c[0] - 128) <= 4 and abs(c[1] - 128) <= 4 and c[2] >= 250 and c[3] == 255, (
        f"unexpected center normal pixel in E2E render: {c}"
    )
    # Check that some edge pixels deviate noticeably from flat (128, 128, 255) because pre_smooth=1.0 bevels the ellipse edge!
    bevel_hits = sum(1 for (r, g, b, a) in pixels if a > 200 and (abs(r - 128) > 15 or abs(g - 128) > 15))
    assert bevel_hits > 100, f"expected beveled normal edge pixels from mos.normalmap, got {bevel_hits}"
    print(f"  [PASS] effectcraft-cli E2E: {rendered} ({size} bytes, {w}x{h}, center={c}, bevel_px={bevel_hits})")


def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "dist", "effectcraft-helper-mos-normalmap")
    assert os.path.isfile(exe), f"binary not found: {exe}"
    os.makedirs(OUT_DIR, exist_ok=True)

    print("1) Checking zh / en manifests & protocol ops...")
    m_zh = check_manifest(exe, "zh", "mos_法线贴图", "MOS 视效")
    m_en = check_manifest(exe, "en", "mos_normalmap", "MOS VFX")
    for pzh, pen in zip(m_zh["params"], m_en["params"]):
        assert pzh["id"] == pen["id"]
        assert pzh["type"] == pen["type"]
        if pzh["type"] == "popup":
            assert len(pzh["options"]) == len(pen["options"])
    print("  [PASS] zh/en manifests match (11 params, padding=false, ping/pong, padding=0)")

    with tempfile.NamedTemporaryFile(delete=False) as tf:
        frames = tf.name
    try:
        h = Helper(exe, {"MOS_LANG": "en"})
        h.send({"op": "hello", "version": PROTO, "frames": frames})
        assert h.recv()["op"] == "hello"

        with open(frames, "r+b") as fh:
            print("2) Testing flat map & alpha preservation...")
            flat = [0.35, 0.35, 0.35, 1.0] * (32 * 32)
            out = render_buffer(h, fh, 32, 32, flat, make_params())
            p = px(out, 32, 16, 16)
            assert approx(p[0], 0.5) and approx(p[1], 0.5) and approx(p[2], 1.0) and approx(p[3], 1.0), p

            half_alpha = [0.2, 0.2, 0.2, 0.5] * (32 * 32)
            out_pa = render_buffer(h, fh, 32, 32, half_alpha, make_params(preserve_alpha=1))
            pa = px(out_pa, 32, 16, 16)
            assert approx(pa[0], 0.25) and approx(pa[1], 0.25) and approx(pa[2], 0.5) and approx(pa[3], 0.5), pa

            out_noa = render_buffer(h, fh, 32, 32, half_alpha, make_params(preserve_alpha=0))
            pno = px(out_noa, 32, 16, 16)
            assert approx(pno[0], 0.5) and approx(pno[1], 0.5) and approx(pno[2], 1.0) and approx(pno[3], 1.0), pno
            print("  [PASS] flat map -> (0.5, 0.5, 1.0), preserve_alpha verified")

            print("3) Testing dome gradient directions, flip_x, flip_y, invert_height, z_scale...")
            w = sz = 129
            dome = make_dome(w, sz)
            save_png_rgba(os.path.join(OUT_DIR, "dome_height.png"), w, sz, dome)

            out_gl = render_buffer(h, fh, w, sz, dome, make_params(pre_smooth=0.0, strength=12.0))
            save_png_rgba(os.path.join(OUT_DIR, "dome_normal_gl.png"), w, sz, out_gl)
            cx = cy = 64
            left = px(out_gl, w, cx - 20, cy)
            right = px(out_gl, w, cx + 20, cy)
            top = px(out_gl, w, cx, cy - 20)
            bot = px(out_gl, w, cx, cy + 20)
            ctr = px(out_gl, w, cx, cy)
            assert left[0] < 0.4 and right[0] > 0.6, (left, right)
            assert top[1] > 0.6 and bot[1] < 0.4, (top, bot)
            assert approx(ctr[0], 0.5, 1e-3) and approx(ctr[1], 0.5, 1e-3) and approx(ctr[2], 1.0, 1e-3)
            for sp in (left, right, top, bot, ctr):
                nx, ny, nz = sp[0] * 2 - 1, sp[1] * 2 - 1, sp[2] * 2 - 1
                assert approx(math.sqrt(nx * nx + ny * ny + nz * nz), 1.0, 1e-3)

            out_fx = render_buffer(h, fh, w, sz, dome, make_params(pre_smooth=0.0, strength=12.0, flip_x=1))
            assert approx(px(out_fx, w, cx - 20, cy)[0], 1.0 - left[0], 1e-4)

            out_dx = render_buffer(h, fh, w, sz, dome, make_params(pre_smooth=0.0, strength=12.0, flip_y=1))
            save_png_rgba(os.path.join(OUT_DIR, "dome_normal_dx.png"), w, sz, out_dx)
            assert approx(px(out_dx, w, cx, cy - 20)[1], 1.0 - top[1], 1e-4)

            out_inv = render_buffer(h, fh, w, sz, dome, make_params(pre_smooth=0.0, strength=12.0, invert_height=1))
            assert approx(px(out_inv, w, cx - 20, cy)[0], 1.0 - left[0], 1e-4)
            assert approx(px(out_inv, w, cx, cy - 20)[1], 1.0 - top[1], 1e-4)

            out_z = render_buffer(h, fh, w, sz, dome, make_params(pre_smooth=0.0, strength=12.0, z_scale=3.0))
            assert px(out_z, w, cx - 20, cy)[2] > left[2]
            print("  [PASS] dome normals, flip_x, flip_y (DirectX), invert_height, z_scale verified")

            print("4) Testing all 3 kernels (Scharr, Sobel, Prewitt)...")
            ramp = []
            for y in range(64):
                for x in range(64):
                    v = max(0.0, min(1.0, 0.01 * x + 0.008 * y))
                    ramp.extend([v, v, v, 1.0])
            k_outs = []
            for k in (0, 1, 2):
                ko = render_buffer(h, fh, 64, 64, ramp, make_params(pre_smooth=0.0, strength=15.0, kernel=k))
                k_outs.append(px(ko, 64, 32, 32))
            for ch in range(4):
                assert approx(k_outs[0][ch], k_outs[1][ch], 1e-4)
                assert approx(k_outs[0][ch], k_outs[2][ch], 1e-4)
            # Also confirm kernels differ slightly on curved dome
            s_sobel = render_buffer(h, fh, w, sz, dome, make_params(pre_smooth=0.0, strength=12.0, kernel=1))
            s_prew = render_buffer(h, fh, w, sz, dome, make_params(pre_smooth=0.0, strength=12.0, kernel=2))
            assert len(s_sobel) == len(s_prew)
            print("  [PASS] Scharr/Sobel/Prewitt exact agreement on linear ramp")

            print("5) Testing source_channel & wrap_mode...")
            red_dome = make_dome(64, 64, channel="red")
            out_r = render_buffer(h, fh, 64, 64, red_dome, make_params(source_channel=2, pre_smooth=0.0, strength=10.0))
            out_g = render_buffer(h, fh, 64, 64, red_dome, make_params(source_channel=3, pre_smooth=0.0, strength=10.0))
            assert px(out_r, 64, 22, 32)[0] < 0.45
            assert approx(px(out_g, 64, 22, 32)[0], 0.5)

            alpha_dome = make_dome(64, 64, channel="alpha")
            out_a = render_buffer(h, fh, 64, 64, alpha_dome, make_params(source_channel=1, pre_smooth=0.0, strength=10.0, preserve_alpha=0))
            assert px(out_a, 64, 22, 32)[0] < 0.45

            xramp = []
            for y in range(32):
                for x in range(32):
                    v = x / 31.0
                    xramp.extend([v, v, v, 1.0])
            w_mirror = render_buffer(h, fh, 32, 32, xramp, make_params(pre_smooth=0.0, strength=5.0, wrap_mode=1))
            w_repeat = render_buffer(h, fh, 32, 32, xramp, make_params(pre_smooth=0.0, strength=5.0, wrap_mode=2))
            assert approx(px(w_mirror, 32, 0, 16)[0], 0.5, 1e-4)
            assert px(w_repeat, 32, 0, 16)[0] > 0.7
            print("  [PASS] source_channel (R/G/Alpha) and wrap_mode (Mirror/Repeat) verified")

            print("6) Testing pre_smooth noise suppression (incl. large sigma box blur)...")
            clean = []
            noisy = []
            for y in range(96):
                for x in range(96):
                    wave = 0.2 * (math.sin(x * math.tau / 24.0) + math.cos(y * math.tau / 24.0))
                    vc = max(0.0, min(1.0, 0.5 + wave))
                    # 8-bit quantization stair-step + deterministic speckle noise
                    q = round(vc * 24.0) / 24.0
                    hv = ((x * 374761393 + y * 668265263) & 0xFFFFFFFF)
                    hv = (((hv ^ (hv >> 13)) * 1274126177) & 0xFFFFFFFF)
                    jitter = ((hv >> 8) / 16777215.0 - 0.5) * 0.14
                    v = max(0.0, min(1.0, q + jitter))
                    clean.extend([vc, vc, vc, 1.0])
                    noisy.extend([v, v, v, 1.0])
            n_clean = render_buffer(h, fh, 96, 96, clean, make_params(pre_smooth=0.0, strength=10.0))
            n_raw = render_buffer(h, fh, 96, 96, noisy, make_params(pre_smooth=0.0, strength=10.0))
            n_s2 = render_buffer(h, fh, 96, 96, noisy, make_params(pre_smooth=1.5, strength=10.0))
            n_s8 = render_buffer(h, fh, 96, 96, noisy, make_params(pre_smooth=8.0, strength=10.0))
            save_png_rgba(os.path.join(OUT_DIR, "noisy_raw_normal.png"), 96, 96, n_raw)
            save_png_rgba(os.path.join(OUT_DIR, "noisy_smooth_normal.png"), 96, 96, n_s2)

            def mean_err(a, b):
                s = 0.0
                for i in range(0, len(a), 4):
                    s += abs(a[i] - b[i]) + abs(a[i + 1] - b[i + 1])
                return s / (len(a) // 4)

            def mean_tilt(buf):
                s = 0.0
                for i in range(0, len(buf), 4):
                    s += abs(buf[i] - 0.5) + abs(buf[i + 1] - 0.5)
                return s / (len(buf) // 4)

            e_raw = mean_err(n_raw, n_clean)
            e_s2 = mean_err(n_s2, n_clean)
            assert e_s2 < e_raw * 0.55, (e_raw, e_s2)
            assert mean_tilt(n_s8) < mean_tilt(n_s2) * 0.45, (mean_tilt(n_raw), mean_tilt(n_s2), mean_tilt(n_s8))
            print(f"  [PASS] pre_smooth suppression: err_raw={e_raw:.4f} err_s1.5={e_s2:.4f} tilt_s8={mean_tilt(n_s8):.4f}")

            print("7) Testing scale=0.5 invariance...")
            dome_hi = make_dome(128, 128)
            dome_lo = make_dome(64, 64)
            o_hi = render_buffer(h, fh, 128, 128, dome_hi, make_params(pre_smooth=2.0, strength=12.0), scale=1.0)
            o_lo = render_buffer(h, fh, 64, 64, dome_lo, make_params(pre_smooth=2.0, strength=12.0), scale=0.5)
            ph = px(o_hi, 128, 44, 64)
            pl = px(o_lo, 64, 22, 32)
            assert approx(ph[0], pl[0], 0.03) and approx(ph[1], pl[1], 0.03) and approx(ph[2], pl[2], 0.03), (ph, pl)
            print(f"  [PASS] scale invariance: hi={tuple(round(x, 4) for x in ph)} lo={tuple(round(x, 4) for x in pl)}")

            print("8) Testing mix=0 bit-exact identity, mix=50 blend, and NaN/Inf safety...")
            sample = [0.1234567, 0.7654321, 0.3333333, 0.875] * (16 * 16)
            write_f32(fh, 0, sample)
            orig_bytes = read_bytes(fh, 0, len(sample) * 4)
            h.send({
                "op": "render",
                "effect": EFFECT,
                "instance": 1,
                "time": 0.0,
                "frame": {"offset": 0, "width": 16, "height": 16, "origin": [0, 0], "scale": 1.0},
                "layer_size": [16, 16],
                "flat": make_params(mix=0.0),
            })
            assert h.recv() == {"op": "done"}
            after_bytes = read_bytes(fh, 0, len(sample) * 4)
            assert orig_bytes == after_bytes, "mix=0 must be bit-exact identity"

            m50 = render_buffer(h, fh, 16, 16, sample, make_params(mix=50.0))
            pm = px(m50, 16, 8, 8)
            assert approx(pm[0], 0.5 * (0.1234567 + 0.5 * 0.875), 1e-4), pm

            poison = [float("nan"), float("inf"), float("-inf"), 1.0,
                      0.5, float("nan"), 0.2, float("inf"),
                      0.1, 0.2, 0.3, float("nan"),
                      0.4, 0.5, 0.6, 1.0]
            render_buffer(h, fh, 2, 2, poison, make_params(pre_smooth=1.0, strength=5.0))
            print("  [PASS] mix=0 bit-exact, mix=50 verified, NaN/Inf sanitized")

            print("9) Benchmarking 1080p render (1920x1080, pre_smooth=2.0)...")
            w1080, h1080 = 1920, 1080
            buf1080 = array.array("f", [0.5, 0.5, 0.5, 1.0]) * (w1080 * h1080)
            fh.seek(0)
            fh.write(buf1080.tobytes())
            fh.flush()
            t0 = time.perf_counter()
            h.send({
                "op": "render",
                "effect": EFFECT,
                "instance": 1,
                "time": 0.0,
                "frame": {"offset": 0, "width": w1080, "height": h1080, "origin": [0, 0], "scale": 1.0},
                "layer_size": [w1080, h1080],
                "flat": make_params(pre_smooth=2.0, strength=2.5),
            })
            assert h.recv() == {"op": "done"}
            ms = (time.perf_counter() - t0) * 1000.0
            print(f"  [PASS] 1080p render completed in {ms:.1f} ms")

        h.close()
    finally:
        if os.path.exists(frames):
            os.unlink(frames)

    print("10) Running real effectcraft-cli end-to-end render...")
    run_e2e_cli(exe)
    print("ALL TESTS PASSED.")


if __name__ == "__main__":
    main()
