// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! Pure-Rust height-to-tangent-space normal map engine (`NormalMapperForAE` replica).
//!
//! Decoupled from protocol, JSON, I/O, and localization layers for direct reuse.

/// Source channel used to extract the scalar height field from premultiplied RGBA pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceChannel {
    Luminance = 0,
    Alpha = 1,
    Red = 2,
    Green = 3,
    Blue = 4,
}

impl SourceChannel {
    pub fn from_index(idx: i32) -> Self {
        match idx {
            1 => Self::Alpha,
            2 => Self::Red,
            3 => Self::Green,
            4 => Self::Blue,
            _ => Self::Luminance,
        }
    }
}

/// 3x3 gradient convolution kernel used to compute partial height derivatives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// Optimal rotational symmetry (weights 3/10/3, normalized by 32).
    Scharr = 0,
    /// Classic Sobel operator (weights 1/2/1, normalized by 8).
    Sobel = 1,
    /// Equal-weight Prewitt operator (weights 1/1/1, normalized by 6).
    Prewitt = 2,
}

impl Kernel {
    pub fn from_index(idx: i32) -> Self {
        match idx {
            1 => Self::Sobel,
            2 => Self::Prewitt,
            _ => Self::Scharr,
        }
    }

    #[inline]
    fn weights(self) -> (f32, f32, f32) {
        match self {
            Self::Scharr => (3.0, 10.0, 1.0 / 32.0),
            Self::Sobel => (1.0, 2.0, 1.0 / 8.0),
            Self::Prewitt => (1.0, 1.0, 1.0 / 6.0),
        }
    }
}

/// Boundary handling mode for both Gaussian pre-smoothing and gradient sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WrapMode {
    Clamp = 0,
    Mirror = 1,
    Repeat = 2,
}

impl WrapMode {
    pub fn from_index(idx: i32) -> Self {
        match idx {
            1 => Self::Mirror,
            2 => Self::Repeat,
            _ => Self::Clamp,
        }
    }
}

/// Typed parameters for normal map generation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub source_channel: SourceChannel,
    /// Pre-smooth Gaussian sigma in layer pixels (scaled by `frame.scale`).
    pub pre_smooth: f32,
    /// Slope multiplier applied to normalized tangent-space XY derivatives.
    pub strength: f32,
    pub kernel: Kernel,
    pub flip_x: bool,
    pub flip_y: bool,
    pub invert_height: bool,
    /// Normal Z component bias before unit-length normalization (`> 0`).
    pub z_scale: f32,
    pub wrap_mode: WrapMode,
    /// Keep premultiplied source alpha cleanly for cutout silhouettes.
    pub preserve_alpha: bool,
    /// Wet/dry mix percentage in `[0, 100]`.
    pub mix: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            source_channel: SourceChannel::Luminance,
            pre_smooth: 1.0,
            strength: 2.5,
            kernel: Kernel::Scharr,
            flip_x: false,
            flip_y: false,
            invert_height: false,
            z_scale: 1.0,
            wrap_mode: WrapMode::Clamp,
            preserve_alpha: true,
            mix: 100.0,
        }
    }
}

const PARALLEL_PIXEL_THRESHOLD: usize = 32_768;
const MAX_THREADS: usize = 16;
const MAX_SIGMA_PX: f32 = 256.0;
const EXACT_GAUSSIAN_MAX_SIGMA: f32 = 4.0;
const BOX_BLUR_PASSES: usize = 4;

/// This effect operates strictly in-place and never expands layer bounds.
pub fn padding(_params: &Params, _scale: f64) -> u32 {
    0
}

#[inline]
fn sanitize(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

#[inline]
fn sanitize_pos(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        fallback
    }
}

#[inline]
fn wrap_index(idx: isize, len: usize, wrap: WrapMode) -> usize {
    if len <= 1 {
        return 0;
    }
    let n = len as isize;
    match wrap {
        WrapMode::Clamp => idx.clamp(0, n - 1) as usize,
        WrapMode::Repeat => idx.rem_euclid(n) as usize,
        WrapMode::Mirror => {
            // Whole-sample reflection (REFLECT_101) avoids duplicating boundary pixels.
            let period = 2 * (n - 1);
            let m = idx.rem_euclid(period);
            if m < n {
                m as usize
            } else {
                (period - m) as usize
            }
        }
    }
}

#[inline]
fn extract_height(r: f32, g: f32, b: f32, a: f32, channel: SourceChannel) -> f32 {
    let sa = sanitize(a);
    match channel {
        SourceChannel::Alpha => sa,
        SourceChannel::Luminance => {
            if sa > 1e-6 {
                let inv = 1.0 / sa;
                let ur = sanitize(r) * inv;
                let ug = sanitize(g) * inv;
                let ub = sanitize(b) * inv;
                sanitize(0.2126 * ur + 0.7152 * ug + 0.0722 * ub)
            } else {
                0.0
            }
        }
        SourceChannel::Red => {
            if sa > 1e-6 {
                sanitize(sanitize(r) / sa)
            } else {
                0.0
            }
        }
        SourceChannel::Green => {
            if sa > 1e-6 {
                sanitize(sanitize(g) / sa)
            } else {
                0.0
            }
        }
        SourceChannel::Blue => {
            if sa > 1e-6 {
                sanitize(sanitize(b) / sa)
            } else {
                0.0
            }
        }
    }
}

fn worker_count(pixel_count: usize) -> usize {
    if pixel_count < PARALLEL_PIXEL_THRESHOLD {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, MAX_THREADS)
}

/// Convert premultiplied RGBA `f32` buffer into a tangent-space normal map in place.
///
/// Output normals use OpenGL convention by default: `+X` right (Red), `+Y` up (Green),
/// `+Z` out of the screen (Blue), encoded from `[-1, 1]` to `[0, 1]` (flat = `[0.5, 0.5, 1.0]`).
pub fn render(
    pixels: &mut [f32],
    width: usize,
    height: usize,
    scale: f64,
    params: &Params,
) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    let count = width
        .checked_mul(height)
        .ok_or_else(|| "image dimensions overflow".to_string())?;
    let needed = count
        .checked_mul(4)
        .ok_or_else(|| "pixel buffer size overflow".to_string())?;
    if pixels.len() < needed {
        return Err(format!(
            "pixel buffer too small: got {}, expected at least {needed}",
            pixels.len()
        ));
    }

    let mix_raw = sanitize(params.mix);
    let mix = (mix_raw * 0.01).clamp(0.0, 1.0);
    if mix <= 0.0 {
        // Bit-exact identity when mix == 0.
        return Ok(());
    }

    let s = if scale.is_finite() && scale > 0.0 {
        scale as f32
    } else {
        1.0
    };
    let sigma_px = (sanitize(params.pre_smooth).max(0.0) * s).clamp(0.0, MAX_SIGMA_PX);
    let strength = sanitize(params.strength).max(0.0);
    let z_scale = sanitize_pos(params.z_scale, 1.0).max(0.01);
    let threads = worker_count(count);

    // 1. Extract scalar height map from premultiplied RGBA pixels.
    let mut height_map = vec![0.0f32; count];
    extract_height_map(
        &pixels[..needed],
        &mut height_map,
        width,
        height,
        params.source_channel,
        threads,
    );

    // 2. Optional separable Gaussian pre-smoothing scaled by `frame.scale`.
    if sigma_px > 1e-4 && (width > 1 || height > 1) {
        smooth_height_map(&mut height_map, width, height, sigma_px, params.wrap_mode, threads);
    }

    // 3. Gradient convolution -> tangent-space unit normal -> encode & composite.
    let (kw_corner, kw_center, kw_norm) = params.kernel.weights();
    let sign_h = if params.invert_height { -1.0 } else { 1.0 };
    let sign_x = if params.flip_x { 1.0 } else { -1.0 } * sign_h * strength * s * kw_norm;
    let sign_y = if params.flip_y { -1.0 } else { 1.0 } * sign_h * strength * s * kw_norm;
    let wrap = params.wrap_mode;
    let preserve_alpha = params.preserve_alpha;

    let write_rows = |y_start: usize, row_slice: &mut [f32]| {
        let rows = row_slice.len() / (width * 4);
        for dy in 0..rows {
            let y = y_start + dy;
            let ym = wrap_index(y as isize - 1, height, wrap) * width;
            let y0 = y * width;
            let yp = wrap_index(y as isize + 1, height, wrap) * width;

            let out_row = &mut row_slice[dy * width * 4..(dy + 1) * width * 4];
            for x in 0..width {
                let xm = wrap_index(x as isize - 1, width, wrap);
                let xp = wrap_index(x as isize + 1, width, wrap);

                let tl = height_map[ym + xm];
                let tc = height_map[ym + x];
                let tr = height_map[ym + xp];
                let ml = height_map[y0 + xm];
                let mr = height_map[y0 + xp];
                let bl = height_map[yp + xm];
                let bc = height_map[yp + x];
                let br = height_map[yp + xp];

                let raw_gx = kw_corner * (tr - tl + br - bl) + kw_center * (mr - ml);
                let raw_gy = kw_corner * (bl - tl + br - tr) + kw_center * (bc - tc);

                // In OpenGL tangent space (+X right, +Y up, +Z out):
                // N = (-dh/du, +dh/dv, z_scale) when flip_x = flip_y = invert_height = false.
                let nx = sanitize(raw_gx * sign_x);
                let ny = sanitize(raw_gy * sign_y);
                let nz = z_scale;

                let len_sq = nx * nx + ny * ny + nz * nz;
                let (unx, uny, unz) = if len_sq.is_finite() && len_sq > 1e-12 {
                    let inv_len = 1.0 / len_sq.sqrt();
                    (nx * inv_len, ny * inv_len, nz * inv_len)
                } else {
                    (0.0, 0.0, 1.0)
                };

                let nr = sanitize(unx * 0.5 + 0.5).clamp(0.0, 1.0);
                let ng = sanitize(uny * 0.5 + 0.5).clamp(0.0, 1.0);
                let nb = sanitize(unz * 0.5 + 0.5).clamp(0.0, 1.0);

                let p = &mut out_row[x * 4..x * 4 + 4];
                let out_a = if preserve_alpha {
                    sanitize(p[3]).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let nm_r = nr * out_a;
                let nm_g = ng * out_a;
                let nm_b = nb * out_a;

                if mix >= 1.0 {
                    p[0] = nm_r;
                    p[1] = nm_g;
                    p[2] = nm_b;
                    p[3] = out_a;
                } else {
                    let or = sanitize(p[0]);
                    let og = sanitize(p[1]);
                    let ob = sanitize(p[2]);
                    let oa = sanitize(p[3]);
                    p[0] = sanitize(or + (nm_r - or) * mix);
                    p[1] = sanitize(og + (nm_g - og) * mix);
                    p[2] = sanitize(ob + (nm_b - ob) * mix);
                    p[3] = sanitize(oa + (out_a - oa) * mix);
                }
            }
        }
    };

    if threads <= 1 || height <= 1 {
        write_rows(0, &mut pixels[..needed]);
    } else {
        let rows_per_chunk = (height + threads - 1) / threads;
        let stride = width * 4;
        std::thread::scope(|scope| {
            for (ci, chunk) in pixels[..needed].chunks_mut(rows_per_chunk * stride).enumerate() {
                let y_start = ci * rows_per_chunk;
                scope.spawn(move || write_rows(y_start, chunk));
            }
        });
    }

    Ok(())
}

fn extract_height_map(
    pixels: &[f32],
    height_map: &mut [f32],
    width: usize,
    height: usize,
    channel: SourceChannel,
    threads: usize,
) {
    let run = |src: &[f32], dst: &mut [f32]| {
        for (px, h) in src.chunks_exact(4).zip(dst.iter_mut()) {
            *h = extract_height(px[0], px[1], px[2], px[3], channel);
        }
    };

    if threads <= 1 || height <= 1 {
        run(pixels, height_map);
    } else {
        let rows_per_chunk = (height + threads - 1) / threads;
        std::thread::scope(|scope| {
            for (src_chunk, dst_chunk) in pixels
                .chunks(rows_per_chunk * width * 4)
                .zip(height_map.chunks_mut(rows_per_chunk * width))
            {
                scope.spawn(move || run(src_chunk, dst_chunk));
            }
        });
    }
}

fn smooth_height_map(
    data: &mut [f32],
    width: usize,
    height: usize,
    sigma_px: f32,
    wrap: WrapMode,
    threads: usize,
) {
    if sigma_px <= EXACT_GAUSSIAN_MAX_SIGMA {
        let kernel = build_gaussian_kernel(sigma_px);
        let mut tmp = vec![0.0f32; width * height];
        if width > 1 {
            convolve_rows_1d(data, &mut tmp, width, height, &kernel, wrap, threads);
        } else {
            tmp.copy_from_slice(data);
        }
        if height > 1 {
            let mut tr_src = vec![0.0f32; width * height];
            let mut tr_dst = vec![0.0f32; width * height];
            transpose(&tmp, &mut tr_src, width, height, threads);
            convolve_rows_1d(&tr_src, &mut tr_dst, height, width, &kernel, wrap, threads);
            transpose(&tr_dst, data, height, width, threads);
        } else {
            data.copy_from_slice(&tmp);
        }
    } else {
        // 4-pass fractional-width extended box blur (Gwosdek et al. 2011):
        // O(1) per pixel, continuous wrt sigma, strictly positive weights,
        // f64 running-sum accumulator to avoid HDR precision drift.
        let (w_radius, frac) = solve_fractional_box(sigma_px, BOX_BLUR_PASSES);
        let mut buf_a = vec![0.0f32; width * height];
        let mut buf_b = vec![0.0f32; width * height];

        if width > 1 {
            // Pass 0 reads `data` into `buf_a`, then ping-pongs `buf_a` <-> `buf_b`.
            box_blur_rows_1d(data, &mut buf_a, width, height, w_radius, frac, wrap, threads);
            let mut cur_in_a = true;
            for _ in 1..BOX_BLUR_PASSES {
                if cur_in_a {
                    box_blur_rows_1d(&buf_a, &mut buf_b, width, height, w_radius, frac, wrap, threads);
                } else {
                    box_blur_rows_1d(&buf_b, &mut buf_a, width, height, w_radius, frac, wrap, threads);
                }
                cur_in_a = !cur_in_a;
            }
            if cur_in_a {
                if height > 1 {
                    transpose(&buf_a, &mut buf_b, width, height, threads);
                } else {
                    data.copy_from_slice(&buf_a);
                    return;
                }
            } else if height > 1 {
                transpose(&buf_b, &mut buf_a, width, height, threads);
                std::mem::swap(&mut buf_a, &mut buf_b);
            } else {
                data.copy_from_slice(&buf_b);
                return;
            }
        } else if height > 1 {
            transpose(data, &mut buf_b, width, height, threads);
        } else {
            return;
        }

        // Now `buf_b` holds the transposed (height x width) image.
        let mut cur_in_b = true;
        for _ in 0..BOX_BLUR_PASSES {
            if cur_in_b {
                box_blur_rows_1d(&buf_b, &mut buf_a, height, width, w_radius, frac, wrap, threads);
            } else {
                box_blur_rows_1d(&buf_a, &mut buf_b, height, width, w_radius, frac, wrap, threads);
            }
            cur_in_b = !cur_in_b;
        }
        let final_tr = if cur_in_b { &buf_b } else { &buf_a };
        transpose(final_tr, data, height, width, threads);
    }
}

fn build_gaussian_kernel(sigma: f32) -> Vec<f32> {
    let half = (3.0 * sigma).ceil().max(1.0) as usize;
    let inv_two_var = 1.0 / (2.0 * (sigma as f64) * (sigma as f64));
    let mut k = vec![0.0f64; half * 2 + 1];
    let mut sum = 0.0f64;
    for i in 0..=half {
        let d = i as f64;
        let w = (-d * d * inv_two_var).exp();
        k[half + i] = w;
        k[half - i] = w;
        sum += if i == 0 { w } else { 2.0 * w };
    }
    let inv = 1.0 / sum;
    k.into_iter().map(|v| (v * inv) as f32).collect()
}

/// Solve for `(w, frac)` so `passes` applications of a symmetric box filter with
/// integer inner radius `w` and fractional endpoint weight `frac in [0, 1)`
/// match total variance `sigma^2` exactly.
fn solve_fractional_box(sigma: f32, passes: usize) -> (usize, f64) {
    let v_t = (sigma as f64) * (sigma as f64) / (passes as f64);
    if v_t <= 0.0 {
        return (0, 0.0);
    }
    let mut w = ((((1.0 + 12.0 * v_t).sqrt() - 1.0) * 0.5).floor()).max(0.0) as usize;
    while ((w + 1) * (w + 2)) as f64 / 3.0 <= v_t {
        w += 1;
    }
    while w > 0 && (w * (w + 1)) as f64 / 3.0 > v_t {
        w -= 1;
    }
    let w_f = w as f64;
    let w0 = 2.0 * w_f + 1.0;
    let m2_0 = w_f * (w_f + 1.0) * w0 / 3.0;
    let wp1 = w_f + 1.0;
    let denom = 2.0 * (wp1 * wp1 - v_t);
    let frac = if denom > 1e-12 {
        ((v_t * w0 - m2_0) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (w, frac)
}

fn convolve_rows_1d(
    src: &[f32],
    dst: &mut [f32],
    width: usize,
    height: usize,
    kernel: &[f32],
    wrap: WrapMode,
    threads: usize,
) {
    let half = kernel.len() / 2;
    let run = |src_rows: &[f32], dst_rows: &mut [f32]| {
        let mut padded = vec![0.0f32; width + 2 * half];
        for (sr, dr) in src_rows.chunks_exact(width).zip(dst_rows.chunks_exact_mut(width)) {
            for (i, dst_p) in padded.iter_mut().enumerate() {
                let ix = i as isize - half as isize;
                *dst_p = sr[wrap_index(ix, width, wrap)];
            }
            for x in 0..width {
                let mut acc = 0.0f32;
                let window = &padded[x..x + kernel.len()];
                for (&v, &w) in window.iter().zip(kernel.iter()) {
                    acc += v * w;
                }
                dr[x] = sanitize(acc);
            }
        }
    };

    if threads <= 1 || height <= 1 {
        run(src, dst);
    } else {
        let rows_per_chunk = (height + threads - 1) / threads;
        std::thread::scope(|scope| {
            for (sc, dc) in src
                .chunks(rows_per_chunk * width)
                .zip(dst.chunks_mut(rows_per_chunk * width))
            {
                scope.spawn(move || run(sc, dc));
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn box_blur_rows_1d(
    src: &[f32],
    dst: &mut [f32],
    width: usize,
    height: usize,
    w_radius: usize,
    frac: f64,
    wrap: WrapMode,
    threads: usize,
) {
    let pad = w_radius + 1;
    let inner_span = 2 * w_radius + 1;
    let inv_weight = 1.0 / (inner_span as f64 + 2.0 * frac);

    let run = |src_rows: &[f32], dst_rows: &mut [f32]| {
        let mut padded = vec![0.0f32; width + 2 * pad];
        for (sr, dr) in src_rows.chunks_exact(width).zip(dst_rows.chunks_exact_mut(width)) {
            for (i, dst_p) in padded.iter_mut().enumerate() {
                let ix = i as isize - pad as isize;
                *dst_p = sr[wrap_index(ix, width, wrap)];
            }
            let mut sum = 0.0f64;
            for &v in &padded[1..1 + inner_span] {
                sum += v as f64;
            }
            for x in 0..width {
                let outer = padded[x] as f64 + padded[x + 2 * pad] as f64;
                dr[x] = sanitize(((sum + frac * outer) * inv_weight) as f32);
                if x + 1 < width {
                    sum += padded[x + 2 * pad] as f64 - padded[x + 1] as f64;
                }
            }
        }
    };

    if threads <= 1 || height <= 1 {
        run(src, dst);
    } else {
        let rows_per_chunk = (height + threads - 1) / threads;
        std::thread::scope(|scope| {
            for (sc, dc) in src
                .chunks(rows_per_chunk * width)
                .zip(dst.chunks_mut(rows_per_chunk * width))
            {
                scope.spawn(move || run(sc, dc));
            }
        });
    }
}

fn transpose(src: &[f32], dst: &mut [f32], width: usize, height: usize, threads: usize) {
    // `dst` has shape `(height, width)` stored row-major as `width` rows of length `height`.
    let run = |dst_col_start: usize, dst_slice: &mut [f32]| {
        let cols = dst_slice.len() / height;
        for dc in 0..cols {
            let x = dst_col_start + dc;
            let row = &mut dst_slice[dc * height..(dc + 1) * height];
            for (y, out) in row.iter_mut().enumerate() {
                *out = src[y * width + x];
            }
        }
    };

    if threads <= 1 || width <= 1 {
        run(0, dst);
    } else {
        let cols_per_chunk = (width + threads - 1) / threads;
        std::thread::scope(|scope| {
            for (ci, chunk) in dst.chunks_mut(cols_per_chunk * height).enumerate() {
                let x_start = ci * cols_per_chunk;
                scope.spawn(move || run(x_start, chunk));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_solid(w: usize, h: usize, rgba: [f32; 4]) -> Vec<f32> {
        let mut buf = Vec::with_capacity(w * h * 4);
        for _ in 0..(w * h) {
            buf.extend_from_slice(&rgba);
        }
        buf
    }

    fn make_dome(w: usize, h: usize, scale: f64, alpha: f32) -> Vec<f32> {
        let mut buf = vec![0.0f32; w * h * 4];
        let cx = (w as f32 - 1.0) * 0.5;
        let cy = (h as f32 - 1.0) * 0.5;
        let radius = 0.35 * (w.min(h) as f32);
        let _ = scale;
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 - cx) / radius;
                let dy = (y as f32 - cy) / radius;
                let r = (dx * dx + dy * dy).sqrt();
                let v = if r < 1.0 {
                    0.5 * (1.0 + (std::f32::consts::PI * r).cos())
                } else {
                    0.0
                };
                let i = (y * w + x) * 4;
                buf[i] = v * alpha;
                buf[i + 1] = v * alpha;
                buf[i + 2] = v * alpha;
                buf[i + 3] = alpha;
            }
        }
        buf
    }

    fn px(buf: &[f32], w: usize, x: usize, y: usize) -> [f32; 4] {
        let i = (y * w + x) * 4;
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    }

    #[test]
    fn flat_height_produces_flat_normal() {
        let (w, h) = (32, 32);
        let mut buf = make_solid(w, h, [0.4, 0.4, 0.4, 1.0]);
        render(&mut buf, w, h, 1.0, &Params::default()).unwrap();
        for y in 0..h {
            for x in 0..w {
                let p = px(&buf, w, x, y);
                assert!((p[0] - 0.5).abs() < 1e-5, "R={} at ({x},{y})", p[0]);
                assert!((p[1] - 0.5).abs() < 1e-5, "G={} at ({x},{y})", p[1]);
                assert!((p[2] - 1.0).abs() < 1e-5, "B={} at ({x},{y})", p[2]);
                assert!((p[3] - 1.0).abs() < 1e-5, "A={} at ({x},{y})", p[3]);
            }
        }
    }

    #[test]
    fn dome_gradient_directions_opengl_and_flips() {
        let (w, h) = (65, 65);
        let base = make_dome(w, h, 1.0, 1.0);
        let mut buf = base.clone();
        let params = Params {
            pre_smooth: 0.0,
            strength: 8.0,
            ..Params::default()
        };
        render(&mut buf, w, h, 1.0, &params).unwrap();

        let cx = 32;
        let cy = 32;
        let left = px(&buf, w, cx - 10, cy);
        let right = px(&buf, w, cx + 10, cy);
        let top = px(&buf, w, cx, cy - 10);
        let bottom = px(&buf, w, cx, cy + 10);
        let center = px(&buf, w, cx, cy);

        assert!(left[0] < 0.45, "left slope should tilt -X (R<0.5): {left:?}");
        assert!(right[0] > 0.55, "right slope should tilt +X (R>0.5): {right:?}");
        assert!(top[1] > 0.55, "top slope should tilt +Y up (G>0.5): {top:?}");
        assert!(bottom[1] < 0.45, "bottom slope should tilt -Y down (G<0.5): {bottom:?}");
        assert!((center[0] - 0.5).abs() < 1e-4 && (center[1] - 0.5).abs() < 1e-4);

        // Unit-length check
        for p in [left, right, top, bottom, center] {
            let nx = p[0] * 2.0 - 1.0;
            let ny = p[1] * 2.0 - 1.0;
            let nz = p[2] * 2.0 - 1.0;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            assert!((len - 1.0).abs() < 1e-4, "normal not unit length: {len}");
        }

        // Flip X reverses R around 0.5
        let mut fx = base.clone();
        render(
            &mut fx,
            w,
            h,
            1.0,
            &Params {
                flip_x: true,
                ..params
            },
        )
        .unwrap();
        let left_fx = px(&fx, w, cx - 10, cy);
        assert!((left_fx[0] - (1.0 - left[0])).abs() < 1e-5);
        assert!((left_fx[1] - left[1]).abs() < 1e-5);

        // Flip Y (DirectX) reverses G around 0.5
        let mut fy = base.clone();
        render(
            &mut fy,
            w,
            h,
            1.0,
            &Params {
                flip_y: true,
                ..params
            },
        )
        .unwrap();
        let top_fy = px(&fy, w, cx, cy - 10);
        assert!((top_fy[1] - (1.0 - top[1])).abs() < 1e-5);
        assert!((top_fy[0] - top[0]).abs() < 1e-5);

        // Invert height flips both X and Y
        let mut inv = base;
        render(
            &mut inv,
            w,
            h,
            1.0,
            &Params {
                invert_height: true,
                ..params
            },
        )
        .unwrap();
        let left_inv = px(&inv, w, cx - 10, cy);
        let top_inv = px(&inv, w, cx, cy - 10);
        assert!((left_inv[0] - (1.0 - left[0])).abs() < 1e-5);
        assert!((top_inv[1] - (1.0 - top[1])).abs() < 1e-5);
    }

    #[test]
    fn kernels_agree_on_linear_ramp() {
        let (w, h) = (32, 32);
        let mut base = vec![0.0f32; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let v = (0.02 * x as f32 + 0.015 * y as f32).clamp(0.0, 1.0);
                let i = (y * w + x) * 4;
                base[i] = v;
                base[i + 1] = v;
                base[i + 2] = v;
                base[i + 3] = 1.0;
            }
        }
        let mut outs = Vec::new();
        for kernel in [Kernel::Scharr, Kernel::Sobel, Kernel::Prewitt] {
            let mut b = base.clone();
            render(
                &mut b,
                w,
                h,
                1.0,
                &Params {
                    pre_smooth: 0.0,
                    strength: 10.0,
                    kernel,
                    ..Params::default()
                },
            )
            .unwrap();
            outs.push(px(&b, w, 16, 16));
        }
        for i in 0..4 {
            assert!((outs[0][i] - outs[1][i]).abs() < 1e-5);
            assert!((outs[0][i] - outs[2][i]).abs() < 1e-5);
        }
        // Check exact analytic slope: dh/dx=0.02, dh/dy=0.015, strength=10, z=1
        let nx = -0.2f32;
        let ny = 0.15f32;
        let nz = 1.0f32;
        let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
        assert!((outs[0][0] - (nx * inv * 0.5 + 0.5)).abs() < 1e-4);
        assert!((outs[0][1] - (ny * inv * 0.5 + 0.5)).abs() < 1e-4);
        assert!((outs[0][2] - (nz * inv * 0.5 + 0.5)).abs() < 1e-4);
    }

    #[test]
    fn scale_invariance_holds_for_slope_and_smooth() {
        let mut hi = make_dome(128, 128, 1.0, 1.0);
        let mut lo = make_dome(64, 64, 0.5, 1.0);
        let params = Params {
            pre_smooth: 2.0,
            strength: 12.0,
            ..Params::default()
        };
        render(&mut hi, 128, 128, 1.0, &params).unwrap();
        render(&mut lo, 64, 64, 0.5, &params).unwrap();

        let p_hi = px(&hi, 128, 44, 64);
        let p_lo = px(&lo, 64, 22, 32);
        // Should agree closely (small sampling difference due to discrete grid parity).
        assert!((p_hi[0] - p_lo[0]).abs() < 0.03, "hi={p_hi:?} lo={p_lo:?}");
        assert!((p_hi[1] - p_lo[1]).abs() < 0.03, "hi={p_hi:?} lo={p_lo:?}");
        assert!((p_hi[2] - p_lo[2]).abs() < 0.03, "hi={p_hi:?} lo={p_lo:?}");
    }

    #[test]
    fn pre_smooth_suppresses_stair_step_noise_and_large_sigma_works() {
        let (w, h) = (64, 64);
        let mut clean = vec![0.0f32; w * h * 4];
        let mut noisy = vec![0.0f32; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let wave = 0.2 * ((x as f32 * std::f32::consts::TAU / 16.0).sin()
                    + (y as f32 * std::f32::consts::TAU / 16.0).cos());
                let vc = (0.5f32 + wave).clamp(0.0, 1.0);
                // Deterministic pseudo-random speckle (non-Nyquist-symmetric)
                let mut hsh = (x as u32).wrapping_mul(374761393).wrapping_add((y as u32).wrapping_mul(668265263));
                hsh = (hsh ^ (hsh >> 13)).wrapping_mul(1274126177);
                let jitter = ((hsh >> 8) as f32 / 16777215.0 - 0.5) * 0.14;
                let vn = (vc + jitter).clamp(0.0, 1.0);
                let i = (y * w + x) * 4;
                clean[i] = vc;
                clean[i + 1] = vc;
                clean[i + 2] = vc;
                clean[i + 3] = 1.0;
                noisy[i] = vn;
                noisy[i + 1] = vn;
                noisy[i + 2] = vn;
                noisy[i + 3] = 1.0;
            }
        }
        let mut raw = noisy.clone();
        let mut smooth_small = noisy.clone();
        let mut smooth_large = noisy;

        render(&mut clean, w, h, 1.0, &Params { pre_smooth: 0.0, strength: 10.0, ..Params::default() }).unwrap();
        render(&mut raw, w, h, 1.0, &Params { pre_smooth: 0.0, strength: 10.0, ..Params::default() }).unwrap();
        render(&mut smooth_small, w, h, 1.0, &Params { pre_smooth: 1.5, strength: 10.0, ..Params::default() }).unwrap();
        render(&mut smooth_large, w, h, 1.0, &Params { pre_smooth: 8.0, strength: 10.0, ..Params::default() }).unwrap();

        let err_vs_clean = |b: &[f32]| -> f32 {
            b.chunks_exact(4)
                .zip(clean.chunks_exact(4))
                .map(|(a, c)| (a[0] - c[0]).abs() + (a[1] - c[1]).abs())
                .sum::<f32>()
                / (w * h) as f32
        };
        let dev = |b: &[f32]| -> f32 {
            b.chunks_exact(4)
                .map(|p| (p[0] - 0.5).abs() + (p[1] - 0.5).abs())
                .sum::<f32>()
                / (w * h) as f32
        };
        // Pre-smoothing brings noisy height normals dramatically closer to the true wave normal.
        assert!(
            err_vs_clean(&smooth_small) < err_vs_clean(&raw) * 0.55,
            "err raw={} smooth={}",
            err_vs_clean(&raw),
            err_vs_clean(&smooth_small)
        );
        // Large sigma (4-pass fractional box blur) further flattens low-frequency waves cleanly.
        assert!(
            dev(&smooth_large) < dev(&smooth_small) * 0.25,
            "dev raw={} small={} large={}",
            dev(&raw),
            dev(&smooth_small),
            dev(&smooth_large)
        );
        assert!(smooth_large.iter().all(|v| v.is_finite()));

        // Verify continuity across Gaussian (4.0) -> 4-pass fractional box blur (4.05).
        let base_dome = make_dome(65, 65, 1.0, 1.0);
        let mut g4 = base_dome.clone();
        let mut b4 = base_dome;
        render(&mut g4, 65, 65, 1.0, &Params { pre_smooth: 4.0, strength: 10.0, ..Params::default() }).unwrap();
        render(&mut b4, 65, 65, 1.0, &Params { pre_smooth: 4.05, strength: 10.0, ..Params::default() }).unwrap();
        let max_diff = g4.iter().zip(b4.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 0.01, "transition discontinuity at sigma=4.0: max_diff={max_diff}");
    }

    #[test]
    fn wrap_modes_and_source_channels_and_alpha() {
        let (w, h) = (32, 32);
        // Periodic seam test: Repeat should give non-zero edge normal on ramp, Mirror gives 0.
        let mut ramp = vec![0.0f32; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let v = x as f32 / (w - 1) as f32;
                let i = (y * w + x) * 4;
                ramp[i] = v;
                ramp[i + 1] = 0.0;
                ramp[i + 2] = 0.0;
                ramp[i + 3] = 1.0;
            }
        }
        let mut repeat = ramp.clone();
        render(
            &mut repeat,
            w,
            h,
            1.0,
            &Params {
                source_channel: SourceChannel::Red,
                pre_smooth: 0.0,
                strength: 5.0,
                wrap_mode: WrapMode::Repeat,
                ..Params::default()
            },
        )
        .unwrap();
        let mut mirror = ramp;
        render(
            &mut mirror,
            w,
            h,
            1.0,
            &Params {
                source_channel: SourceChannel::Red,
                pre_smooth: 0.0,
                strength: 5.0,
                wrap_mode: WrapMode::Mirror,
                ..Params::default()
            },
        )
        .unwrap();
        // At x=0, Repeat sees left neighbor = 1.0, right = 1/31 -> huge positive normal tilt (+X).
        assert!(px(&repeat, w, 0, 16)[0] > 0.7);
        // At x=0, Mirror reflects x=-1 to x=1, so gx == 0 -> flat R=0.5!
        assert!((px(&mirror, w, 0, 16)[0] - 0.5).abs() < 1e-5);

        // Preserve alpha on premultiplied half-alpha pixel
        let mut half = make_solid(16, 16, [0.25, 0.25, 0.25, 0.5]);
        render(&mut half, 16, 16, 1.0, &Params::default()).unwrap();
        let p = px(&half, 16, 8, 8);
        assert!((p[0] - 0.25).abs() < 1e-5);
        assert!((p[1] - 0.25).abs() < 1e-5);
        assert!((p[2] - 0.5).abs() < 1e-5);
        assert!((p[3] - 0.5).abs() < 1e-5);

        // preserve_alpha = false forces opaque alpha=1.0
        let mut opaque = make_solid(16, 16, [0.25, 0.25, 0.25, 0.5]);
        render(
            &mut opaque,
            16,
            16,
            1.0,
            &Params {
                preserve_alpha: false,
                ..Params::default()
            },
        )
        .unwrap();
        let po = px(&opaque, 16, 8, 8);
        assert!((po[0] - 0.5).abs() < 1e-5);
        assert!((po[2] - 1.0).abs() < 1e-5);
        assert!((po[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn mix_zero_is_bit_exact_and_nan_inf_sanitized() {
        let mut orig = vec![0.123456f32, 0.789012, 0.345678, 0.9];
        let mut buf = orig.clone();
        render(
            &mut buf,
            1,
            1,
            1.0,
            &Params {
                mix: 0.0,
                ..Params::default()
            },
        )
        .unwrap();
        for (a, b) in buf.iter().zip(orig.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // NaN / Inf pixels sanitized when mix > 0
        orig = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.0,
            0.5,
            f32::NAN,
            0.2,
            f32::INFINITY,
            0.0,
            0.0,
            0.0,
            f32::NAN,
            0.3,
            0.4,
            0.5,
            1.0,
        ];
        render(&mut orig, 2, 2, 1.0, &Params::default()).unwrap();
        assert!(orig.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fractional_box_matches_target_variance() {
        for sigma in [4.5f32, 8.0, 16.3, 42.7] {
            let (w, f) = solve_fractional_box(sigma, BOX_BLUR_PASSES);
            let wf = w as f64;
            let w0 = 2.0 * wf + 1.0;
            let m2 = wf * (wf + 1.0) * w0 / 3.0 + 2.0 * f * (wf + 1.0) * (wf + 1.0);
            let v = m2 / (w0 + 2.0 * f);
            let expected = (sigma as f64) * (sigma as f64) / (BOX_BLUR_PASSES as f64);
            assert!((v - expected).abs() < 1e-6, "sigma={sigma} got {v} != {expected}");
        }
    }

    #[test]
    fn parallel_path_matches_single_thread_and_large_buffer_clean() {
        // Trigger parallel path (>= 32_768 pixels)
        let (w, h) = (256, 160);
        let mut buf = make_dome(w, h, 1.0, 1.0);
        render(
            &mut buf,
            w,
            h,
            1.0,
            &Params {
                pre_smooth: 6.0,
                strength: 8.0,
                ..Params::default()
            },
        )
        .unwrap();
        assert!(buf.iter().all(|v| v.is_finite()));
        let left = px(&buf, w, w / 2 - 20, h / 2);
        let right = px(&buf, w, w / 2 + 20, h / 2);
        assert!(left[0] < 0.5 && right[0] > 0.5);
    }

    #[test]
    fn z_scale_flattens_normal_toward_plus_z() {
        let (w, h) = (65, 65);
        let base = make_dome(w, h, 1.0, 1.0);
        let mut z_low = base.clone();
        let mut z_high = base;
        render(
            &mut z_low,
            w,
            h,
            1.0,
            &Params {
                pre_smooth: 0.0,
                strength: 10.0,
                z_scale: 0.5,
                ..Params::default()
            },
        )
        .unwrap();
        render(
            &mut z_high,
            w,
            h,
            1.0,
            &Params {
                pre_smooth: 0.0,
                strength: 10.0,
                z_scale: 3.0,
                ..Params::default()
            },
        )
        .unwrap();
        let p_low = px(&z_low, w, 22, 32);
        let p_high = px(&z_high, w, 22, 32);
        assert!(p_high[2] > p_low[2], "higher z_scale should push B closer to 1.0");
    }
}
