// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! EffectCraft API 2 manifest and flat-parameter decoding for `mos.normalmap`.

use crate::engine::{Kernel, Params, SourceChannel, WrapMode};
use serde_json::{json, Value};

pub const EFFECT_ID: &str = "mos.normalmap";

// Flat parameter indices (must match `manifest()` declaration order).
pub const IDX_SOURCE_CHANNEL: usize = 0;
pub const IDX_PRE_SMOOTH: usize = 1;
pub const IDX_INVERT_HEIGHT: usize = 2;
pub const IDX_STRENGTH: usize = 3;
pub const IDX_KERNEL: usize = 4;
pub const IDX_Z_SCALE: usize = 5;
pub const IDX_WRAP_MODE: usize = 6;
pub const IDX_FLIP_X: usize = 7;
pub const IDX_FLIP_Y: usize = 8;
pub const IDX_PRESERVE_ALPHA: usize = 9;
pub const IDX_MIX: usize = 10;

#[cfg(test)]
pub const FLAT_LEN: usize = 11;

pub fn manifest() -> Value {
    json!({
        "api": 2,
        "id": EFFECT_ID,
        "name": "mos_法线贴图",
        "category": "MOS 视效",
        "version": "1.0.0",
        "author": "MOSSLS",
        "description": "将灰度高度图/深度图转换为切线空间法线贴图，支持高斯预平滑、Scharr/Sobel/Prewitt 卷积核、OpenGL/DirectX 翻转与边界拼贴。",
        "params": [
            {
                "id": "source_channel",
                "name": "高度源通道",
                "group": "高度源与平滑",
                "type": "popup",
                "options": ["亮度", "Alpha", "R", "G", "B"],
                "default": 0
            },
            {
                "id": "pre_smooth",
                "name": "预平滑 px",
                "group": "高度源与平滑",
                "type": "slider",
                "default": 1.0,
                "min": 0.0,
                "max": 64.0,
                "sliderMin": 0.0,
                "sliderMax": 16.0,
                "decimals": 2
            },
            {
                "id": "invert_height",
                "name": "反转高度",
                "group": "高度源与平滑",
                "type": "checkbox",
                "default": false
            },
            {
                "id": "strength",
                "name": "法线强度",
                "group": "法线计算",
                "type": "slider",
                "default": 2.5,
                "min": 0.0,
                "max": 50.0,
                "sliderMin": 0.0,
                "sliderMax": 20.0,
                "decimals": 2
            },
            {
                "id": "kernel",
                "name": "渐变卷积核",
                "group": "法线计算",
                "type": "popup",
                "options": ["Scharr", "Sobel", "Prewitt"],
                "default": 0
            },
            {
                "id": "z_scale",
                "name": "Z 轴缩放",
                "group": "法线计算",
                "type": "slider",
                "default": 1.0,
                "min": 0.1,
                "max": 5.0,
                "sliderMin": 0.1,
                "sliderMax": 5.0,
                "decimals": 2
            },
            {
                "id": "wrap_mode",
                "name": "边界模式",
                "group": "法线计算",
                "type": "popup",
                "options": ["边缘延展 (Clamp)", "镜像反射 (Mirror)", "平铺重复 (Repeat)"],
                "default": 0
            },
            {
                "id": "flip_x",
                "name": "翻转 X",
                "group": "坐标轴方向",
                "type": "checkbox",
                "default": false
            },
            {
                "id": "flip_y",
                "name": "翻转 Y (DirectX)",
                "group": "坐标轴方向",
                "type": "checkbox",
                "default": false
            },
            {
                "id": "preserve_alpha",
                "name": "保留 Alpha",
                "group": "输出",
                "type": "checkbox",
                "default": true
            },
            {
                "id": "mix",
                "name": "混合 %",
                "group": "输出",
                "type": "slider",
                "default": 100.0,
                "min": 0.0,
                "max": 100.0,
                "sliderMin": 0.0,
                "sliderMax": 100.0,
                "decimals": 1
            }
        ]
    })
}

#[inline]
fn get_f32(flat: &[f64], idx: usize, default: f32) -> f32 {
    flat.get(idx)
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| v as f32)
        .unwrap_or(default)
}

#[inline]
fn get_bool(flat: &[f64], idx: usize, default: bool) -> bool {
    flat.get(idx)
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| v >= 0.5)
        .unwrap_or(default)
}

#[inline]
fn get_idx(flat: &[f64], idx: usize, default: i32) -> i32 {
    flat.get(idx)
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| v.round() as i32)
        .unwrap_or(default)
}

pub fn parse_params(
    flat: &[f64],
    _texts: &[String],
    _origin: [f64; 2],
    _layer_size: [f64; 2],
    _scale: f64,
) -> Params {
    let d = Params::default();
    Params {
        source_channel: SourceChannel::from_index(get_idx(flat, IDX_SOURCE_CHANNEL, d.source_channel as i32)),
        pre_smooth: get_f32(flat, IDX_PRE_SMOOTH, d.pre_smooth),
        invert_height: get_bool(flat, IDX_INVERT_HEIGHT, d.invert_height),
        strength: get_f32(flat, IDX_STRENGTH, d.strength),
        kernel: Kernel::from_index(get_idx(flat, IDX_KERNEL, d.kernel as i32)),
        z_scale: get_f32(flat, IDX_Z_SCALE, d.z_scale),
        wrap_mode: WrapMode::from_index(get_idx(flat, IDX_WRAP_MODE, d.wrap_mode as i32)),
        flip_x: get_bool(flat, IDX_FLIP_X, d.flip_x),
        flip_y: get_bool(flat, IDX_FLIP_Y, d.flip_y),
        preserve_alpha: get_bool(flat, IDX_PRESERVE_ALPHA, d.preserve_alpha),
        mix: get_f32(flat, IDX_MIX, d.mix),
    }
}

pub fn padding_from_flat(flat: &[f64], scale: f64) -> u32 {
    let params = parse_params(flat, &[], [0.0, 0.0], [0.0, 0.0], scale);
    crate::engine::padding(&params, scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_sliders_and_popups_are_valid() {
        let m = manifest();
        assert_eq!(m["api"], 2);
        assert_eq!(m["id"], EFFECT_ID);
        let params = m["params"].as_array().unwrap();
        assert_eq!(params.len(), FLAT_LEN);
        for p in params {
            match p["type"].as_str().unwrap() {
                "slider" => {
                    let min = p["min"].as_f64().unwrap();
                    let def = p["default"].as_f64().unwrap();
                    let max = p["max"].as_f64().unwrap();
                    assert!(min <= def && def <= max, "bad slider range on {}", p["id"]);
                    if let (Some(smin), Some(smax)) =
                        (p.get("sliderMin").and_then(|v| v.as_f64()), p.get("sliderMax").and_then(|v| v.as_f64()))
                    {
                        assert!(smin <= smax, "bad sliderMin/Max on {}", p["id"]);
                    }
                }
                "popup" => {
                    let opts = p["options"].as_array().unwrap();
                    let def = p["default"].as_u64().unwrap() as usize;
                    assert!(def < opts.len(), "bad popup default on {}", p["id"]);
                }
                _ => {}
            }
        }
    }
}
