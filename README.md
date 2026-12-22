# mos_法线贴图 / mos_normalmap

EffectCraft 外部效果辅助程序（`mos.normalmap`，分类 `MOS 视效 / MOS VFX`）。

- 对应 AE 原插件：NormalMapperForAE (`BGRA NormalMapper4AE`)
- 状态：**v1.0.0 已实现（纯 Rust 渲染引擎 + Helper Protocol v1 + 自测与 EffectCraft CLI E2E 验证）**
- 作用：将灰度高度图/深度图或透明轮廓转换为切线空间法线贴图，支持高斯预平滑（大半径自动切换为 4-pass 连续小数盒式模糊）、Scharr/Sobel/Prewitt 卷积核、OpenGL/DirectX 轴翻转与边界拼贴。

## 参数概览（11 项，API 2，无 padding）

| 分组 | 参数 ID | 中文 / 英文名 | 类型 | 默认值 / 范围 |
| --- | --- | --- | --- | --- |
| 高度源与平滑 | `source_channel` | 高度源通道 / Source Channel | popup | 亮度 (0) · 亮度 / Alpha / R / G / B |
| 高度源与平滑 | `pre_smooth` | 预平滑 px / Pre-Smooth px | slider | 1.0 (0..64, sliderMax 16, 按 `scale` 缩放) |
| 高度源与平滑 | `invert_height` | 反转高度 / Invert Height | checkbox | false |
| 法线计算 | `strength` | 法线强度 / Strength | slider | 2.5 (0..50, sliderMax 20, 对 `scale` 不变) |
| 法线计算 | `kernel` | 渐变卷积核 / Kernel | popup | Scharr (0) · Scharr / Sobel / Prewitt |
| 法线计算 | `z_scale` | Z 轴缩放 / Z Scale | slider | 1.0 (0.1..5.0) |
| 法线计算 | `wrap_mode` | 边界模式 / Wrap Mode | popup | Clamp (0) · Clamp / Mirror / Repeat |
| 坐标轴方向 | `flip_x` | 翻转 X / Flip X | checkbox | false |
| 坐标轴方向 | `flip_y` | 翻转 Y (DirectX) / Flip Y (DirectX) | checkbox | false |
| 输出 | `preserve_alpha` | 保留 Alpha / Preserve Alpha | checkbox | true |
| 输出 | `mix` | 混合 % / Mix % | slider | 100.0 (0..100, 0 时按位原样透传) |

## 目录结构

```text
mos_法线贴图/
  helper/
    Cargo.toml        固定依赖、release 优化配置
    Cargo.lock        离线可复现锁文件
    src/
      engine.rs       纯 Rust 法线贴图算法（无 serde_json/std::io/lang 依赖）
      manifest.rs     API 2 manifest 与 flat 参数解码
      lang.rs         mos-suite.json 与 MOS_LANG 本地化逻辑
      i18n.json       完整中英文翻译表
      main.rs         Helper Protocol v1 外壳（单输入，padding=false）
  tools/
    test_helper.py    协议、算法数值、性能与 EffectCraft CLI 端到端测试脚本
  tests/              样例输出目录（tests/out/ 不入库）
```

## 构建与测试

```bash
# 单元测试（离线）
cargo test --manifest-path helper/Cargo.toml --offline

# Release 编译（离线）
cargo build --release --manifest-path helper/Cargo.toml --offline
mkdir -p dist
cp helper/target/release/effectcraft-helper-mos-normalmap dist/effectcraft-helper-mos-normalmap
chmod +x dist/effectcraft-helper-mos-normalmap

# 协议 + 渲染数值 + 1080p 性能 + effectcraft-cli E2E 测试
python3 tools/test_helper.py dist/effectcraft-helper-mos-normalmap
```

## 许可

Apache-2.0，见 `LICENSE`。
