//! A text source (`DataSourceText`) as an image: the text drawn by TextureCraft's text renderer (shaped with the
//! font's own layout, filled from its outlines) on an image of the source's size, which the fill lays on like a bitmap.
//! The renderer lives above the import: its caller hands one in as a [`TextRenderer`] (the engine's draws with the
//! paint crate), and an import without one keeps text sources placeholders.
//!
//! | File | TextureCraft | Status |
//! |---|---|---|
//! | `text`, `urlToFontRes` | the font resource the file carries, its first face at its default instance | approximated (see below) |
//! | `autoSize` on | the text's layout (the widest line's advance by the lines' height) scaled to fill the image inside `autoPadding`, keeping its proportions | approximated |
//! | `autoSize` off | `size` × the image's height per em | approximated |
//! | `horizontalAlignment` 0, 1, 2 | the layout's advance box at the start, centre or end (the ink at its side bearings in it) | approximated |
//! | `verticalAlignment` 0, 1, 2 | the font's typographic ascender to descender (OS/2) at the top, centre or bottom | approximated |
//! | `offset` | the text moved by that share of the image (y down) | approximated |
//! | `letterSpacing` other than 0, `lineSpacing` other than 1 on several lines | left out | approximated |
//! | `resolutionOverride` 0 | a [`DEFAULT_SIDE`] square | approximated; other values take `manualResolutionOverride` |
//! | colours in a content fill | the foreground over the background (`backgroundOpacity`), times `opacity`, in the image's alpha | approximated |
//! | colours in a mask fill | the foreground's grey over the background's, made opaque: a mask fill does not read an image's alpha, so the text's background covers the mask under it as black where it is transparent | approximated |
//!
//! The meanings are read from the field names, so the whole source is approximated. Checked on two projects (a single
//! line each, auto-sized, alignments 0 and 1): the size by the advance box rather than the ink and the advance box
//! placed across put the original's ink to within 0.5% of its size and 1 texel across. Up and down, centring the
//! typographic ascender to descender put it within a texel in both (texels of the 2048 textures); centring the ink was
//! 8 off on a Latin text without descenders, and the font's line metrics (hhea, which space lines) would have been 24
//! off on a Japanese one.

use texturecraft_import_reader::model::TextSource;

use crate::image::Rgba;
use crate::resources::ProjectImages;
use crate::status::Status;

/// The side of the image a text is drawn on when the file does not set one.
pub const DEFAULT_SIDE: u32 = 1024;
/// The largest side taken from `manualResolutionOverride`.
const MAX_SIDE: u32 = 4096;
/// Largest share of the image `autoPadding` may take on one side.
const MAX_PADDING: f32 = 0.49;
// File-format data: the alignment enums (Inferred from the names: start, centre, end).
const ALIGN_START: u64 = 0;
const ALIGN_END: u64 = 2;

/// A text's layout in ems, y up: the widest line's advance, the height of its lines (a line height each) and the
/// face's typographic ascender and descender (OS/2; the descender negative).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextLayout {
    pub width: f32,
    pub height: f32,
    pub ascender: f32,
    pub descender: f32,
}

/// A text drawn as coverage (0 to 255, rows top first) and where its layout lies in the image, in texels: the left
/// edge (the widest line's pen start) and the first line's baseline (the next lines a line height below).
#[derive(Debug, Clone, PartialEq)]
pub struct TextCoverage {
    pub width: u32,
    pub height: u32,
    pub coverage: Vec<u8>,
    pub left: f32,
    pub baseline: f32,
}

/// Draws the text of text sources, in the first face of a font file. Implemented where a text renderer is available
/// (the engine); the import only calls it.
pub trait TextRenderer: Sync {
    /// The layout of `text` in `font`.
    fn layout(&self, font: &[u8], text: &str) -> Result<TextLayout, String>;
    /// `text` in `font` drawn at `px` texels per em, `px` within [`TextRenderer::sizes`].
    fn draw(&self, font: &[u8], text: &str, px: f32) -> Result<TextCoverage, String>;
    /// The smallest and largest texels per em [`TextRenderer::draw`] takes; a text larger than that is drawn at the
    /// largest and scaled up.
    fn sizes(&self) -> (f32, f32);
}

/// What a text image is drawn for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ink {
    /// A mask fill: the grey value over black, opaque (a mask fill reads no image alpha).
    Mask,
    /// A scalar channel of a content fill: the grey value as stored, the coverage as alpha.
    Scalar,
    /// A colour channel of a content fill: sRGB-encoded colour, the coverage as alpha.
    Colour,
}

/// A text source drawn and added to the imported project's resources, with how exact it is.
pub struct DrawnText {
    /// The resource's name.
    pub name: String,
    pub status: Status,
}

/// The image of text source `t` for `ink`, drawn by `renderer` once per source and ink; an error without one.
pub fn load(images: &ProjectImages, t: &TextSource, ink: Ink, renderer: Option<&dyn TextRenderer>) -> Result<DrawnText, String> {
    let renderer = renderer.ok_or("this import has no text renderer")?;
    let mut status = Status::approximated("text drawn by TextureCraft's text renderer: size, alignment and resolution read from the field names");
    if t.letter_spacing != 0.0 {
        status.and(&Status::approximated("text letter spacing left out"));
    }
    if t.text.trim_end().lines().count() > 1 && t.line_spacing != 1.0 {
        status.and(&Status::approximated("text line spacing left out (the font's own line height)"));
    }
    if ink == Ink::Mask && t.background_opacity < 1.0 {
        status.and(&Status::approximated("text background in a mask laid on as opaque black (a mask fill reads no image alpha)"));
    }
    let key = format!("{:?}|{ink:?}", (t.uid, &t.text, &t.font_url, t.size, t.auto_size, t.auto_padding, t.offset, t.foreground, t.background));
    let stem: String = format!("Text {}", t.text.lines().next().unwrap_or_default()).chars().take(40).collect();
    let name = images.drawn(&key, &stem, || {
        let font = images.resource_file(&t.font_url)?;
        draw(renderer, &font, t, ink)
    })?;
    Ok(DrawnText { name, status })
}

/// The image's width and height.
fn image_size(t: &TextSource) -> (u32, u32) {
    let [w, h] = t.manual_resolution;
    if t.resolution_override != 0 && w > 0 && h > 0 {
        return ((w as u32).min(MAX_SIDE), (h as u32).min(MAX_SIDE));
    }
    (DEFAULT_SIDE, DEFAULT_SIDE)
}

/// Where a box of `size` starts in `free + size` texels for an alignment enum.
fn align(alignment: u64, free: f32) -> f32 {
    match alignment {
        ALIGN_START => 0.0,
        ALIGN_END => free,
        _ => free * 0.5,
    }
}

fn finite(v: f32, or: f32) -> f32 {
    if v.is_finite() { v } else { or }
}

/// Draws `t` in `font` with `renderer` as straight RGBA in the stored encoding (colour sRGB, grey as is), rows top
/// first.
pub fn draw(renderer: &dyn TextRenderer, font: &[u8], t: &TextSource, ink: Ink) -> Result<Rgba, String> {
    let (w, h) = image_size(t);
    let (wf, hf) = (w as f32, h as f32);
    let layout = renderer.layout(font, &t.text)?;
    let (layout_w, layout_h) = (layout.width, layout.height);
    let pad = t.auto_padding.map(|p| finite(p, 0.0).clamp(0.0, MAX_PADDING));
    let (left, top, box_w, box_h) = match t.auto_size {
        true => (pad[0] * wf, pad[1] * hf, wf * (1.0 - 2.0 * pad[0]), hf * (1.0 - 2.0 * pad[1])),
        false => (0.0, 0.0, wf, hf),
    };
    let px = match t.auto_size {
        true => (box_w / layout_w.max(f32::MIN_POSITIVE)).min(box_h / layout_h.max(f32::MIN_POSITIVE)),
        false => finite(t.size, 0.0).max(0.0) * hf,
    };
    // drawn at most at the renderer's largest size, then scaled up to `px`
    let (smallest, largest) = renderer.sizes();
    let drawn_px = px.clamp(smallest, largest);
    let image = renderer.draw(font, &t.text, drawn_px)?;
    let scale = px.max(f32::MIN_POSITIVE) / drawn_px;
    // the layout's box placed in the image: across, the advance; down, the font's typographic ascender to descender
    // (each line after the first a line height lower)
    let (ascent, descent) = (layout.ascender, layout.descender);
    let line = layout_h / t.text.trim_end().lines().count().max(1) as f32;
    let layout_h = layout_h - line + ascent - descent;
    let layout_x = left + align(t.horizontal_alignment, box_w - layout_w * px) + finite(t.offset[0], 0.0) * wf;
    let baseline = top + align(t.vertical_alignment, box_h - layout_h * px) + ascent * px + finite(t.offset[1], 0.0) * hf;
    // the drawn image's corner, in image texels
    let (ox, oy) = (layout_x - image.left * scale, baseline - image.baseline * scale);
    // at the drawn size, whole texels keep the renderer's edges
    let (ox, oy) = if scale == 1.0 { (ox.round(), oy.round()) } else { (ox, oy) };

    let fg = t.foreground.map(|c| finite(c, 1.0).clamp(0.0, 1.0));
    let bg = t.background.map(|c| finite(c, 0.0).clamp(0.0, 1.0));
    let (fg, bg) = if ink == Ink::Colour { (fg, bg) } else { ([fg[0]; 3], [bg[0]; 3]) };
    let bg_alpha = finite(t.background_opacity, 0.0).clamp(0.0, 1.0);
    let opacity = finite(t.opacity, 1.0).clamp(0.0, 1.0);
    let coverage = |x: f32, y: f32| -> f32 {
        // bilinear over texel centres; outside the drawn image there is no ink
        let (sx, sy) = ((x - ox) / scale - 0.5, (y - oy) / scale - 0.5);
        let (fx, fy) = (sx.floor(), sy.floor());
        let (tx, ty) = (sx - fx, sy - fy);
        let at = |cx: f32, cy: f32| -> f32 {
            if cx < 0.0 || cy < 0.0 || cx >= image.width as f32 || cy >= image.height as f32 {
                return 0.0;
            }
            f32::from(image.coverage[cy as usize * image.width as usize + cx as usize]) / 255.0
        };
        let top = at(fx, fy) * (1.0 - tx) + at(fx + 1.0, fy) * tx;
        let bottom = at(fx, fy + 1.0) * (1.0 - tx) + at(fx + 1.0, fy + 1.0) * tx;
        top * (1.0 - ty) + bottom * ty
    };
    let mut px_out = Vec::with_capacity(w as usize * h as usize);
    for y in 0..h {
        for x in 0..w {
            let a = coverage(x as f32 + 0.5, y as f32 + 0.5);
            let under = bg_alpha * (1.0 - a);
            let alpha = a + under;
            let texel = match ink {
                // over black, opaque
                Ink::Mask => {
                    let v = (fg[0] * a + bg[0] * under) * opacity;
                    [v, v, v, 1.0]
                }
                Ink::Scalar | Ink::Colour => {
                    let rgb: [f32; 3] = std::array::from_fn(|i| if alpha > 0.0 { (fg[i] * a + bg[i] * under) / alpha } else { fg[i] });
                    let rgb = if ink == Ink::Colour { rgb.map(texturecraft_texel::linear_to_srgb) } else { rgb };
                    [rgb[0], rgb[1], rgb[2], alpha * opacity]
                }
            };
            px_out.push(texel);
        }
    }
    Ok(Rgba { width: w, height: h, px: px_out })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Block letters: every character an advance of 0.6 em, inked between 0.1 em side bearings from the baseline up
    // to 0.7 em (lower case 0.5 em); lines 1.2 em apart; a typographic ascender of 0.8 em and descender of -0.2 em.
    const ADVANCE: f32 = 0.6;
    const BEARING: f32 = 0.1;
    const LINE: f32 = 1.2;
    const ASCENDER: f32 = 0.8;
    const DESCENDER: f32 = -0.2;

    struct Blocks;

    impl TextRenderer for Blocks {
        fn layout(&self, _: &[u8], text: &str) -> Result<TextLayout, String> {
            let lines: Vec<&str> = text.trim_end().lines().collect();
            let widest = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0);
            Ok(TextLayout { width: widest as f32 * ADVANCE, height: lines.len() as f32 * LINE, ascender: ASCENDER, descender: DESCENDER })
        }

        fn draw(&self, font: &[u8], text: &str, px: f32) -> Result<TextCoverage, String> {
            // the layout with an em of margin around it
            let layout = self.layout(font, text)?;
            let (width, height) = (((layout.width + 2.0) * px).ceil() as u32, ((layout.height + 2.0) * px).ceil() as u32);
            let (left, baseline) = (px, px + ASCENDER * px);
            let mut coverage = vec![0; width as usize * height as usize];
            for (row, line) in text.trim_end().lines().enumerate() {
                let base = baseline + row as f32 * LINE * px;
                for (column, c) in line.chars().enumerate() {
                    let top = base - if c.is_lowercase() { 0.5 } else { 0.7 } * px;
                    let x0 = left + (column as f32 * ADVANCE + BEARING) * px;
                    let x1 = left + ((column + 1) as f32 * ADVANCE - BEARING) * px;
                    for y in top.round() as usize..base.round() as usize {
                        coverage[y * width as usize + x0.round() as usize..y * width as usize + x1.round() as usize].fill(255);
                    }
                }
            }
            Ok(TextCoverage { width, height, coverage, left, baseline })
        }

        fn sizes(&self) -> (f32, f32) {
            (8.0, 1024.0)
        }
    }

    fn draw(t: &TextSource, ink: Ink) -> Rgba {
        super::draw(&Blocks, &[], t, ink).unwrap()
    }

    fn source(text: &str) -> TextSource {
        TextSource {
            uid: None,
            channels: Default::default(),
            text: text.into(),
            font_url: String::new(),
            size: 0.5,
            auto_size: true,
            auto_padding: [0.125, 0.125],
            letter_spacing: 0.0,
            line_spacing: 1.0,
            horizontal_alignment: 0,
            vertical_alignment: 1,
            offset: [0.0, 0.0],
            foreground: [1.0, 0.5, 0.0],
            background: [0.0; 3],
            background_opacity: 0.0,
            opacity: 1.0,
            resolution_override: 1,
            manual_resolution: [256, 256],
        }
    }

    /// The bounds (x0, y0, x1, y1) of texels where `inked` holds.
    fn bounds(image: &Rgba, inked: impl Fn([f32; 4]) -> bool) -> (u32, u32, u32, u32) {
        let mut b = (u32::MAX, u32::MAX, 0, 0);
        for y in 0..image.height {
            for x in 0..image.width {
                if inked(image.px[(y * image.width + x) as usize]) {
                    b = (b.0.min(x), b.1.min(y), b.2.max(x), b.3.max(y));
                }
            }
        }
        b
    }

    #[test]
    fn auto_sized_text_fills_the_padded_width_and_is_centred() {
        let image = draw(&source("HHHH"), Ink::Mask);
        assert_eq!((image.width, image.height), (256, 256));
        // the advance fills the 192 texels inside the padding: 80 texels per em, the ink a side bearing in
        let (x0, y0, x1, y1) = bounds(&image, |p| p[0] > 0.5);
        assert_eq!((x0, x1 + 1), (32 + 8, 32 + 192 - 8));
        // up and down, the typographic ascender to descender centred: H stands on the baseline it gives
        let baseline = 128.0 + (ASCENDER + DESCENDER) * 0.5 * 80.0;
        assert_eq!((y0, y1 + 1), ((baseline - 0.7 * 80.0) as u32, baseline as u32));
    }

    #[test]
    fn the_line_box_is_centred_not_the_ink() {
        // the same advance gives the same size, so the same baseline whatever the letters' heights
        let (_, _, _, tall) = bounds(&draw(&source("HHHH"), Ink::Mask), |p| p[0] > 0.5);
        let (_, _, _, short) = bounds(&draw(&source("xxxx"), Ink::Mask), |p| p[0] > 0.5);
        assert_eq!(tall, short);
    }

    #[test]
    fn a_mask_is_opaque_grey_and_colour_keeps_the_coverage_in_alpha() {
        let mask = draw(&source("H"), Ink::Mask);
        assert!(mask.px.iter().all(|p| p[3] == 1.0 && p[0] == p[1] && p[1] == p[2]));
        assert!(mask.px.iter().any(|p| p[0] == 1.0) && mask.px.iter().any(|p| p[0] == 0.0));

        let colour = draw(&source("H"), Ink::Colour);
        let full = colour.px.iter().find(|p| p[3] == 1.0).unwrap();
        assert!((full[0] - 1.0).abs() < 1e-6 && full[2] == 0.0);
        // linear 0.5 stored sRGB-encoded
        assert!((full[1] - texturecraft_texel::linear_to_srgb(0.5)).abs() < 1e-6);
        assert!(colour.px.iter().any(|p| p[3] == 0.0));
    }

    #[test]
    fn without_auto_size_the_size_is_a_share_of_the_height_per_em() {
        let mut small = source("H");
        small.auto_size = false;
        small.size = 0.25;
        let mut large = small.clone();
        large.size = 0.5;
        let height = |t: &TextSource| {
            let (_, y0, _, y1) = bounds(&draw(t, Ink::Mask), |p| p[0] > 0.5);
            (y1 - y0) as f32
        };
        let ratio = height(&large) / height(&small);
        assert!((ratio - 2.0).abs() < 0.1, "{ratio}");
    }

    #[test]
    fn a_text_larger_than_the_renderer_draws_is_scaled_up() {
        let mut t = source("H");
        t.auto_size = false;
        t.size = 0.5;
        let full = draw(&t, Ink::Mask);
        // drawn at 64 texels per em and scaled up twice: the same ink to within a texel
        struct Small;
        impl TextRenderer for Small {
            fn layout(&self, font: &[u8], text: &str) -> Result<TextLayout, String> {
                Blocks.layout(font, text)
            }
            fn draw(&self, font: &[u8], text: &str, px: f32) -> Result<TextCoverage, String> {
                Blocks.draw(font, text, px)
            }
            fn sizes(&self) -> (f32, f32) {
                (8.0, 64.0)
            }
        }
        let scaled = super::draw(&Small, &[], &t, Ink::Mask).unwrap();
        let (a, b) = (bounds(&full, |p| p[0] > 0.5), bounds(&scaled, |p| p[0] > 0.5));
        assert!(a.0.abs_diff(b.0) <= 1 && a.1.abs_diff(b.1) <= 1 && a.2.abs_diff(b.2) <= 1 && a.3.abs_diff(b.3) <= 1, "{a:?} {b:?}");
    }

    #[test]
    fn without_a_renderer_the_text_is_not_drawn() {
        let images = ProjectImages::none();
        assert!(load(&images, &source("H"), Ink::Mask, None).is_err());
    }
}
