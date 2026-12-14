//! The import's text renderer: text sources drawn with the paint crate's text renderer.

use texturecraft_import::text_source::{TextCoverage, TextLayout, TextRenderer};
use texturecraft_paint::text::{MAX_TEXELS_PER_EM, MIN_TEXELS_PER_EM, measure_text, render_text_in_layout, typo_extent};

/// Draws text sources with [`texturecraft_paint::text`].
pub struct PaintText;

impl TextRenderer for PaintText {
    fn layout(&self, font: &[u8], text: &str) -> Result<TextLayout, String> {
        let (width, height) = measure_text(font, 0, text)?;
        let (ascender, descender) = typo_extent(font, 0)?;
        Ok(TextLayout { width, height, ascender, descender })
    }

    fn draw(&self, font: &[u8], text: &str, px: f32) -> Result<TextCoverage, String> {
        let (image, corner) = render_text_in_layout(font, 0, text, px)?;
        Ok(TextCoverage { width: image.width, height: image.height, coverage: image.coverage, left: corner.left, baseline: corner.baseline })
    }

    fn sizes(&self) -> (f32, f32) {
        (MIN_TEXELS_PER_EM, MAX_TEXELS_PER_EM)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layout_lies_where_the_ink_is_drawn() {
        let font = epaint_default_fonts::HACK_REGULAR;
        let layout = PaintText.layout(font, "H").unwrap();
        let drawn = PaintText.draw(font, "H", 100.0).unwrap();

        assert!(layout.width > 0.3 && layout.ascender > 0.5 && layout.descender < 0.0, "{layout:?}");
        // H's ink starts a little after the layout's left edge and ends on the baseline
        let inked = |x: usize, y: usize| drawn.coverage[y * drawn.width as usize + x] > 127;
        let rows: Vec<usize> = (0..drawn.height as usize).filter(|&y| (0..drawn.width as usize).any(|x| inked(x, y))).collect();
        let columns: Vec<usize> = (0..drawn.width as usize).filter(|&x| (0..drawn.height as usize).any(|y| inked(x, y))).collect();
        let (first_column, last_row) = (columns[0] as f32, (rows[rows.len() - 1] + 1) as f32);
        assert!(first_column > drawn.left && first_column - drawn.left < 0.2 * 100.0, "{first_column} {}", drawn.left);
        assert!((last_row - drawn.baseline).abs() <= 1.0, "{last_row} {}", drawn.baseline);
    }
}
