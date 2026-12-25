//! A stencil a stroke paints through: a grey image laid on the view. Once the stroke's stamps are laid, its coverage at
//! each texel is multiplied by the stencil where that texel's surface point lies on the view
//! ([`crate::StrokeCanvas::scale`]), so the stencil limits the stroke as a whole, not each stamp.

use std::sync::Arc;

use rayon::prelude::*;
use texturecraft_core::rules::MEASURED_GRAPH_FOOTPRINT;
use texturecraft_geom::glam::{Mat3, Vec2, Vec3};

/// The stencil's grey and where it lies on the view.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewStencil {
    /// One value everywhere (inside and outside the image), or the image.
    grey: Grey,
    /// From the view's normalised device coordinates (−1..1, y up) to the image's (0..1, y up).
    to_image: Mat3,
}

#[derive(Clone, Debug, PartialEq)]
enum Grey {
    Uniform(f32),
    Image(StencilLevels),
}

/// A grey image (rows top first) and its halved copies down to one texel, shared by the strokes that paint through it.
#[derive(Clone, Debug, PartialEq)]
pub struct StencilLevels(Arc<[Level]>);

#[derive(Clone, Debug, PartialEq)]
struct Level {
    width: usize,
    height: usize,
    values: Arc<[f32]>,
}

impl StencilLevels {
    /// `width × height` greys with their halved copies; `None` when the sizes do not match.
    pub fn new(width: usize, height: usize, values: Arc<[f32]>) -> Option<StencilLevels> {
        if width == 0 || height == 0 || width.checked_mul(height) != Some(values.len()) {
            return None;
        }
        let mut levels = vec![Level { width, height, values }];
        while let Some(next) = levels.last().and_then(Level::halved) {
            levels.push(next);
        }
        Some(StencilLevels(levels.into()))
    }

    /// The grey at `(u, v)` (0..1, rows down) of a texel `footprint` image texels across.
    fn at(&self, u: f32, v: f32, footprint: f32) -> f32 {
        let last = self.0.len().saturating_sub(1);
        let level = if footprint > 1.0 { footprint.log2().min(last as f32) } else { 0.0 };
        let (fine, t) = (level.floor(), level.fract());
        let read = |i: usize| self.0.get(i).map_or(0.0, |l| l.at(u, v));
        let a = read(fine as usize);
        if t > 0.0 { a + (read(fine as usize + 1) - a) * t } else { a }
    }
}

impl Level {
    /// The image at half its size (each texel the mean of the four it covers); `None` for a single texel.
    fn halved(&self) -> Option<Level> {
        if self.width == 1 && self.height == 1 {
            return None;
        }
        let (width, height) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let at = |x: usize, y: usize| self.values.get(y.min(self.height - 1) * self.width + x.min(self.width - 1)).copied().map_or(0.0, unit);
        let mut values = vec![0.0; width * height];
        values.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                *v = (at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) + at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1)) * 0.25;
            }
        });
        Some(Level { width, height, values: values.into() })
    }

    /// The bilinear grey at `(u, v)` (0..1, rows down), fading to 0 past the border.
    fn at(&self, u: f32, v: f32) -> f32 {
        let (width, height) = (self.width, self.height);
        let (x, y) = (u * width as f32 - 0.5, v * height as f32 - 0.5);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let at = |a: f32, b: f32| -> f32 {
            if a < 0.0 || b < 0.0 || a >= width as f32 || b >= height as f32 {
                return 0.0;
            }
            self.values.get(b as usize * width + a as usize).copied().map_or(0.0, unit)
        };
        let top = at(x0, y0) * (1.0 - fx) + at(x0 + 1.0, y0) * fx;
        let bottom = at(x0, y0 + 1.0) * (1.0 - fx) + at(x0 + 1.0, y0 + 1.0) * fx;
        top * (1.0 - fy) + bottom * fy
    }
}

fn unit(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

impl ViewStencil {
    /// A grey image placed by `to_image` (column by column, from the view's normalised device coordinates to the
    /// image's 0..1 with y up); `None` when the matrix is not finite.
    pub fn image(levels: StencilLevels, to_image: [f32; 9]) -> Option<ViewStencil> {
        let to_image = Mat3::from_cols_array(&to_image);
        to_image.is_finite().then_some(ViewStencil { grey: Grey::Image(levels), to_image })
    }

    /// A stencil of one grey everywhere.
    pub fn uniform(value: f32) -> ViewStencil {
        ViewStencil { grey: Grey::Uniform(unit(value)), to_image: Mat3::IDENTITY }
    }

    /// What the stencil lets through at the view's normalised device coordinates `ndc` (y up), for a texel whose
    /// neighbours lie `steps` from it on the view (along its row and its column): the image's grey there, 0 outside it.
    /// Where a step passes over several image texels the grey comes from the image's halved copies, as sharp as the
    /// original reads a minified graph ([`MEASURED_GRAPH_FOOTPRINT`]; measured on a project painted through 14 photo
    /// stencils up to 6K: from the full image alone, at the step's own level and at 0.35x the step, all further off).
    pub fn at(&self, ndc: Vec2, steps: [Vec2; 2]) -> f32 {
        let levels = match &self.grey {
            Grey::Uniform(v) => return *v,
            Grey::Image(levels) => levels,
        };
        let p = self.to_image * Vec3::new(ndc.x, ndc.y, 1.0);
        // the image's rows run down
        let (u, v) = (p.x, 1.0 - p.y);
        if !((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v)) {
            return 0.0;
        }
        let size = levels.0.first().map_or(Vec2::ONE, |l| Vec2::new(l.width as f32, l.height as f32));
        let [a, b] = steps.map(|s| ((self.to_image * Vec3::new(s.x, s.y, 0.0)).truncate() * size).length());
        levels.at(u, v, a.max(b) * MEASURED_GRAPH_FOOTPRINT)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The steps of a texel no bigger than the image's.
    const STILL: [Vec2; 2] = [Vec2::ZERO; 2];

    #[test]
    fn the_image_is_read_through_its_matrix_with_rows_down() {
        // top half white, bottom half black, spanning the view
        let values: Arc<[f32]> = Arc::from(vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        let levels = StencilLevels::new(2, 4, values).unwrap();
        let s = ViewStencil::image(levels, [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.5, 1.0]).unwrap();
        assert!(s.at(Vec2::new(0.0, 0.5), STILL) > 0.99, "the top of the view reads the image's top rows");
        assert!(s.at(Vec2::new(0.0, -0.5), STILL) < 0.01);
        assert_eq!(s.at(Vec2::new(0.0, 2.5), STILL), 0.0, "nothing outside the image");
        assert_eq!(s.at(Vec2::new(f32::NAN, 0.0), STILL), 0.0);
        // a uniform stencil lets its value through everywhere
        assert_eq!(ViewStencil::uniform(0.4).at(Vec2::new(9.0, 9.0), STILL), 0.4);
        assert!(StencilLevels::new(2, 2, Arc::from(vec![0.0; 3])).is_none());
    }

    #[test]
    fn a_minified_image_is_read_from_its_halved_copies() {
        // black and white columns one texel wide, spanning the view
        let values: Arc<[f32]> = (0..64 * 64).map(|i| (i % 2) as f32).collect();
        let s = ViewStencil::image(StencilLevels::new(64, 64, values).unwrap(), [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.5, 1.0]).unwrap();
        // the centre of column 33 (a view is 2 across, a texel 1/32)
        let at = Vec2::new(1.5 / 32.0, 0.0);
        let read = |texels: f32| s.at(at, [Vec2::new(texels / 32.0, 0.0), Vec2::new(0.0, 1.0 / 32.0)]);
        assert!(read(1.0) > 0.99, "a texel as big as the image's reads it as it is: {}", read(1.0));
        assert!((read(4.0) - 0.5).abs() < 0.01, "one passing over four columns reads their mean: {}", read(4.0));
        assert!(read(2.5) > 0.5 && read(2.5) < 0.95, "between the two in between: {}", read(2.5));
        // the longer of the two steps counts
        let across = s.at(at, [Vec2::new(0.0, 0.0), Vec2::new(4.0 / 32.0, 0.0)]);
        assert_eq!(across, read(4.0));
    }
}
