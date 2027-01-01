//! # texturecraft-paint
//!
//! The brush engine. A [`Stroke`] turns pointer samples into world-space [`Stamp`]s (picking,
//! lazy mouse, spacing along the surface, jitter hashed per stamp or drawn from the stroke's seed
//! ([`jitter`]), symmetry); [`raster::rasterize`] accumulates them into a texture-space stroke alpha
//! over the UV G-buffer, hiding surfaces the camera can't see ([`EyeDepth`]), optionally through a
//! [`stencil`] on the view; [`commit`] blends the finished stroke into layer pixels. Clone and smudge
//! strokes carry channel values ([`pickup`]) instead of painting the tool's material.
//! [`path`] samples the Path tool's curves and lasso coverage, and curves on the mesh that strokes follow; [`ribbon`]
//! lays a brush's shape along such a curve as a band; [`particles`] runs the particles of recorded strokes for
//! their replay. [`alphas`] is the built-in library of procedural brush alphas and [`presets`] the built-in
//! brush presets; [`text`] draws text for text alphas and decals.
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

mod alpha_control;
mod alpha_option;
pub mod alpha_params;
pub mod alphas;
pub mod brush;
pub mod commit;
pub mod jitter;
pub mod particles;
pub mod path;
pub mod pickup;
pub mod presets;
pub mod raster;
pub mod ribbon;
mod stamp_blending;
pub mod stamp_source;
pub mod stencil;
pub mod stroke;
pub mod text;
pub mod visibility;

pub use alpha_params::AlphaParams;
pub use brush::{Alignment, BrushAlpha, BrushSettings, FULL_TURN_DEGREES, MAX_RADIAL_COPIES, Shape, StampBlending, Symmetry, image_alpha, pressure_scale};
pub use commit::{ChannelTexels, CommitSource, Staging, TexelFn, commit_coverage, commit_layer, commit_layer_texels, commit_mask, commit_mask_texels};
pub use jitter::SeededJitter;
pub use path::{
    CurveSpot, Lasso, SpaceCurve, SpacePiece, spline, spline_segments, spline_segments_3d_stream, spline_segments_stream, spline_segments_with_corners,
    spline_with_corners,
};
pub use pickup::{CloneSource, PICKUP_SOURCE_REFUSED, Pickup, PickupMode, SmudgeLane, SmudgeSource, smudge_in_place};
pub use raster::{
    Facing, RasterCtx, Reach, StrokeCanvas, UvStamp, fill_coverage, fill_coverage_surfaces, fill_triangle_surfaces, fill_triangles, footprint, footprint_uv,
    footprint_uv_unclipped, non_owner_covers, placed_footprint, rasterize, rasterize_uv, rasterize_uv_smudge, rasterize_uv_unclipped, round_reach,
};
pub use ribbon::{Ribbon, RibbonTiling, rasterize_ribbon, rasterize_ribbon_at};
pub use stamp_source::StampSource;
pub use stencil::{StencilLevels, ViewStencil};
pub use stroke::{PickCtx, Stamp, Stroke, SurfaceHit, nearest_surface_filtered, pick, pick_beyond, pick_filtered, pick_from_moved};
pub use visibility::{DepthRaster, EyeDepth, screen_point};
