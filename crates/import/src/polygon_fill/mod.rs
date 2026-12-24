//! The original's polygon fill (picks of triangles, polygons, connected pieces or UV islands, by click or dragged
//! rectangle) as pixels of a paint effect, as TextureCraft's own polygon fill tool leaves them. The file stores the
//! hits, not the triangles: [`pick`] resolves each on the set's mesh ([`geometry::SetGeometry`]); [`runs`] collects the
//! value each hit writes and the triangles it covers, in order (later hits paint over earlier ones); [`FillJob::paint`]
//! lays them into the effect's pixels at full coverage on every texel a picked triangle covers in UV space.

pub mod geometry;
pub mod pick;

use std::collections::BTreeSet;

use texturecraft_core::{Channel, LayerId};
use texturecraft_geom::{Mesh, triangle_texels};
use texturecraft_import_reader::blockers::Blocker;
use texturecraft_import_reader::model::{PolygonFillEffect, StrokeView};
use texturecraft_texel::{TileImage, to_u16};

use crate::status::Status;
use geometry::SetGeometry;

/// One value and the mesh triangles it is written on.
#[derive(Debug, Clone, PartialEq)]
pub struct FillRun {
    /// The hits' `color` (a grey in masks: its first component).
    pub color: [f32; 3],
    /// Mesh triangle indices.
    pub triangles: BTreeSet<u32>,
}

/// The runs of one polygon fill and how exactly they reproduce it.
#[derive(Debug, Clone, PartialEq)]
pub struct FillRuns {
    pub runs: Vec<FillRun>,
    pub status: Status,
}

impl FillRuns {
    /// True when the picks resolved and cover no triangle at all (the original saves zero-width rectangles for clicks
    /// with a little mouse jitter): the fill writes nothing.
    pub fn picks_nothing(&self) -> bool {
        self.status.is_computable() && self.runs.iter().all(|r| r.triangles.is_empty())
    }
}

/// Resolves the fill's hits on `geometry` (`None`: the set's mesh is not available). Consecutive hits writing the same
/// value share a run.
pub fn runs(geometry: Option<&SetGeometry>, fill: &PolygonFillEffect) -> FillRuns {
    let Some(geometry) = geometry else {
        let why = Blocker::feature("polygon-fill-without-mesh", "polygon fill without the set's mesh");
        return FillRuns { runs: Vec::new(), status: Status::not_computable(why) };
    };
    let mut status = Status::Exact;
    if fill.unread > 0 {
        status.and(&Status::not_computable(Blocker::feature("polygon-fill-unread-picks", format!("polygon fill: {} picks not read", fill.unread))));
    }
    let mut runs: Vec<FillRun> = Vec::new();
    for hit in &fill.hits {
        if hit.view == StrokeView::Uv && hit.duplicate_count > 0 {
            // the original adds symmetry copies to 2D-view picks too; found in 3D by each picked triangle's centroid (two
            // projects with mirror copies: base colour 3.55 to 1.51 and 5.17 to 2.19 steps), not known to be its rule
            status.and(&Status::approximated("polygon fill picked in the 2D view with symmetry: copies by the picked triangles' centroids in 3D"));
        }
        let picked = match pick::pick(geometry, hit) {
            Ok(p) => p,
            Err(e) => {
                status.and(&Status::not_computable(Blocker::feature("polygon-fill-pick", format!("polygon fill pick: {e:?}"))));
                continue;
            }
        };
        let color = hit.color.map(|v| if v.is_finite() { v } else { 0.0 });
        if runs.last().is_none_or(|r| r.color != color) {
            runs.push(FillRun { color, triangles: BTreeSet::new() });
        }
        let Some(run) = runs.last_mut() else { continue };
        for (p, tris) in picked {
            if let Some(part) = geometry.parts.get(p) {
                run.triangles.extend(tris.iter().map(|t| (part.first as u32).saturating_add(*t)));
            }
        }
    }
    FillRuns { runs, status }
}

/// What a polygon fill paints: the paint effect `effect` gets `runs`, laid over each other in order.
#[derive(Debug, Clone, PartialEq)]
pub struct FillJob {
    pub effect: LayerId,
    /// `None` for a paint effect in a mask; the channel of a content paint effect.
    pub channel: Option<Channel>,
    pub runs: Vec<FillRun>,
    /// The layer's path, for the report.
    pub label: String,
    /// Laid into the effect's replay job before its step `k` (a mask group's polygon fills at their place among its
    /// strokes, see [`crate::replay::ReplayJob::laid`]) instead of being the effect's only pixels.
    pub before_step: Option<usize>,
}

impl FillJob {
    /// The effect's pixels (value, coverage; premultiplied) at `width` x `height`: every texel a picked triangle of
    /// material `material` covers in UV space gets its run's value at full coverage, later runs over earlier ones. Where
    /// UVs overlap, a picked triangle paints its texels whichever triangle lies over it (a G-buffer keeps one triangle per
    /// texel, and layered shells with the same UVs would lose their picks). A mask takes the grey (the colour's first
    /// component), a content channel the colour as stored (a one-value channel its mean). `None` when nothing is covered.
    pub fn paint(&self, mesh: &Mesh, material: usize, width: u32, height: u32) -> Option<TileImage> {
        let comps = self.channel.map_or(1, Channel::components);
        let (width, height) = (width.max(1), height.max(1));
        let mut image = TileImage::new(width, height, comps + 1);
        let slot: Vec<std::ops::Range<u32>> = mesh.submeshes.iter().filter(|s| s.material == material).map(|s| s.start / 3..(s.start + s.count) / 3).collect();
        let mut any = false;
        for run in &self.runs {
            let v = match self.channel {
                None => [run.color[0]; 3],
                // content polygon fills paint base colour, a colour channel
                Some(c) => crate::channels::uniform_value(c, None, run.color),
            };
            let mut px: Vec<u16> = v.iter().take(comps).map(|x| to_u16(x.clamp(0.0, 1.0))).collect();
            px.push(u16::MAX);
            for t in run.triangles.iter().filter(|t| slot.iter().any(|r| r.contains(t))) {
                triangle_texels(mesh, *t as usize, width, height, |x, y| {
                    image.set(x, y, &px);
                    any = true;
                });
            }
        }
        any.then_some(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Vec2, Vec3};
    use texturecraft_geom::{Mesh, SubMesh};
    use texturecraft_import_reader::model::{DecalHit, EffectHeader, HitGranularity, HitShape};
    use texturecraft_texel::from_u16;

    /// One quad over the whole UV square (two triangles, one polygon) and a second part outside it.
    fn mesh() -> Mesh {
        let mut m = Mesh { materials: vec!["m".into()], ..Mesh::default() };
        m.positions = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.0)];
        m.normals = vec![Vec3::Z; 4];
        m.uvs = vec![Vec2::new(0.0, 1.0), Vec2::new(1.0, 1.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 0.0)];
        m.indices = vec![0, 1, 2, 0, 2, 3];
        m.submeshes = vec![SubMesh { name: "quad".into(), material: 0, start: 0, count: 6 }];
        m
    }

    fn click(q: [f32; 2], grey: f32, granularity: HitGranularity) -> DecalHit {
        DecalHit {
            uid: None,
            shape: HitShape::Point(q),
            color: [grey; 3],
            granularity,
            view: StrokeView::Uv,
            proj_view_inv: [0.0; 16],
            duplicate_count: 0,
            duplicate_matrix: [0.0; 16],
            paint_through: false,
            collision: None,
            occlusion_culling: None,
        }
    }

    fn fill(hits: Vec<DecalHit>) -> PolygonFillEffect {
        PolygonFillEffect { header: EffectHeader::default(), hits, unread: 0 }
    }

    #[test]
    fn hits_become_runs_and_later_ones_paint_over_earlier_ones() {
        let m = mesh();
        let g = SetGeometry::new(&m, 0, &[vec![true, false]]);
        // white on the whole polygon, then black on its lower-right triangle (the file's UV, V up)
        let f = fill(vec![click([0.5, 0.5], 1.0, HitGranularity::Polygon), click([0.9, 0.1], 0.0, HitGranularity::Triangle)]);
        let r = runs(Some(&g), &f);
        assert!(r.status.is_exact());
        assert_eq!(r.runs.len(), 2);
        assert_eq!(r.runs[0].triangles, BTreeSet::from([0, 1]));
        assert_eq!(r.runs[1].triangles, BTreeSet::from([0]));
        let job = FillJob { effect: LayerId(5), channel: None, runs: r.runs, label: String::new(), before_step: None };
        let img = job.paint(&m, 0, 16, 16).unwrap();
        // texel rows run top → bottom like glTF v: the file's lower right (u 0.9, V 0.1) is texel (14, 14)
        let at = |x: u32, y: u32| img.get(x, y).iter().take(2).map(|v| from_u16(*v)).collect::<Vec<_>>();
        assert_eq!(at(14, 14), [0.0, 1.0]);
        assert_eq!(at(1, 1), [1.0, 1.0]);
    }

    #[test]
    fn a_picked_triangle_under_another_on_the_same_uvs_still_paints() {
        // a second shell on the same UVs (the quad twice): a UV G-buffer keeps one triangle per texel, the later one
        let mut m = mesh();
        m.indices = vec![0, 1, 2, 0, 2, 3, 0, 1, 2, 0, 2, 3];
        m.submeshes[0].count = 12;
        let only_first = FillRun { color: [1.0; 3], triangles: BTreeSet::from([0, 1]) };
        let job = FillJob { effect: LayerId(5), channel: None, runs: vec![only_first], label: String::new(), before_step: None };
        let img = job.paint(&m, 0, 8, 8).unwrap();
        for (x, y) in [(0, 0), (7, 7), (3, 5)] {
            assert_eq!(from_u16(img.get(x, y)[1]), 1.0, "({x},{y})");
        }
        // a triangle of another material paints nothing
        assert!(job.paint(&m, 1, 8, 8).is_none());
    }

    #[test]
    fn missing_mesh_unread_picks_and_empty_picks() {
        let m = mesh();
        let g = SetGeometry::new(&m, 0, &[]);
        assert!(!runs(None, &fill(vec![click([0.5, 0.5], 1.0, HitGranularity::Triangle)])).status.is_computable());
        let mut f = fill(Vec::new());
        f.unread = 2;
        assert!(!runs(Some(&g), &f).status.is_computable());
        let mut empty = click([0.5, 0.5], 1.0, HitGranularity::Triangle);
        empty.shape = HitShape::Rect([0.5, 0.1], [0.5, 0.9]);
        assert!(runs(Some(&g), &fill(vec![empty])).picks_nothing());
        // a click beside the mesh picks nothing and writes nothing
        let r = runs(Some(&g), &fill(vec![click([2.0, 2.0], 1.0, HitGranularity::Mesh)]));
        assert!(r.picks_nothing());
        let job = FillJob { effect: LayerId(1), channel: None, runs: r.runs, label: String::new(), before_step: None };
        assert!(job.paint(&m, 0, 8, 8).is_none());
        // an unknown granularity is not computable
        assert!(!runs(Some(&g), &fill(vec![click([0.5, 0.5], 1.0, HitGranularity::Other(7))])).status.is_computable());
    }
}
