//! Walking a stroke on its view ([`Stroke::stepped_on_view`]): the pen goes straight from sample to sample on the view,
//! and each stamp alone says how far the next one lies.
//!
//! The step, `spacing × diameter` along the surface, is measured on the tangent plane at the last stamp and laid out on
//! the view; whatever the pen crosses before the next stamp does not count. So a surface turned away from the view takes
//! its stamps as close along it as one facing the view, while a step in depth (a rim, the walls of a hole smaller than
//! the step, a silhouette) lays none for its depth.
//!
//! A pen put down beside the model steps from there on too, and lays its first stamp at the first of these steps that
//! meets the model, not where it comes onto it. They are as long as at the depth where it does, measured across the view
//! (measured on six projects: strokes that only skim an outline leave nothing, and most others start where this says).

use texturecraft_geom::glam::{Vec2, Vec3};

use super::{PickCtx, Stamp, Stroke, SurfaceHit, pick_moved};

/// Least cosine between the surface's normal and the view's ray a step is measured with: a steeper surface counts as
/// this steep, as its plane says little about where the pen goes next (measured on seven projects: with 0.3 the strokes
/// down a steep horn ran short of the reference's shape, with 0.1 they fill it).
const MIN_FACING: f32 = 0.1;
/// Shortest step on the view, in pixels: bounds the stamps between two samples.
const MIN_STEP_PX: f32 = 0.05;
/// Most steps one stroke walks, laid or off the model (a guard against samples far off the view); it lays nothing after.
const MAX_STEPS: u32 = 1 << 20;
/// Shortest step in world units.
const MIN_STEP_WORLD: f32 = 1e-6;

/// Where a walk on the view stands.
#[derive(Clone, Copy, Debug)]
pub(super) struct ViewWalk {
    /// The last sample, in pixels.
    at: Vec2,
    /// World units along the surface left to the next stamp; until the pen first meets the model, the pixels it went.
    left: f32,
    /// The hit under the last stamp, or where the pen came onto the model; `None` until then.
    stamp: Option<SurfaceHit>,
    /// Steps walked so far.
    steps: u32,
}

/// World-space movement across the view, at the depth of `pos`, for one pixel along `along` (pixels, y down).
fn across_view(ctx: &PickCtx, along: Vec2, pos: Vec3) -> Vec3 {
    let forward = ctx.camera.forward();
    let right = forward.cross(ctx.camera.up()).normalize_or(Vec3::X);
    let up = right.cross(forward);
    let depth = if ctx.camera.ortho { ctx.camera.distance } else { (pos - ctx.camera.eye()).dot(forward) };
    let height = 2.0 * depth.max(1e-6) * (ctx.camera.fov.to_radians() * 0.5).tan();
    (right * along.x - up * along.y) * (height / ctx.viewport.y.max(1.0))
}

/// `across` (a movement across the view) carried along the view's rays onto the tangent plane at `hit`.
fn along_surface(ctx: &PickCtx, across: Vec3, hit: &SurfaceHit) -> Vec3 {
    let forward = ctx.camera.forward();
    let ray = if ctx.camera.ortho { forward } else { (hit.pos - ctx.camera.eye()).normalize_or(forward) };
    let facing = ray.dot(hit.nrm);
    let facing = if facing.abs() < MIN_FACING { MIN_FACING.copysign(facing) } else { facing };
    across - ray * (across.dot(hit.nrm) / facing)
}

impl Stroke {
    /// This stroke with its stamps stepped on the view, as the app the imported projects come from lays them, instead of
    /// along the straight line in space between the samples' hits. Where the pen leaves the model the walk goes on
    /// and lays nothing; a stamp lies where the view sees the model under it.
    pub fn stepped_on_view(mut self) -> Stroke {
        self.on_view = true;
        self
    }

    /// The stamps from the last sample to `screen`.
    pub(super) fn walk_view(&mut self, ctx: &PickCtx, screen: Vec2, pressure: f32, stamps: &mut Vec<Stamp>) {
        if !screen.is_finite() {
            return;
        }
        let ViewWalk { mut at, mut left, stamp, mut steps } = match self.view {
            Some(walk @ ViewWalk { stamp: Some(_), .. }) => walk,
            before => {
                let stamp = pick_moved(ctx, screen, self.moved.as_ref());
                match (before, stamp) {
                    // the pen comes onto the model: its steps count from where it was put down, at the depth met here
                    (Some(ViewWalk { at, left: gone, steps, .. }), Some(hit)) => {
                        let per_px = across_view(ctx, (screen - at).normalize_or(Vec2::X), hit.pos).length();
                        let step = self.step(self.radius_at(ctx, hit.pos, pressure));
                        ViewWalk { at, left: step - (gone * per_px) % step, stamp, steps }
                    }
                    (None, Some(hit)) => {
                        let left = self.stamp_on_view(ctx, hit, pressure, stamps);
                        self.view = Some(ViewWalk { at: screen, left, stamp, steps: 0 });
                        return;
                    }
                    (_, None) => {
                        let gone = before.map_or(0.0, |walk| walk.left + walk.at.distance(screen));
                        self.view = Some(ViewWalk { at: screen, left: gone, stamp, steps: 0 });
                        return;
                    }
                }
            }
        };
        let Some(mut from) = stamp else { return };

        let Some(along) = (screen - at).try_normalize() else { return };
        while steps < MAX_STEPS {
            steps += 1;
            let across = across_view(ctx, along, from.pos);
            // up to the first stamp the steps count across the view, whatever the surface's tilt where the pen came onto it
            let per_px = if self.count == 0 { across } else { along_surface(ctx, across, &from) }.length();
            let step_px = left / per_px;
            let rest = screen.distance(at);
            if step_px > rest || step_px.is_nan() {
                left -= rest * per_px;
                break;
            }
            at += along * step_px;
            left = match pick_moved(ctx, at, self.moved.as_ref()) {
                Some(hit) => {
                    let direction = along_surface(ctx, across_view(ctx, along, hit.pos), &hit);
                    self.last_direction = direction.try_normalize().or(self.last_direction);
                    from = hit;
                    self.stamp_on_view(ctx, hit, pressure, stamps)
                }
                // off the model: the same step again
                None => self.step(self.radius_at(ctx, from.pos, pressure)),
            };
            let shortest = MIN_STEP_PX * along_surface(ctx, across_view(ctx, along, from.pos), &from).length();
            left = left.max(shortest);
        }
        self.view = Some(ViewWalk { at: screen, left: if left.is_finite() { left.max(0.0) } else { 0.0 }, stamp: Some(from), steps });
    }

    /// Lays a stamp at `hit`; the step to the next one, which follows the size it got.
    fn stamp_on_view(&mut self, ctx: &PickCtx, hit: SurfaceHit, pressure: f32, stamps: &mut Vec<Stamp>) -> f32 {
        let radius = self.radius_at(ctx, hit.pos, pressure);
        let stamp = self.stamp(ctx, &hit, radius, pressure, false);
        let step = self.step(if self.random.is_some() { stamp.radius } else { radius });
        stamps.push(stamp);
        step
    }

    fn step(&self, radius: f32) -> f32 {
        (self.settings.spacing * 2.0 * radius).max(MIN_STEP_WORLD)
    }
}

#[cfg(test)]
mod tests {
    use texturecraft_geom::glam::Mat4;
    use texturecraft_geom::{Bvh, Mesh, OrbitCamera, primitives};

    use super::*;
    use crate::brush::BrushSettings;

    const RADIUS: f32 = 0.05;
    const SPACING: f32 = 0.5;
    const STEP: f32 = SPACING * 2.0 * RADIUS;

    /// Looks straight down −z; the view is `2 · 5 · tan 20°` high.
    fn camera(ortho: bool) -> OrbitCamera {
        let mut camera = OrbitCamera { ortho, ..OrbitCamera::default() };
        camera.set_angles(0.0, 0.0);
        camera
    }

    /// Quads 2 high, each from one `[x, z]` to another.
    fn walls(quads: &[([f32; 2], [f32; 2])]) -> Mesh {
        let mut all = quads.iter().map(|(from, to)| {
            let mut quad = primitives::plane(2.0, 1);
            for p in &mut quad.positions {
                let t = p.x * 0.5 + 0.5;
                *p = Vec3::new(from[0] + (to[0] - from[0]) * t, -p.z, from[1] + (to[1] - from[1]) * t);
            }
            quad.normals.fill(Vec3::new(from[1] - to[1], 0.0, to[0] - from[0]).normalize());
            quad
        });
        let mut mesh = all.next().unwrap();
        all.for_each(|quad| mesh.append(&quad));
        mesh
    }

    /// The stamps of a stroke over the pixels `xs` across the middle of a 1000 pixel view.
    fn drag(mesh: &Mesh, camera: &OrbitCamera, on_view: bool, xs: impl IntoIterator<Item = f32>) -> Vec<Stamp> {
        let bvh = Bvh::new(mesh);
        let ctx = PickCtx { mesh, bvh: &bvh, camera, viewport: Vec2::splat(1000.0) };
        let mut stroke = Stroke::new(&BrushSettings { spacing: SPACING, ..BrushSettings::default() }, mesh);
        stroke.radius = RADIUS;
        if on_view {
            stroke = stroke.stepped_on_view();
        }
        xs.into_iter().flat_map(|x| stroke.add(&ctx, Vec2::new(x, 500.0), 1.0)).collect()
    }

    #[test]
    fn a_surface_turned_from_the_view_takes_its_stamps_a_step_apart_along_it() {
        // 0, 45, 63 and 79 degrees
        for depth in [0.0, 1.0, 2.0, 5.0] {
            let mesh = walls(&[([-1.0, depth], [1.0, -depth])]);
            for ortho in [true, false] {
                let stamps = drag(&mesh, &camera(ortho), true, [400.0, 600.0]);
                assert!(stamps.len() > 5, "{} stamps", stamps.len());
                for pair in stamps.windows(2) {
                    let apart = pair[0].center.distance(pair[1].center);
                    assert!((apart / STEP - 1.0).abs() < 0.06, "depth {depth}, ortho {ortho}: {apart} apart for {STEP}");
                }
            }
        }
    }

    #[test]
    fn a_step_in_depth_lays_no_stamps_for_its_depth() {
        let flat = walls(&[([-1.0, 0.0], [1.0, 0.0])]);
        let step = walls(&[([-1.0, 0.0], [0.0, 0.0]), ([0.0, 0.0], [0.0, -1.0]), ([0.0, -1.0], [1.0, -1.0])]);
        let (camera, pen) = (camera(true), || (0..=40).map(|i| 300.0 + 10.0 * i as f32));
        let (level, over) = (drag(&flat, &camera, true, pen()), drag(&step, &camera, true, pen()));
        assert_eq!(over.len(), level.len());
        assert!(over.iter().all(|s| s.center.z > -1e-3 || s.center.z < -0.999), "every stamp lies on one of the two levels");
        assert!(drag(&step, &camera, false, pen()).len() > level.len() + 10, "the walk in space counts the depth");
    }

    #[test]
    fn how_often_the_pen_is_sampled_does_not_matter() {
        let mesh = walls(&[([-1.0, 1.0], [1.0, -1.0])]);
        let camera = camera(true);
        let (one, many) = (drag(&mesh, &camera, true, [400.0, 600.0]), drag(&mesh, &camera, true, (0..=200).map(|i| 400.0 + i as f32)));
        assert_eq!(one.len(), many.len());
        assert!(one.iter().zip(&many).all(|(a, b)| a.center.distance(b.center) < 1e-3));
    }

    #[test]
    fn off_the_model_the_walk_goes_on_and_lays_nothing() {
        let whole = walls(&[([-1.0, 0.0], [1.0, 0.0])]);
        let split = walls(&[([-1.0, 0.0], [-0.12, 0.0]), ([0.12, 0.0], [1.0, 0.0])]);
        let camera = camera(true);
        let across: Vec<Vec3> = drag(&whole, &camera, true, [300.0, 700.0]).iter().map(|s| s.center).collect();
        let expected: Vec<Vec3> = across.into_iter().filter(|c| c.x.abs() > 0.12).collect();
        let stamps = drag(&split, &camera, true, [300.0, 500.0, 700.0]);
        assert_eq!(stamps.len(), expected.len());
        assert!(stamps.iter().zip(&expected).all(|(s, e)| s.center.distance(*e) < 1e-3));
        assert!(drag(&split, &camera, true, [495.0, 505.0]).is_empty(), "a stroke in the gap lays nothing");
    }

    #[test]
    fn a_pen_put_down_beside_the_model_counts_its_steps_from_there() {
        let camera = camera(true);
        let px = 2.0 * camera.distance * (camera.fov.to_radians() * 0.5).tan() / 1000.0;
        let edge = 500.0 - 0.5 / px;
        // facing the view, and 63 degrees from it
        for depth in [0.0, 1.0] {
            let mesh = walls(&[([-0.5, depth], [0.5, -depth])]);
            // put down 1.3 and 2.6 steps before the model: the first stamps lie 0.7 and 0.4 steps in
            for (before, first) in [(1.3, 0.7), (2.6, 0.4)] {
                let pen = |until: f32| {
                    let from = edge - before * STEP / px;
                    let samples = 200;
                    (0..=samples).map(move |i| from + (edge + until * STEP / px - from) * i as f32 / samples as f32)
                };
                let stamps = drag(&mesh, &camera, true, pen(4.0));
                let into = (stamps.first().unwrap().center.x + 0.5) / STEP;
                assert!((into - first).abs() < 0.02, "depth {depth}: {into} steps in for {first}");
                assert!(drag(&mesh, &camera, true, pen(first - 0.1)).is_empty(), "a stroke that skims the model lays nothing");
                // the same with few samples
                let few = drag(&mesh, &camera, true, [edge - before * STEP / px, edge + 4.0 * STEP / px]);
                assert!(((few[0].center.x + 0.5) / STEP - first).abs() < 0.02);
            }
        }
    }

    #[test]
    fn a_moved_pen_meets_the_surface_that_lies_there() {
        // the left half at z 0, the right at −1
        let mesh = walls(&[([-1.0, 0.0], [0.0, 0.0]), ([0.0, -1.0], [1.0, -1.0])]);
        let (bvh, camera) = (Bvh::new(&mesh), camera(true));
        let ctx = PickCtx { mesh: &mesh, bvh: &bvh, camera: &camera, viewport: Vec2::splat(1000.0) };
        let mirror = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        let pen = || Stroke::new(&BrushSettings { spacing: SPACING, ..BrushSettings::default() }, &mesh).stepped_on_view();
        let walk = |mut pen: Stroke| [350.0, 450.0].into_iter().flat_map(|x| pen.add(&ctx, Vec2::new(x, 500.0), 1.0)).collect::<Vec<Stamp>>();
        let (own, moved) = (walk(pen()), walk(pen().moved_by(mirror).unwrap()));
        assert_eq!(own.len(), moved.len());
        for (a, b) in own.iter().zip(&moved) {
            assert!(a.center.z.abs() < 1e-4 && (b.center.z + 1.0).abs() < 1e-4, "{} and {}", a.center, b.center);
            assert!((a.center.x - b.center.x).abs() < 1e-3, "given in the unmoved pen's frame");
        }
        assert!(pen().moved_by(Mat4::ZERO).is_none(), "no way back");
    }

    #[test]
    fn an_edge_on_surface_and_wild_samples_end() {
        // seen at 89.9 degrees
        let mesh = walls(&[([-0.001, 0.6], [0.001, -0.6])]);
        assert!(drag(&mesh, &camera(true), true, [499.9, 500.1, f32::NAN, 1e9, f32::INFINITY, 500.0]).len() < 100);
    }
}
