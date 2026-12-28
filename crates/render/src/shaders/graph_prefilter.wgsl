// Graph fills use the same graph-output mip chain and projection footprints as the CPU compositor.
fn graph_finite(value: f32) -> bool {
    return abs(value) <= 3.402823466e38;
}

// A graph's cooked output read through its mip chain, or an authored image read Bilinear HQ through a placed projection
// (ext.x 1, or 2 for an sRGB colour read on its linear levels; gpu_composite.rs placed_image_levels, graph_operation)
fn graph_prefilters(layer: Operation) -> bool {
    return layer.ids.y == IMAGE_SOURCE_OPCODE && layer.ext.x != 0u;
}

// How graph_image_sample reads `layer`'s image: 2 an sRGB colour's linear levels, its own texels linearized to match,
// else as it is stored
fn placed_image_read(layer: Operation) -> u32 {
    return layer.ext.x;
}

// The planes an atlas image of `encoding` keeps per texel (gpu_tile_pattern RgbaEncoding::planes)
fn image_plane_count(encoding: u32) -> u32 {
    return select(encoding, 1u, encoding >= 5u);
}

fn graph_uv_footprint(layer: Operation) -> f32 {
    if !graph_prefilters(layer) { return 0.0; }
    let scale = abs(layer.projection.zw);
    return max(scale.x, scale.y) / f32(max(udim_block_resolution(), 1u));
}

// A square texel `footprint` wide in image units, read at `uv`
fn graph_square_tap(uv: vec2<f32>, footprint: f32) -> GraphTap {
    return GraphTap(uv, footprint, vec2(footprint, 0.0), vec2(0.0, footprint));
}

// The texel's sides through the layer's UV placement (composite.wgsl transformed_uv)
fn graph_uv_tap(layer: Operation, uv: vec2<f32>) -> GraphTap {
    if !graph_prefilters(layer) { return graph_square_tap(uv, 0.0); }
    let step = 1.0 / f32(max(udim_block_resolution(), 1u));
    let turn = layer.projection.xy;
    let scale = layer.projection.zw * step;
    return GraphTap(uv, graph_uv_footprint(layer), turn * scale, vec2(-turn.y, turn.x) * scale);
}

fn graph_surface_axes(surface: Surface) -> GraphSurfaceAxes {
    let empty = GraphSurfaceAxes(vec3(0.0), vec3(0.0), 0.0);
    if !surface.valid { return empty; }

    let vertices = surface.triangle * 3u;
    let a = surface_vertices[vertices];
    let b = surface_vertices[vertices + 1u];
    let c = surface_vertices[vertices + 2u];
    let e1 = b.position.xyz - a.position.xyz;
    let e2 = c.position.xyz - a.position.xyz;
    let d1 = vec2(b.position.w - a.position.w, b.normal.w - a.normal.w);
    let d2 = vec2(c.position.w - a.position.w, c.normal.w - a.normal.w);
    let det = d1.x * d2.y - d2.x * d1.y;
    if !(abs(det) >= 1e-14 && graph_finite(det)) { return empty; }

    let size = vec2<f32>(max(params.source.xy, vec2(1u)));
    let across = (e1 * d2.y - e2 * d1.y) / (det * size.x);
    let down = (e2 * d1.x - e1 * d2.x) / (det * size.y);
    let span = sqrt(length(cross(e1, e2)) / abs(det)) / size.x;
    let limit = vec3(3.402823466e38);
    if !all(abs(across) <= limit) || !all(abs(down) <= limit) || !graph_finite(span) { return empty; }
    return GraphSurfaceAxes(across, down, span);
}

fn graph_projection_footprint(layer: Operation, surface: Surface) -> f32 {
    if !graph_prefilters(layer) { return 0.0; }
    let mode = layer.procedural.w;
    if mode == UV_TILE_PROJECTION && measured_reads { return 1.0 / f32(max(udim_block_resolution(), 1u)); }
    if mode == 0u || mode > 4u { return 0.0; }

    let scale = abs(layer.projection.w) * select(0.5, 1.0, mode == 1u);
    return graph_surface_axes(surface).length * scale;
}

fn graph_local_axes(frame: u32, vector: vec3<f32>) -> vec3<f32> {
    return vec3(dot(decal_vector(frame), vector), dot(decal_vector(frame + 4u), vector), dot(decal_vector(frame + 8u), vector));
}

fn graph_local_length(frame: u32, world_length: f32) -> f32 {
    if world_length <= 0.0 { return 1.0 / f32(max(udim_block_resolution(), 1u)); }
    let x = length(decal_vector(frame));
    let y = length(decal_vector(frame + 4u));
    let z = length(decal_vector(frame + 8u));
    return world_length * max(max(x, y), z);
}

fn graph_image_axis(frame: u32, axis: vec2<f32>) -> vec2<f32> {
    let u = bitcast<vec2<f32>>(vec2(srgb[frame + 12u], srgb[frame + 13u]));
    let v = bitcast<vec2<f32>>(vec2(srgb[frame + 14u], srgb[frame + 15u]));
    return vec2(dot(u, axis), dot(v, axis));
}

fn graph_image_scale(frame: u32) -> f32 {
    let u = bitcast<vec2<f32>>(vec2(srgb[frame + 12u], srgb[frame + 13u]));
    let v = bitcast<vec2<f32>>(vec2(srgb[frame + 14u], srgb[frame + 15u]));
    return max(length(u), length(v));
}

fn graph_warp_footprint(frame: u32, surface: Surface, image_per_grid: f32) -> f32 {
    let grid_per_local = 2.0;
    let axes = graph_surface_axes(surface);
    return graph_local_length(frame, axes.length) * grid_per_local * image_per_grid * graph_image_scale(frame);
}

fn graph_plane_axis(vector: vec3<f32>, plane: u32, side: vec3<f32>) -> vec2<f32> {
    switch plane {
        case 0u: { return vec2(-vector.z * side.x, -vector.y); }
        case 1u: { return vec2(vector.x, vector.z * side.y); }
        default: { return vec2(vector.x * side.z, -vector.y); }
    }
}

fn graph_triplanar_axes(frame: u32, surface: Surface) -> GraphSurfaceAxes {
    let axes = graph_surface_axes(surface);
    let footprint = graph_local_length(frame, axes.length) * graph_image_scale(frame);
    return GraphSurfaceAxes(graph_local_axes(frame, axes.across), graph_local_axes(frame, axes.down), footprint);
}

fn graph_plane_tap(frame: u32, plane: u32, side: vec3<f32>, axes: GraphSurfaceAxes, point: vec2<f32>) -> GraphTap {
    if all(axes.across == vec3(0.0)) && all(axes.down == vec3(0.0)) {
        return graph_square_tap(point, axes.length);
    }

    let across = graph_image_axis(frame, graph_plane_axis(axes.across, plane, side));
    let down = graph_image_axis(frame, graph_plane_axis(axes.down, plane, side));
    // compose::placed: TextureCraft's own rules read once at the level of the geometric mean of the texel's sides
    let side_mean = sqrt(length(across) * length(down));
    return GraphTap(point, select(0.0, side_mean, graph_finite(side_mean)), across, down);
}

fn graph_image_sample(image: u32, tap: GraphTap, repeat: vec2<bool>, read: u32) -> vec4<f32> {
    if !placed_uv_covered(tap.uv, repeat) { return vec4(0.0); }
    let flags = srgb[image + 2u];
    // The level table follows the base image's planes
    let table = image + 3u + 3u * image_plane_count(flags & 255u);
    var coarsest = 0u;
    if (flags & 512u) != 0u { coarsest = srgb[table]; }
    let size = vec2<f32>(vec2(srgb[image], srgb[image + 1u]));

    // TextureCraft's own rules read once between two levels, as the last of the measured reads
    var first = 8u;
    var minified = Minify(0u, 0.0, 0.0);
    if measured_reads {
        minified = minify(tap.across * size, tap.down * size);
        if minified.share > 0.0 { first = 0u; }
    } else {
        let footprint = tap.footprint * max(size.x, size.y);
        if footprint > 1.0 && graph_finite(footprint) {
            let detail = min(log2(footprint), f32(coarsest));
            minified = Minify(u32(floor(detail)), fract(detail), 0.0);
        }
    }

    let linearize = read == 2u && (flags & 256u) != 0u;
    var sum = vec4(0.0);
    for (var index = first; index < 9u; index++) {
        let place = minify_read(minified, index);
        var level = minified;
        if measured_reads && !one_read && index == 8u { level = Minify(0u, 0.0, 0.0); }
        for (var coarser = 0u; coarser < 2u; coarser++) {
            let weight = place.z * select(1.0 - level.lean, level.lean, coarser == 1u);
            if weight <= 0.0 { continue; }
            let at = min(level.level + coarser, coarsest);
            var descriptor = image;
            if at > 0u { descriptor = srgb[table + at]; }
            let uv = tap.uv + tap.across * place.x + tap.down * place.y;
            sum += weight * material_image_at_in_light(descriptor, uv, repeat, linearize && at == 0u);
        }
    }
    return sum;
}
