// Group snapshots follow display and filter outputs in the band buffer
override composite_groups: bool = false;
const BEGIN_GROUP: u32 = 200u;
const END_GROUP: u32 = 201u;
const DISPLAY_CHANNELS: u32 = 21u;
const PASSTHROUGH_GROUP: u32 = 0xffffffffu;
// A BEGIN_GROUP's ids.w bit beside its END_GROUP's operation: a flatten probe draws the folder
// whole, its mask counting as 1 (OPEN_GROUP in gpu_composite_groups.rs)
const OPEN_GROUP: u32 = 0x80000000u;

struct MaterialValues {
    base: vec3<f32>,
    normal: vec3<f32>,
    scalars: array<f32, 6>,
    lobe_colors: array<vec3<f32>, 4>,
    lobe_values: array<f32, 9>,
    coverage: array<f32, DISPLAY_CHANNELS>,
}

fn group_word(depth: u32, channel_word: u32, index: u32) -> u32 {
    // Interleave adjacent pixels so a workgroup writes contiguous words
    return params.filter_stage.y + (depth * params.filter_stage.z + channel_word) * params.band.w + index;
}

fn group_color_slot(slot: u32) -> bool {
    return slot == 0u || (slot >= 7u && slot < 12u);
}

fn material_value(state: MaterialValues, slot: u32) -> vec3<f32> {
    if slot == 0u { return state.base; }
    if slot == 7u { return state.normal; }
    if slot >= 12u { return vec3(state.lobe_values[slot - 12u]); }
    if slot >= 8u { return state.lobe_colors[slot - 8u]; }
    return vec3(state.scalars[slot - 1u]);
}

fn set_material_value(state: ptr<function, MaterialValues>, slot: u32, color: vec3<f32>) {
    // Fixed destination indices keep FXC from trying to unroll the channel loop.
    if slot == 0u {
        (*state).base = color;
    } else if slot == 7u {
        (*state).normal = color;
    } else if slot >= 12u {
        switch slot - 12u {
            case 0u: { (*state).lobe_values[0] = color.x; }
            case 1u: { (*state).lobe_values[1] = color.x; }
            case 2u: { (*state).lobe_values[2] = color.x; }
            case 3u: { (*state).lobe_values[3] = color.x; }
            case 4u: { (*state).lobe_values[4] = color.x; }
            case 5u: { (*state).lobe_values[5] = color.x; }
            case 6u: { (*state).lobe_values[6] = color.x; }
            case 7u: { (*state).lobe_values[7] = color.x; }
            default: { (*state).lobe_values[8] = color.x; }
        }
    } else if slot >= 8u {
        switch slot - 8u {
            case 0u: { (*state).lobe_colors[0] = color; }
            case 1u: { (*state).lobe_colors[1] = color; }
            case 2u: { (*state).lobe_colors[2] = color; }
            default: { (*state).lobe_colors[3] = color; }
        }
    } else {
        switch slot - 1u {
            case 0u: { (*state).scalars[0] = color.x; }
            case 1u: { (*state).scalars[1] = color.x; }
            case 2u: { (*state).scalars[2] = color.x; }
            case 3u: { (*state).scalars[3] = color.x; }
            case 4u: { (*state).scalars[4] = color.x; }
            default: { (*state).scalars[5] = color.x; }
        }
    }
}

fn save_group_parent(depth: u32, index: u32, weights: u32, mask: f32, parent: MaterialValues) -> MaterialValues {
    var inner = parent;
    output[group_word(depth, 0u, index)] = bitcast<u32>(mask);
    var channels = params.filter_stage.w;
    var word = 1u;
    while channels != 0u {
        let slot = firstTrailingBit(channels);
        channels &= channels - 1u;
        let value = bitcast<vec3<u32>>(material_value(parent, slot));
        output[group_word(depth, word, index)] = value.x;
        word += 1u;
        if group_color_slot(slot) {
            output[group_word(depth, word, index)] = value.y;
            output[group_word(depth, word + 1u, index)] = value.z;
            word += 2u;
        }
        if measured_blend {
            output[group_word(depth, word, index)] = bitcast<u32>(parent.coverage[slot]);
            word += 1u;
            let mode = srgb[weights + DISPLAY_CHANNELS + slot];
            if mode != PASSTHROUGH_GROUP && mode != 1u {
                set_material_value(&inner, slot, empty_channel(slot));
                inner.coverage[slot] = 0.0;
            }
        }
    }
    return inner;
}

fn mix_group_parent(depth: u32, index: u32, weights: u32, inner: MaterialValues) -> MaterialValues {
    var result = inner;
    let mask = bitcast<f32>(output[group_word(depth, 0u, index)]);
    var channels = params.filter_stage.w;
    var word = 1u;
    while channels != 0u {
        let slot = firstTrailingBit(channels);
        channels &= channels - 1u;
        let weight = mask * bitcast<f32>(srgb[weights + slot]);
        let red = bitcast<f32>(output[group_word(depth, word, index)]);
        var outer = vec3(red);
        word += 1u;
        if group_color_slot(slot) {
            outer.y = bitcast<f32>(output[group_word(depth, word, index)]);
            outer.z = bitcast<f32>(output[group_word(depth, word + 1u, index)]);
            word += 2u;
        }
        let color = material_value(inner, slot);
        if measured_blend {
            let outer_coverage = bitcast<f32>(output[group_word(depth, word, index)]);
            word += 1u;
            let outer_values = vec4(outer, outer_coverage);
            let inner_coverage = inner.coverage[slot];
            let mode = srgb[weights + DISPLAY_CHANNELS + slot];
            var mixed = vec4(color, inner_coverage);
            if mode == PASSTHROUGH_GROUP {
                mixed = mix(outer_values, mixed, weight);
            } else {
                if mode != 2u && inner_coverage > 0.0 {
                    mixed = vec4((color - empty_channel(slot) * (1.0 - inner_coverage)) / inner_coverage, inner_coverage);
                }
                mixed = measured_over(mode, outer_values, mixed, weight, slot);
            }
            set_material_value(&result, slot, mixed.rgb);
            result.coverage[slot] = mixed.a;
        } else {
            set_material_value(&result, slot, outer + (color - outer) * weight);
        }
    }
    return result;
}
