//! The mesh's UV mask: white where a texture set's UV triangles cover a texel's centre, black elsewhere. The original
//! feeds it to the graph inputs named [`INPUT`] without the file naming a source (the auto stitcher reads the island
//! borders from it); the import feeds them [`texturecraft_core::GraphInput::UvMask`], which the compositor draws.

/// The graph input the original feeds with the UV mask (file data: the input name in the starter mask generators).
pub const INPUT: &str = "mesh_uv_mask";

/// Whether a graph input of this name reads the UV mask.
pub fn feeds(name: &str) -> bool {
    name.eq_ignore_ascii_case(INPUT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_input_name_is_matched_without_case() {
        assert!(feeds("mesh_uv_mask") && feeds("Mesh_UV_Mask") && !feeds("uv_mask"));
    }
}
