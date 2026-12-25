//! Where the mesh's surface is. The original feeds it to the graph inputs named [`INPUT`] (its 3D noises) without the file
//! naming a source and without a bake, in the mesh's own coordinates; the import feeds them
//! [`texturecraft_core::GraphInput::MeshPosition`], which the compositor draws. The baked position map is scaled to 0..1,
//! per texture set in some files, and gave noises of another size.

/// The graph input the original feeds with the surface's position (file data: the input name in its 3D noises).
pub const INPUT: &str = "mesh_position";

/// Whether a graph input of this name reads the surface's position.
pub fn feeds(name: &str) -> bool {
    name.eq_ignore_ascii_case(INPUT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_input_is_not_the_baked_position_map() {
        assert!(feeds("mesh_position") && feeds("Mesh_Position") && !feeds("position"));
        assert_eq!(crate::graph_library::baked_map_for(INPUT), None);
    }
}
