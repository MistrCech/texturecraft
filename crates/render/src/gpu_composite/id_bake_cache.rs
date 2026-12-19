use super::{Arc, IdBake, ROWS, Texels, Weak, input_texture, write_input};
use crate::gpu_memory::upload_budget::{UploadBudget, begin_band};

pub(super) struct IdBakeCache {
    pub(super) size: [u32; 2],
    pub(super) data: Weak<Texels>,
    pub(super) view: wgpu::TextureView,
    /// Bytes of its texture, counted against the memory budget
    pub(super) bytes: u64,
}

impl IdBakeCache {
    /// A `preview` compositor's upload waits for its earlier bands without holding the device
    pub(super) fn upload(device: &wgpu::Device, queue: &wgpu::Queue, id_bake: &IdBake, budget: Option<&UploadBudget>, preview: bool) -> Result<Self, String> {
        let [width, height] = id_bake.size;

        // Pack four RGB words per texel so complete bake rows can upload directly
        let packed_height = (u64::from(height) * 3).div_ceil(4) as u32;
        let dimensions = device.limits().max_texture_dimension_2d;
        if width.max(packed_height) > dimensions {
            return Err("The ID map exceeds the adapter's GPU texture dimensions.".into());
        }

        let bytes = u64::from(width) * u64::from(packed_height) * size_of::<[u32; 4]>() as u64;
        if let Some(budget) = budget {
            budget.reserve(bytes)?;
        }

        let texture = input_texture(device, "tc_composite_id_bake", (width, packed_height), 1, wgpu::TextureFormat::Rgba32Uint);
        let row_words = width as usize * 4;
        let word_count = width as usize * height as usize * 3;
        let mut tail_row = Vec::new();
        let mut pending = 0;
        let mut remaining = word_count;
        let mut band = 0;
        id_bake
            .data
            .try_for_chunks(row_words * ROWS as usize, |source| {
                let source = &source[..source.len().min(remaining)];
                remaining -= source.len();
                let rows = source.len() / row_words;
                let bytes = source.len().div_ceil(row_words) * row_words * size_of::<f32>();
                begin_band(device, queue, budget, &mut pending, bytes as u64, preview).map_err(std::io::Error::other)?;
                let top = band * ROWS;
                band += 1;
                let (full, tail) = source.split_at(rows * row_words);
                if rows > 0 {
                    let full: &[[f32; 4]] = bytemuck::cast_slice(full);
                    write_input(queue, &texture, (width, rows as u32), (top, 0), full);
                }
                if !tail.is_empty() {
                    tail_row.extend_from_slice(tail);
                    tail_row.resize(row_words, 0.0);
                    let padded: &[[f32; 4]] = bytemuck::cast_slice(&tail_row);
                    write_input(queue, &texture, (width, 1), (top + rows as u32, 0), padded);
                }
                Ok::<_, std::io::Error>(())
            })
            .map_err(|error| error.to_string())?;
        let view = texture.create_view(&Default::default());
        Ok(Self { size: id_bake.size, data: Arc::downgrade(&id_bake.data), view, bytes })
    }
}
