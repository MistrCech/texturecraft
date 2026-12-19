//! Project entries that refer to results or images elsewhere in the archive.

use std::collections::HashMap;
use std::io::{Read, Seek};
use std::sync::Arc;

use texturecraft_core::{LayerId, StoredStrokes};
use zip::ZipArchive;

use super::{CookIndex, LoadBudget, Origin, ProjectFile, load_cooks, strokes};

#[derive(Default)]
pub(super) struct ImportEntries {
    pub(super) cook_index: Option<CookIndex>,
    pub(super) stroke_records: Vec<(LayerId, Vec<u8>)>,
    pub(super) stroke_images: HashMap<String, Arc<[f32]>>,
    pub(super) dropped_strokes: usize,
}

impl ImportEntries {
    pub(super) fn finish<R: Read + Seek>(mut self, zip: &mut ZipArchive<R>, project: &mut ProjectFile, budget: &mut LoadBudget, origin: Option<&Origin>) {
        if let Some(index) = self.cook_index {
            load_cooks(zip, index, project, budget, origin);
        }

        let mut unreadable_strokes = 0;
        for (id, bytes) in self.stroke_records {
            let stored = strokes::read(bytes, &mut self.stroke_images);
            unreadable_strokes += usize::from(matches!(stored, StoredStrokes::Unreadable(_)));
            project.strokes.insert(id, stored);
        }

        if self.dropped_strokes > 0 {
            let limit = strokes::MAX_ENTRY >> 20;
            project.warnings.push(format!("Note: {} stroke record(s) larger than {limit} MiB were left out; the pixels are unchanged.", self.dropped_strokes));
        }

        if unreadable_strokes > 0 {
            let images = Arc::new(self.stroke_images);
            for stored in project.strokes.values_mut() {
                if let StoredStrokes::Unreadable(record) = stored {
                    record.images = Arc::clone(&images);
                }
            }
            project
                .warnings
                .push(format!("Note: {unreadable_strokes} stroke record(s) could not be read; the pixels are unchanged and the records are kept as they are."));
        }
    }
}
