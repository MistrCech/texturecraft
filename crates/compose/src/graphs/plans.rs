//! Reuse the exact same validated material program when another project references it.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

use texturecraft_graph::graph::PreparedGraph;

use super::{budget, lock};

const MAX_PLANS: usize = 64;

#[derive(Default)]
struct Plans {
    entries: VecDeque<Entry>,
    source_bytes: usize,
}

struct Entry {
    key: String,
    text: Arc<str>,
    plan: Arc<PreparedGraph>,
}

pub(super) fn get(key: &str, text: &Arc<str>) -> Result<Arc<PreparedGraph>, String> {
    static PLANS: OnceLock<Mutex<Plans>> = OnceLock::new();
    let plans = PLANS.get_or_init(Mutex::default);
    if let Some(plan) = lock(plans).get(key, text) {
        return Ok(plan);
    }
    let plan = Arc::new(PreparedGraph::parse(text).map_err(|e| e.to_string())?);
    let mut cache = lock(plans);
    if let Some(existing) = cache.get(key, text) {
        return Ok(existing);
    }
    let budget = (budget::limit() / 256).clamp(4 << 20, 64 << 20) as usize;
    if text.len() <= budget {
        while cache.entries.len() >= MAX_PLANS || cache.source_bytes + text.len() > budget {
            let Some(oldest) = cache.entries.pop_front() else { break };
            cache.source_bytes -= oldest.text.len();
        }
        cache.source_bytes += text.len();
        cache.entries.push_back(Entry { key: key.to_owned(), text: text.clone(), plan: plan.clone() });
    }
    Ok(plan)
}

/// The plan of `text` (nominal size `nominal`) in the shape of `width` × `height`.
pub(super) fn shaped(key: &str, text: &str, nominal: usize, [width, height]: [usize; 2]) -> Result<Arc<PreparedGraph>, String> {
    // the nominal width stays: sizes written absolute are read against it
    let down = nominal.saturating_mul(height).checked_div(width).unwrap_or(nominal).max(1);
    let mut shaped = String::with_capacity(text.len() + 8);
    let mut sized = false;
    for line in text.split_inclusive('\n') {
        // the graph's own size line stands before its subgraphs
        if !sized && line.starts_with("size ") {
            sized = true;
            shaped.push_str(&format!("size {nominal} {down}\n"));
        } else {
            shaped.push_str(line);
        }
    }
    if !sized {
        shaped.insert_str(0, &format!("size {nominal} {down}\n"));
    }
    get(&format!("{key} {nominal}x{down}"), &shaped.into())
}

impl Plans {
    fn get(&mut self, key: &str, text: &Arc<str>) -> Option<Arc<PreparedGraph>> {
        let index = self.entries.iter().position(|entry| entry.key == key && (Arc::ptr_eq(&entry.text, text) || entry.text == *text))?;
        let entry = self.entries.remove(index)?;
        let plan = entry.plan.clone();
        self.entries.push_back(entry);
        Some(plan)
    }
}
