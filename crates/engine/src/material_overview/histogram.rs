use std::sync::atomic::{AtomicBool, Ordering};
use texturecraft_compose::{EffectHistogram, StackKey, ThumbOutput, ThumbPlan, ThumbTarget};
use texturecraft_core::{Channel, ChannelKind, CompareSource, ContentsOffset, EffectKind, LayerId, LayerKind, Project};

use super::{CompositeDevice, CompositeJob, GpuFailure, OverviewSnapshot, Session};

mod histogram_input;
pub use histogram_input::HistogramInput;

mod histogram_request;
pub use histogram_request::HistogramRequest;

mod panel_histogram;
pub use panel_histogram::PanelHistogram;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use texturecraft_geom::primitives;

    #[test]
    fn only_a_visible_levels_input_changes_the_panel_histogram() {
        let mut s = Session::new_project("Histogram", primitives::plane(1.0, 1), "builtin:plane", None, 512).unwrap();
        let lower = crate::execute(&mut s, "layer.add.fill", &json!({})).unwrap()["layer"].as_u64().unwrap();
        let owner = crate::execute(&mut s, "layer.add.fill", &json!({})).unwrap()["layer"].as_u64().unwrap();
        crate::execute(&mut s, "mask.add.black", &json!({})).unwrap();
        let source = crate::execute(&mut s, "effect.add.generator", &json!({"generator":"position"})).unwrap()["effect"].as_u64().unwrap();
        let levels = crate::execute(&mut s, "effect.add.levels", &json!({"target":"mask"})).unwrap()["effect"].as_u64().unwrap();
        let request = HistogramRequest::Levels(LayerId(levels), Channel::BaseColor);
        let (initial, _) = request.snapshot(&s).unwrap();
        crate::execute(&mut s, "effect.set", &json!({"effect":levels,"gamma":1.5})).unwrap();
        crate::execute(&mut s, "layer.visible", &json!({"layer":lower,"visible":false})).unwrap();
        let (same_input, snapshot) = request.snapshot_if_changed(&s, Some(&initial)).unwrap();

        assert!(same_input == initial && snapshot.is_none());
        crate::execute(&mut s, "effect.set", &json!({"effect":source,"offset":0.45})).unwrap();
        let (changed_input, snapshot) = request.snapshot_if_changed(&s, Some(&initial)).unwrap();

        assert!(changed_input != initial && snapshot.is_some());
        for (command, id, field) in [("effect.set", levels, "visible"), ("layer.visible", owner, "visible"), ("mask.toggle", owner, "enabled")] {
            let param = if command == "effect.set" { "effect" } else { "layer" };
            crate::execute(&mut s, command, &json!({(param):id,(field):false})).unwrap();
            assert!(request.snapshot(&s).is_none());
            crate::execute(&mut s, command, &json!({(param):id,(field):true})).unwrap();
            assert!(request.snapshot(&s).is_some());
        }
        crate::execute(&mut s, "layer.visible", &json!({"layer":owner,"visible":false})).unwrap();
        crate::execute(&mut s, "view.solo", &json!({"layer":owner})).unwrap();

        assert!(request.snapshot(&s).is_some(), "solo shows a layer even when its eye is off");
        crate::execute(&mut s, "view.solo", &json!({"layer":owner,"ignoreMask":true})).unwrap();

        assert!(request.snapshot(&s).is_none(), "solo's ignored mask has no histogram");
    }
}
