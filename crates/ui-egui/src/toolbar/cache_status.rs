use std::time::Duration;

use egui::{Label, RichText, Sense, Stroke, StrokeKind, Tooltip, Ui};
use texturecraft_engine::compose::cache_budget;
use texturecraft_render::gpu_memory::GpuMemoryBudget;

use crate::TextureCraftApp;
use crate::i18n::{tr, trf};
use crate::theme::Tokens;

const BYTES_PER_MIB: u64 = 1 << 20;
const BYTES_PER_GIB: u64 = 1 << 30;
const RAM_CACHE_RETRY: Duration = Duration::from_millis(100);
const FOCUS_STROKE_PT: f32 = 1.0;

/// Cache usage beside the version and graphics API, with exact bytes available to assistive technology.
pub(super) fn show(app: &TextureCraftApp, ui: &mut Ui, tokens: Tokens) {
    let adapter = app.gpu.as_ref().map_or_else(|| tr("no GPU"), |gpu| gpu.adapter.as_str());
    let gpu_bytes = app.gpu.as_ref().and_then(crate::gpu::GpuLink::viewport_cache_bytes);
    let gpu_cap = GpuMemoryBudget::from_megabytes(app.ui.prefs.gpu_memory_budget_mb).chosen_bytes;
    let usage = gpu_bytes.map_or_else(|| "—".to_owned(), |bytes| compact(bytes, gpu_cap));
    let cache = trf("GPU cache: {usage}", &[("usage", &usage)]);
    let version = trf("Version: {version} ({gpu})", &[("version", &texturecraft_engine::VERSION), ("gpu", &adapter)]);
    let text = RichText::new(format!("{cache} | {version}")).small().color(tokens.text_dim);
    let status = ui.add(Label::new(text).sense(Sense::focusable_noninteractive()));

    let details = || {
        let gpu_usage = gpu_bytes.map_or_else(|| tr("Unavailable").to_owned(), |bytes| usage_and_cap(bytes, gpu_cap));
        let gpu_detail = trf("Viewport GPU input cache: {usage}", &[("usage", &gpu_usage)]);
        let ram_usage = match cache_budget::ledger().try_held_and_cap_bytes() {
            Some((ram_bytes, ram_cap)) => usage_and_cap(ram_bytes as u64, ram_cap.map(|cap| cap as u64)),
            None => {
                ui.ctx().request_repaint_after(RAM_CACHE_RETRY);
                tr("Unavailable").to_owned()
            }
        };
        let ram_detail = trf("RAM cache: {usage}", &[("usage", &ram_usage)]);
        match app.gpu.as_ref().and_then(|gpu| gpu.compiles.persisted_cache_bytes()) {
            Some(bytes) => {
                let size = with_exact_bytes(detailed_size(bytes), exact_bytes(bytes));
                let disk_detail = trf("Shader pipeline cache file: {size}", &[("size", &size)]);
                format!("{gpu_detail}\n{ram_detail}\n{disk_detail}")
            }
            None => format!("{gpu_detail}\n{ram_detail}"),
        }
    };

    let description = ui.ctx().has_accesskit_node(status.id).then(details);
    if let Some(description) = &description {
        ui.ctx().accesskit_node_builder(status.id, |node| node.set_description(description.as_str()));
    }

    let tooltip = if status.has_focus() {
        // Use a focus color with sufficient contrast on every chrome background
        let stroke = Stroke::new(FOCUS_STROKE_PT, tokens.text_dim);
        ui.painter().rect_stroke(status.rect, tokens.cr(), stroke, StrokeKind::Inside);
        Tooltip::for_widget(&status)
    } else {
        Tooltip::for_enabled(&status)
    };

    tooltip.show(|ui| {
        ui.label(description.unwrap_or_else(details));
    });
}

fn compact(bytes: u64, cap: Option<u64>) -> String {
    if let Some(cap) = cap {
        let cap = u128::from(cap);
        let percent = (u128::from(bytes) * 100 + cap / 2) / cap;
        return trf("{percent}%", &[("percent", &percent)]);
    }

    if bytes >= BYTES_PER_GIB {
        let size = format!("{:.1}", bytes as f64 / BYTES_PER_GIB as f64);
        trf("{size} GiB", &[("size", &size)])
    } else {
        trf("{size} MiB", &[("size", &bytes.div_ceil(BYTES_PER_MIB))])
    }
}

fn exact_bytes(bytes: u64) -> String {
    trf("{bytes} B", &[("bytes", &bytes)])
}

fn detailed_size(bytes: u64) -> String {
    let (unit, template) = if bytes >= BYTES_PER_GIB { (BYTES_PER_GIB, "{size} GiB") } else { (BYTES_PER_MIB, "{size} MiB") };
    let size = format!("{:.2}", bytes as f64 / unit as f64);
    trf(template, &[("size", &size)])
}

fn with_exact_bytes(size: String, bytes: String) -> String {
    trf("{size} ({bytes})", &[("size", &size), ("bytes", &bytes)])
}

fn usage_and_cap(bytes: u64, cap: Option<u64>) -> String {
    let ratio = |used: String, limit: String| trf("{used} / {limit}", &[("used", &used), ("limit", &limit)]);
    let size = ratio(detailed_size(bytes), cap.map_or_else(|| tr("Auto").to_owned(), detailed_size));
    let used_bytes = exact_bytes(bytes);
    let byte_detail = if let Some(cap) = cap { ratio(used_bytes, exact_bytes(cap)) } else { used_bytes };
    with_exact_bytes(size, byte_detail)
}

#[cfg(test)]
mod tests {
    use egui_kittest::kittest::{NodeT, Queryable};

    use super::*;

    #[test]
    fn the_status_uses_the_configured_gpu_cap_and_switches_to_size_on_auto() {
        const MIN_FOCUS_CONTRAST: f32 = 3.0;

        let _language = crate::i18n::TEST_LANGUAGE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);

        // Keep viewport work from competing with the GPU status driven by this fixture
        let session = texturecraft_engine::Session::closed().unwrap();
        let mut harness = egui_kittest::Harness::builder()
            .with_size(egui::vec2(1600.0, 960.0))
            .with_context_setup(crate::framework::install_headless)
            .build_eframe(|context| TextureCraftApp::new(context, session));
        let used = 3 * BYTES_PER_GIB / 2;
        let mut gpu = crate::gpu::tests::link_with_cache_bytes(used);
        gpu.adapter = "Test adapter (Vulkan)".into();
        harness.state_mut().gpu = Some(gpu);
        harness.state_mut().ui.prefs.language = "en".into();
        harness.state_mut().ui.prefs.brightness = crate::theme::Brightness::MediumLight;
        harness.state_mut().ui.prefs.accent = crate::theme::Accent::Green;
        harness.state_mut().ui.prefs.gpu_memory_budget_mb = 1024;
        harness.run_steps(2);

        let status = harness.get_by_label_contains("GPU cache: 150% | Version:");
        assert_eq!(status.accesskit_node().role(), egui::accesskit::Role::Label);
        assert!(status.accesskit_node().value().is_some_and(|text| text.contains("Test adapter (Vulkan)")));
        let description = status.accesskit_node().description().unwrap();
        assert!(description.contains(&format!("Viewport GPU input cache: 1.50 GiB / 1.00 GiB ({used} B / {BYTES_PER_GIB} B)")));
        assert!(description.contains("RAM cache:"));

        harness.state_mut().ui.prefs.gpu_memory_budget_mb = 0;
        harness.run_steps(2);

        let status = harness.get_by_label_contains("GPU cache: 1.5 GiB | Version:");
        assert!(status.accesskit_node().description().is_some_and(|text| text.contains(&format!("1.50 GiB / Auto ({used} B)"))));

        harness.state_mut().session.log.info("test", "Compositing finished");
        crate::gpu::tests::set_gpu_composite_pending(harness.state().gpu.as_ref().unwrap(), true);
        harness.run_steps(2);

        assert!(harness.query_by_label("GPU compositing").is_some());
        assert!(harness.query_by_label_contains("Viewport GPU input cache:").is_none());

        let focus_stops = harness.ctx.memory(|memory| memory.focus_candidates().len());
        for _ in 0..=focus_stops {
            if harness.get_by_label_contains("GPU cache: 1.5 GiB | Version:").is_focused() {
                break;
            }

            // Bare Tab with no widget focused is the application's Hide UI shortcut
            harness.key_press_modifiers(egui::Modifiers::SHIFT, egui::Key::Tab);
            harness.step();
        }
        harness.run_steps(2);

        let status = harness.get_by_label_contains("GPU cache: 1.5 GiB | Version:");
        assert!(status.is_focused());
        let center = status.rect().center();
        let chrome = Tokens::get(&harness.ctx).chrome;
        assert!(harness.output().shapes.iter().any(|shape| {
            matches!(&shape.shape, egui::Shape::Rect(rect) if
                rect.rect.center().distance(center) < 1.0
                    && rect.stroke.width > 0.0
                    && crate::theme::contrast_ratio(rect.stroke.color, chrome) >= MIN_FOCUS_CONTRAST)
        }));
        assert!(harness.get_by_label_contains("Viewport GPU input cache:").accesskit_node().value().is_some_and(|text| text.contains("1.50 GiB / Auto")));

        crate::gpu::tests::set_gpu_composite_pending(harness.state().gpu.as_ref().unwrap(), false);
        harness.run_steps(2);

        assert!(harness.query_by_label("GPU compositing").is_none());
        assert!(harness.get_by_label_contains("GPU cache: 1.5 GiB | Version:").is_focused());
        assert!(harness.query_by_label_contains("Viewport GPU input cache:").is_some());

        harness.key_press(egui::Key::Tab);
        harness.run_steps(2);

        assert!(!harness.get_by_label_contains("GPU cache: 1.5 GiB | Version:").is_focused());
    }
}
