//! Optional catalog embedding must work without network or application dependencies.
#[path = "../../i18n_build.rs"]
// The tests call catalog collection directly
#[allow(dead_code)]
mod catalogs;

/// The catalogs' Rust includes alone, which is what these tests assert on; the build itself asks
/// [`catalogs::collect`] for the characters its web font cut needs as well.
fn generate(dir: Option<&std::path::Path>, required: bool) -> Result<String, String> {
    catalogs::collect(dir, required).map(|(source, _)| source)
}

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!("texturecraft-i18n-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(path.join("locales/es")).unwrap();
        Self(path)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn no_input_is_english_but_required_input_errors() {
    assert!(!generate(None, false).unwrap().contains("include_str!"));
    assert!(generate(None, true).is_err());
}

#[test]
fn invalid_and_relative_checkouts_are_rejected() {
    let fixture = Fixture::new();

    assert!(generate(Some(&fixture.0.join("missing")), false).is_err());
    assert!(generate(Some(std::path::Path::new("relative")), false).is_err());
}

#[test]
fn shared_only_locale_is_not_offered_and_required_needs_app_catalog() {
    let fixture = Fixture::new();
    std::fs::write(fixture.0.join("locales/es/common.tsv"), "\tSave\tGuardar\n").unwrap();

    assert!(!generate(Some(&fixture.0), false).unwrap().contains("include_str!"));
    assert!(generate(Some(&fixture.0), true).is_err());
}

#[test]
fn app_catalog_is_embedded_with_optional_shared_catalog() {
    let fixture = Fixture::new();
    let app = fixture.0.join("locales/es/texturecraft.tsv");
    std::fs::write(&app, "\tLayers\tCapas\n").unwrap();

    let source = generate(Some(&fixture.0), true).unwrap();

    assert!(source.contains("texturecraft.tsv"));
    assert!(source.contains("(\"es\", \"\","));

    let common = fixture.0.join("locales/es/common.tsv");
    std::fs::write(&common, "\tSave\tGuardar\n").unwrap();

    assert!(generate(Some(&fixture.0), true).unwrap().contains("common.tsv"));
}

#[test]
fn unreadable_catalog_fails_before_generating_rust_source() {
    let fixture = Fixture::new();
    std::fs::write(fixture.0.join("locales/es/texturecraft.tsv"), [0xff, 0xfe]).unwrap();

    assert!(generate(Some(&fixture.0), true).is_err());
}

#[test]
fn generated_catalogs_are_readable_through_the_runtime_accessor() {
    let fixture = Fixture::new();
    let app = "\tLayers\tCapas\n";
    std::fs::write(fixture.0.join("locales/es/texturecraft.tsv"), app).unwrap();

    let populated = generate(Some(&fixture.0), true).unwrap();
    let empty = generate(None, false).unwrap();
    let program = format!(
        r#"
extern crate self as craft_i18n;
pub type Embedded = [(&'static str, &'static str, &'static str)];

mod populated {{ {populated} }}
mod empty {{ {empty} }}

fn main() {{
    assert_eq!(populated::craft_i18n_catalogs(), &[("es", "", {app:?})]);
    assert!(empty::craft_i18n_catalogs().is_empty());
}}
"#
    );
    let source = fixture.0.join("check.rs");
    let binary = fixture.0.join(format!("check{}", std::env::consts::EXE_SUFFIX));
    std::fs::write(&source, program).unwrap();

    assert!(std::process::Command::new("rustc").arg(&source).arg("-o").arg(&binary).status().unwrap().success());
    assert!(std::process::Command::new(binary).status().unwrap().success());
}

#[test]
fn malformed_utf8_catalogs_and_invalid_rows_fail_during_generation() {
    for file in ["texturecraft.tsv", "common.tsv"] {
        for invalid in [
            "not a TSV row\n",
            "\tLayers\t\n",
            "\tSave {name}\tGuardar\n",
            "\tOpen…\tAbrir\n",
            "\tSave\tGuardar\n\tSave\tSalvar\n",
            "@plural\t{n} layer|{n} layers\t{n} capa\n",
            "@unknown\tSave\tGuardar\n",
        ] {
            let fixture = Fixture::new();
            std::fs::write(fixture.0.join("locales/es/texturecraft.tsv"), "\tLayers\tCapas\n").unwrap();
            std::fs::write(fixture.0.join("locales/es").join(file), invalid).unwrap();

            for required in [false, true] {
                assert!(generate(Some(&fixture.0), required).is_err(), "accepted {file}: {invalid:?}");
            }
        }
    }
}

#[test]
fn the_catalog_characters_are_the_ones_the_web_font_keeps() {
    let fixture = Fixture::new();
    std::fs::write(fixture.0.join("locales/es/texturecraft.tsv"), "\tLayers\tCapas\n").unwrap();
    std::fs::write(fixture.0.join("locales/es/common.tsv"), "\tSave\tGuardar\n").unwrap();
    std::fs::create_dir_all(fixture.0.join("locales/ja")).unwrap();
    std::fs::write(fixture.0.join("locales/ja/texturecraft.tsv"), "\tLayers\t\u{30ec}\u{30a4}\u{30e4}\u{30fc}\n").unwrap();

    // Shared-only locales have no embedded catalog
    std::fs::create_dir_all(fixture.0.join("locales/de")).unwrap();
    std::fs::write(fixture.0.join("locales/de/common.tsv"), "\tSave\tSpeichern \u{fc}\n").unwrap();

    let (source, characters) = catalogs::collect(Some(&fixture.0), true).unwrap();

    assert!(source.contains("texturecraft.tsv"));
    for used in ['L', 'a', 'y', 'e', 'r', 's', 'C', 'p', 'G', 'u', 'd', '\u{30ec}', '\u{30a4}', '\u{30e4}', '\u{30fc}'] {
        assert!(characters.contains(&used), "missing {used:?}");
    }
    assert!(!characters.contains(&'\u{fc}'), "the shared-only de catalog is not embedded");
    let mut sorted = characters.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted, characters, "sorted and distinct");

    // With no catalog checkout the web build keeps the full font
    assert_eq!(catalogs::collect(None, false).unwrap().1, Vec::<char>::new());
    assert!(catalogs::collect(None, true).is_err());
}
