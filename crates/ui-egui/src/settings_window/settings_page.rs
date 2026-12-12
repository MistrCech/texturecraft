use egui_phosphor::regular as ic;

use crate::i18n::n_;

/// A page of the Settings window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SettingsPage {
    #[default]
    General,
    Shortcuts,
    Libraries,
    /// AI agents in the open window: shown on the desktop.
    Agents,
}

impl SettingsPage {
    /// The pages every build shows; [`SettingsPage::Agents`] follows them where it is shown.
    pub const ALL: [SettingsPage; 3] = [SettingsPage::General, SettingsPage::Shortcuts, SettingsPage::Libraries];

    pub fn label(self) -> &'static str {
        match self {
            SettingsPage::General => n_("General"),
            SettingsPage::Shortcuts => n_("Shortcuts"),
            SettingsPage::Libraries => n_("Libraries"),
            SettingsPage::Agents => n_("AI Agents"),
        }
    }

    pub(super) fn icon(self) -> &'static str {
        match self {
            SettingsPage::General => ic::GEAR,
            SettingsPage::Shortcuts => ic::KEYBOARD,
            SettingsPage::Libraries => ic::GRID_FOUR,
            SettingsPage::Agents => ic::ROBOT,
        }
    }
}
