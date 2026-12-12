use crate::TextureCraftApp;
use crate::keymap::Keymap;
use crate::state::Prefs;

use super::{SettingsPage, built_in_locations};

/// What the Settings window shows and edits until OK or Cancel.
#[derive(Clone, Debug, PartialEq)]
pub struct SettingsDraft {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) id: u64,
    pub page: SettingsPage,
    pub prefs: Prefs,
    pub keymap: Keymap,
    /// The shortcuts when the window opened: OK applies only what the Shortcuts page changed,
    /// so a shortcut rebound meanwhile in Help > Shortcuts stays.
    pub keymap_at_open: Keymap,
    /// The Libraries page's Name and Path fields.
    pub library_name: String,
    pub library_path: String,
    /// The AI Agents page's values under [`AGENTS`] (`craft_control::agents::AgentSettings`), as the
    /// shared Agents page edits them.
    #[cfg(not(target_arch = "wasm32"))]
    pub agents: craft_ui::patterns::preferences::SettingsDraft,
}

/// The key the AI Agents page keeps the agent settings under in [`SettingsDraft::agents`].
#[cfg(not(target_arch = "wasm32"))]
pub const AGENTS: &str = "agents";

impl SettingsDraft {
    pub(super) fn of(app: &TextureCraftApp) -> SettingsDraft {
        #[cfg(not(target_arch = "wasm32"))]
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

        SettingsDraft {
            #[cfg(not(target_arch = "wasm32"))]
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            page: app.ui.windows.settings_page,
            prefs: app.ui.prefs.clone(),
            keymap: app.ui.keymap.clone(),
            keymap_at_open: app.ui.keymap.clone(),
            library_name: String::new(),
            library_path: String::new(),
            #[cfg(not(target_arch = "wasm32"))]
            agents: {
                let mut draft = craft_ui::patterns::preferences::SettingsDraft::default();
                if let Some(agents) = &app.agents
                    && let Err(error) = draft.replace(&serde_json::json!({ AGENTS: shown_agent_settings(agents) }))
                {
                    log::warn!("the agent settings could not be shown: {error}");
                }
                draft
            },
        }
    }

    /// The agent settings the AI Agents page shows now; `None` when they don't read as settings.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn agent_settings(&self) -> Option<craft_control::agents::AgentSettings> {
        self.agents.get(AGENTS)
    }

    /// TextureCraft's own agents consent the AI Agents page shows now (`connectAgents`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn connect_agents(&self) -> Option<bool> {
        self.agents.get(&format!("{AGENTS}.{}", texturecraft_automation::agents::CONNECT_AGENTS))
    }

    /// Whether the Name and Path fields make a new location: both filled, a name not taken yet.
    pub fn can_add_library(&self) -> bool {
        let name = self.library_name.trim();
        !name.is_empty()
            && !self.library_path.trim().is_empty()
            && !built_in_locations().iter().any(|(built_in, _)| built_in == name)
            && !self.prefs.libraries.iter().any(|location| location.name == name)
    }
}

/// The agent settings as the AI Agents page edits them: the framework's, and TextureCraft's own consent.
#[cfg(not(target_arch = "wasm32"))]
fn shown_agent_settings(agents: &crate::agents::Agents) -> serde_json::Value {
    let mut shown = serde_json::to_value(agents.settings()).unwrap_or_default();
    if let Some(fields) = shown.as_object_mut() {
        fields.insert(texturecraft_automation::agents::CONNECT_AGENTS.into(), serde_json::Value::Bool(agents.connect_agents()));
    }
    shown
}
