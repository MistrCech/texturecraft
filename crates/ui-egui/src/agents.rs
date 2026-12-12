//! Agents in the open window. While agents may use TextureCraft (with the suite's `AI-MCP` flag the
//! ArtCraft Launcher's switch, Settings › AI agents; without it Edit › Settings › AI Agents › *Let AI
//! agents use this window*, [`texturecraft_automation::agents::read_connect_agents`]), the window serves its control channel on loopback for them, with a token kept in
//! its settings folder, and publishes where in `agent-connection.json` beside it; `texturecraft-cli
//! mcp` reads that file on every tool call. When the switch turns off, the server stops and the file
//! goes, without a restart. The link, the switch and the Agents page are the framework's
//! (`craft_automation::agents`, `craft_automation::ui::agents`); TextureCraft runs the requests
//! through its own control methods ([`crate::control`]) and holds them to the agent folders: the
//! folders set in Edit › Settings › AI Agents, or `Documents/ArtCraft/Agents/TextureCraft` for an
//! empty one ([`AgentScope`]).
//!
//! `texturecraft --control` manages its own server for the whole run instead; the Agents page then
//! says the launch options manage the connection.

use std::path::PathBuf;
use std::sync::Arc;

use craft_automation::ControlChannel;
use craft_automation::agents::{AgentLink, AgentLinkStatus, AgentSettings, AgentSwitch, LinkProblem};
use craft_control::agents::AgentFolders;
use craft_ui::runtime::windows::WindowHost;
use serde_json::{Value, json};
use texturecraft_automation::AuthorizedWorkspace;
use texturecraft_automation::agents::APP_NAME;

use crate::control::ControlRequest;

/// Saves the agent settings and the app's own consent where `texturecraft-cli mcp` reads them; `Err`
/// says why it couldn't.
pub type SaveFn = Box<dyn Fn(&AgentSettings, bool) -> Result<(), String>>;

/// What an agent request may do with files: open and save only below the agent folders.
pub struct AgentScope {
    pub workspace: AuthorizedWorkspace,
}

/// The agents link of the open window.
pub struct Agents {
    /// The link; `None` while the launch options (`--control`) manage the control channel.
    link: Option<AgentLink>,
    /// The status shown while the launch options manage the control channel.
    launch: AgentLinkStatus,
    switch: AgentSwitch,
    settings: AgentSettings,
    /// TextureCraft's own consent, which decides without the `AI-MCP` flag (`connectAgents`).
    connect_agents: bool,
    /// The settings folder: the link's token and connection file, and the agent settings.
    dir: Option<PathBuf>,
    save: SaveFn,
    channel: Option<ControlChannel>,
    /// What agent requests may do now; `None` until the link runs.
    scope: Option<Arc<AgentScope>>,
    default_folder: Option<PathBuf>,
}

impl Agents {
    /// The link for the window, keeping its token and connection file in the settings folder
    /// `dir`, naming `app` (the version string) in the connection file, following `switch` with the
    /// saved `settings`; `save` stores the settings when Edit › Settings › AI Agents changes them.
    /// `connect_agents` is the saved consent that decides without the `AI-MCP` flag.
    pub fn new(dir: Option<PathBuf>, app: String, switch: AgentSwitch, settings: AgentSettings, connect_agents: bool, save: SaveFn) -> Self {
        Self {
            link: Some(AgentLink::new(dir.clone(), app)),
            launch: AgentLinkStatus::default(),
            switch,
            settings,
            connect_agents,
            dir,
            save,
            channel: None,
            scope: None,
            default_folder: craft_control::agents::default_folder(APP_NAME),
        }
    }

    /// The window was started with `--control port`: that channel stays as it is for the whole run
    /// and the Agents page says the launch options manage it.
    pub fn launched_with_control(mut self, port: u16) -> Self {
        self.link = None;
        self.launch.port = Some(port);
        self.launch.launch_flags = true;
        self
    }

    /// `default` replaces the default agent folder (tests).
    pub fn with_default_folder(mut self, default: Option<PathBuf>) -> Self {
        self.default_folder = default;
        self
    }

    /// The saved agent settings.
    pub fn settings(&self) -> &AgentSettings {
        &self.settings
    }

    /// Where the link stands, for the Agents page and `ui.inspect`.
    pub fn status(&self) -> &AgentLinkStatus {
        self.link.as_ref().map_or(&self.launch, AgentLink::status)
    }

    /// The suite's `AI-MCP` flag: the launcher's switch decides, and the Agents page shows the folders
    /// and the closed-app choice.
    pub fn mcp_flag(&self) -> bool {
        self.switch.mcp_flag()
    }

    /// The saved consent that decides without the `AI-MCP` flag (*Let AI agents use this window*).
    pub fn connect_agents(&self) -> bool {
        self.connect_agents
    }

    /// Whether agents may use TextureCraft now: with the `AI-MCP` flag the launcher's switch, without
    /// it the app's own consent ([`Self::connect_agents`]).
    pub fn allowed(&self) -> bool {
        self.switch.allows(self.connect_agents)
    }

    /// Saves `settings` and the consent `connect_agents`, and applies them on the next [`Self::sync`].
    pub fn set(&mut self, settings: AgentSettings, connect_agents: bool) -> Result<(), String> {
        (self.save)(&settings, connect_agents)?;
        self.settings = settings;
        self.connect_agents = connect_agents;
        Ok(())
    }

    /// Where the link stands, the switch and the folders, for `ui.inspect`.
    pub fn inspect(&self) -> Value {
        let mut v = serde_json::to_value(self.status()).unwrap_or(Value::Null);
        v["mcpFlag"] = json!(self.mcp_flag());
        v["allowed"] = json!(self.allowed());
        v
    }

    /// Once per frame: brings the link in line with the switch and the settings (the control server
    /// starts, moves or stops, and the agent folders are opened again when they changed), then hands
    /// over the requests its server received as the app's own control requests, each with what it may
    /// do. Requests whose client stopped waiting are answered and skipped.
    pub(crate) fn sync(&mut self, ctx: &egui::Context) -> Vec<ControlRequest> {
        let allowed = self.allowed();
        let Some(link) = self.link.as_mut() else { return Vec::new() };
        let update = link.sync(allowed.then_some(&self.settings), &WindowHost::of(ctx));
        if update.stopped {
            self.channel = None;
        }
        if let Some(requests) = update.requests {
            self.channel = Some(ControlChannel::new(requests));
        }
        if update.changed {
            self.scope = None;
            if link.status().port.is_some() {
                let folders = self.settings.folders_with(self.default_folder.as_deref());
                let settings_dir = self.dir.as_deref();
                let workspace = texturecraft_automation::agents::workspace(&folders, settings_dir).or_else(|e| {
                    link.note(LinkProblem::App(format!("Agents can't open or save files: {e}")));
                    texturecraft_automation::agents::workspace(&AgentFolders::default(), settings_dir)
                });
                self.scope = workspace.ok().map(|workspace| Arc::new(AgentScope { workspace }));
            }
        }
        // Without a scope nothing an agent sends may run.
        let (Some(scope), Some(channel)) = (self.scope.as_ref(), self.channel.as_mut()) else { return Vec::new() };
        std::iter::from_fn(|| channel.next_request()).map(|r| ControlRequest::for_agent(r.method, r.params, r.reply, scope.clone())).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft_control::agents::{CONNECTION_FILE, TOKEN_FILE, read_connection};
    use std::path::Path;
    use std::time::{Duration, Instant};

    fn folder(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tc-ui-agents-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn agents(dir: &Path, switch: AgentSwitch) -> Agents {
        Agents::new(Some(dir.to_path_buf()), "TextureCraft test".into(), switch, AgentSettings::default(), false, Box::new(|_, _| Ok(())))
            .with_default_folder(Some(dir.join("Agents")))
    }

    type Conn = (std::io::BufReader<std::net::TcpStream>, std::net::TcpStream);

    /// One line out, one line back.
    fn round_trip(conn: &mut Conn, request: Value) -> Value {
        use std::io::{BufRead, Write};
        writeln!(conn.1, "{request}").unwrap();
        let mut line = String::new();
        conn.0.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap_or(Value::Null)
    }

    /// A connection to the window's agent server, signed in with `token` through the challenge
    /// handshake; `Err` with the refusal when the window doesn't accept the proof.
    fn signed_in(port: u16, token: &str) -> Result<Conn, Value> {
        use craft_automation::security::{self, ProofRole};
        let stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        let mut conn = (std::io::BufReader::new(stream.try_clone().unwrap()), stream);
        let client_nonce = security::generate_nonce().unwrap();
        let challenge = round_trip(&mut conn, json!({"id": 0, "method": security::CHALLENGE_METHOD, "params": {"clientNonce": client_nonce}}));
        let server_nonce = challenge["result"]["serverNonce"].as_str().unwrap().to_string();
        let proof = security::handshake_proof(token, ProofRole::Client, &client_nonce, &server_nonce).unwrap();
        let auth = round_trip(&mut conn, json!({"id": 0, "method": security::AUTH_METHOD, "params": {"proof": proof}}));
        if auth["ok"] == true { Ok(conn) } else { Err(auth) }
    }

    /// The link follows the launcher's switch without a restart: on, it listens and publishes the
    /// connection, and a signed-in client's request reaches the app with the agent folders attached;
    /// a wrong token is refused; off, the server stops and the connection file goes.
    #[test]
    fn the_link_follows_the_switch_and_hands_requests_to_the_app() {
        let dir = folder("switch");
        let ctx = egui::Context::default();
        crate::framework::install_headless(&ctx);
        let mut on = agents(&dir, AgentSwitch::fixed(true, true));
        assert!(on.sync(&ctx).is_empty());
        let port = on.status().port.expect("listening while the switch allows");
        assert!(read_connection(&dir).unwrap().is_some_and(|c| c.port == port), "the CLI finds the window through the connection file");

        let token = std::fs::read_to_string(dir.join(TOKEN_FILE)).unwrap().trim().to_string();
        let client = std::thread::spawn(move || {
            let stranger = signed_in(port, &craft_automation::security::generate_token().unwrap()).expect_err("a wrong token was accepted");
            let mut conn = signed_in(port, &token).expect("the window's own token was refused");
            (stranger, round_trip(&mut conn, json!({"id": 1, "method": "ping", "params": {}})))
        });
        let deadline = Instant::now() + Duration::from_secs(20);
        let request = loop {
            if let Some(request) = on.sync(&ctx).pop() {
                break request;
            }

            assert!(Instant::now() < deadline, "the request never reached the app");
            std::thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(request.method, "ping");
        let scope = request.agent.clone().expect("an agent request carries its folders");
        assert_eq!(scope.workspace.write_folder(), Some(dir.join("Agents").as_path()), "an empty setting is the default agent folder");
        request.reply.send(json!({"ok": true, "result": "pong"})).unwrap();
        let (stranger, pong) = client.join().unwrap();
        assert_eq!(stranger["ok"], false, "{stranger}");
        assert_eq!(pong["result"], "pong", "{pong}");

        on.switch = AgentSwitch::fixed(true, false);
        on.sync(&ctx);
        assert_eq!(on.status().port, None, "stopped when the switch turned off");
        assert!(!dir.join(CONNECTION_FILE).exists(), "and its connection file is gone");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Without the suite's `AI-MCP` flag and without its own consent, TextureCraft takes no agents
    /// this way. With `--control` the launch options manage the channel.
    #[test]
    fn without_the_flag_or_with_control_nothing_listens() {
        let dir = folder("flag");
        let ctx = egui::Context::default();
        crate::framework::install_headless(&ctx);
        let mut off = agents(&dir, AgentSwitch::fixed(false, true));
        off.sync(&ctx);
        assert_eq!(off.status().port, None);
        let mut control = agents(&dir, AgentSwitch::fixed(true, true)).launched_with_control(7);
        control.sync(&ctx);
        assert!(control.status().launch_flags);
        assert!(!dir.join(CONNECTION_FILE).exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// Without the suite's `AI-MCP` flag the app's own consent lets agents into the open window, as
    /// PhotoCraft's `connectAgents` does: off by default nothing listens; on, the link starts and
    /// publishes the connection `texturecraft-cli mcp` finds; Allow Agent Control off, or the consent
    /// off again, stops it without a restart. The launcher's list means nothing then.
    #[test]
    fn without_the_flag_the_apps_own_consent_lets_agents_in() {
        let dir = folder("own-consent");
        let ctx = egui::Context::default();
        crate::framework::install_headless(&ctx);
        let mut own = agents(&dir, AgentSwitch::fixed(false, true));
        own.sync(&ctx);
        assert!(!own.allowed(), "off by default");
        assert_eq!(own.status().port, None, "no consent, no listener");

        let mut settings = AgentSettings::default();
        own.set(settings.clone(), true).unwrap();
        own.sync(&ctx);
        assert!(own.allowed(), "the app's own consent decides without the flag");
        let port = own.status().port.expect("listening once agents are let in");
        assert!(read_connection(&dir).unwrap().is_some_and(|c| c.port == port), "the CLI finds the window through the connection file");

        settings.allow_agent_control = false;
        own.set(settings.clone(), true).unwrap();
        own.sync(&ctx);
        assert_eq!(own.status().port, None, "Allow Agent Control off refuses agents");
        assert!(!dir.join(CONNECTION_FILE).exists());

        settings.allow_agent_control = true;
        own.set(settings, false).unwrap();
        own.sync(&ctx);
        assert!(!own.allowed());
        assert_eq!(own.status().port, None, "the consent off keeps agents out");
        let _ = std::fs::remove_dir_all(dir);
    }
}
