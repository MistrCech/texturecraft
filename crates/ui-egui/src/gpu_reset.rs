//! After a driver reset the viewport's GPU device is gone and the window cannot draw again. The
//! next frame saves the open project without the GPU (the engine works on the CPU) to its autosave
//! copy, never over the user's own file, and leaves a [`GpuReset`] for the host: it tells the user
//! in a native message box and starts TextureCraft again with the project.
//!
//! A window holds one project; another TextureCraft window is a process of its own with its own
//! device, and recovers by itself.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use texturecraft_engine::formats::RamReservation;

use crate::TextureCraftApp;
use crate::i18n::{tr, trf};

/// What the host does after a driver reset: tell the user, then restart with `reopen`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuReset {
    /// For the native message box, in the interface language
    pub message: String,
    /// The project file the restarted app opens; `None` starts without one
    pub reopen: Option<PathBuf>,
}

impl TextureCraftApp {
    /// Set once the driver reset the GPU: the window cannot draw any more, and the host should
    /// tell the user, restart and exit
    pub fn gpu_reset(&self) -> Option<&GpuReset> {
        self.gpu_reset.as_ref()
    }

    /// Checked at each step of a frame, since the device can be lost in the middle of one: whether
    /// the driver reset the GPU, so the rest of the frame must not use it
    pub(crate) fn gpu_was_reset(&mut self) -> bool {
        poll(self, || crate::user_dir(crate::autosave_name::AUTOSAVE_DIR))
    }
}

/// Marks a process started by [`relaunch`]
const RELAUNCHED_ENV: &str = "TEXTURECRAFT_RESTARTED_AFTER_GPU_RESET";

/// Start this program again with `arguments`, without waiting for it. An AppImage starts its
/// image, not the mounted copy that goes away when this process exits. A process that was itself
/// started this way does not start another: the device can be lost again at once (out of GPU
/// memory opening the same project), and restarts must not repeat without end
pub fn relaunch(arguments: &[std::ffi::OsString]) -> Result<(), String> {
    if std::env::var_os(RELAUNCHED_ENV).is_some() {
        return Err(tr("TextureCraft already restarted once after the graphics driver reset the GPU").to_owned());
    }

    let program = match std::env::var_os("APPIMAGE").filter(|image| !image.is_empty()) {
        Some(image) => PathBuf::from(image),
        None => std::env::current_exe().map_err(|error| error.to_string())?,
    };
    let mut command = craft_update::process::command(&program);
    command.args(arguments).env(RELAUNCHED_ENV, "1");
    craft_update::process::spawn_detached(command)
}

/// Save the project to its recovery folder once the viewport's device was reset. Whether the GPU is gone, so
/// the frame must not use it
fn poll<P: AsRef<Path>>(app: &mut TextureCraftApp, recovery_folder: impl FnOnce() -> P) -> bool {
    if app.device_lost.swap(false, Ordering::AcqRel) {
        log::error!("The graphics driver reset the GPU: saving the project to restart");

        // A stroke still painting or waiting for the GPU to release it has not reached the project
        let stroke_lost = app.session.stroke_active() || app.paint_release.pending();
        let mut reset = recover(app, recovery_folder().as_ref());
        if stroke_lost && app.session.project_open {
            reset.message = format!("{} {}", reset.message, tr("The stroke in progress may be missing."));
        }
        log::error!("{}", reset.message);
        app.gpu_reset = Some(reset);
    }

    app.gpu_reset.is_some()
}

fn recover(app: &mut TextureCraftApp, folder: &Path) -> GpuReset {
    // Finish a pending user save before the host exits, even if the project has closed
    let failed_save = app.finish_save_before_restart();
    let mut reset = recover_project(app, folder);

    // Report a failed user save separately from the recovery save
    if let Some(failed) = failed_save {
        reset.message = format!("{failed} {}", reset.message);
    }

    reset
}

fn recover_project(app: &mut TextureCraftApp, folder: &Path) -> GpuReset {
    if !app.session.project_open {
        return GpuReset { message: tr("The graphics driver reset the GPU. TextureCraft will restart.").to_owned(), reopen: None };
    }

    // Even a clean session cannot establish what its old path will open after relaunch
    match save_copy(app, folder) {
        Ok(copy) => GpuReset {
            message: trf(
                "The graphics driver reset the GPU. The project was saved to {file}. TextureCraft will restart and open it.",
                &[("file", &copy.display())],
            ),
            reopen: Some(copy),
        },
        Err(error) => {
            let message = match app.session.path.as_deref() {
                Some(file) => trf(
                    "The graphics driver reset the GPU, and the recovery copy could not be saved: {error}. TextureCraft will restart without the project. Check the previous project path at {file}.",
                    &[("error", &error), ("file", &file)],
                ),
                None => trf(
                    "The graphics driver reset the GPU, and the project could not be saved: {error}. TextureCraft will restart without it.",
                    &[("error", &error)],
                ),
            };
            GpuReset { message, reopen: None }
        }
    }
}

/// Drop the results of finished MaterialCraft cooks and imports that nobody applied yet: each
/// owns the RAM allowance until it is dropped, and a save cannot start while one does. The cooks
/// are stopped by now, so every worker answers at once
fn release_cook_results(app: &mut TextureCraftApp) {
    for cook in std::mem::take(&mut app.link_cooks) {
        drop(cook.rx.recv());
    }

    for import in std::mem::take(&mut app.link_imports) {
        import.release_result();
    }
}

/// Write the project to its autosave copy in `folder`, as autosave does but at once
fn save_copy(app: &mut TextureCraftApp, folder: &Path) -> Result<PathBuf, String> {
    save_copy_after(app, folder, texturecraft_engine::link_cmds::stop_running_cooks)
}

/// [`save_copy`] with the way to stop the MaterialCraft cooks given (the tests must not end the
/// process-wide cook service)
fn save_copy_after(app: &mut TextureCraftApp, folder: &Path, stop_cooks: impl FnOnce()) -> Result<PathBuf, String> {
    // Waits for a save or autosave in progress; a MaterialCraft cook holding the allowance is stopped, as at exit
    let mut reservation = match RamReservation::for_save() {
        Ok(reservation) => reservation,
        Err(_) => {
            stop_cooks();
            release_cook_results(app);
            RamReservation::for_save().map_err(|error| error.to_string())?
        }
    };

    std::fs::create_dir_all(folder).map_err(|error| error.to_string())?;
    let path = app.autosave_path(folder);
    reservation.save(&path, &app.session.project_snapshot()).map_err(|error| error.to_string())?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use texturecraft_engine::Session;
    use texturecraft_engine::geom::primitives;

    use super::*;

    /// The RAM allowance is one per process, and every save in a parallel test takes it: a test
    /// that holds it as a cook runs in a private process, like the engine's MaterialCraft tests.
    /// Whether this call is that private run
    fn in_private_process() -> bool {
        const CHILD_TEST: &str = "TC_GPU_RESET_CHILD_TEST";

        let thread = std::thread::current();
        let name = thread.name().unwrap();
        if std::env::var(CHILD_TEST).as_deref() == Ok(name) {
            return true;
        }

        let status =
            std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", name, "--nocapture"]).env(CHILD_TEST, name).status().unwrap();
        assert!(status.success(), "{name} returned {status}");
        false
    }

    fn app(session: Session) -> TextureCraftApp {
        TextureCraftApp::new(&eframe::CreationContext::_new_kittest(egui::Context::default()), session)
    }

    /// What wgpu does when the viewport device is lost: run the callback `gpu::init` installs
    fn lose_device(app: &TextureCraftApp, reason: texturecraft_render::wgpu::DeviceLostReason) {
        crate::gpu::device_lost_callback(app.device_lost.clone(), egui::Context::default())(reason, "test".into());
    }

    #[test]
    fn a_driver_reset_saves_the_changed_project_to_a_copy_and_asks_to_reopen_it() {
        let folder = tempfile::tempdir().unwrap();
        let own = folder.path().join("own.tcraft");
        let mut app = app(Session::new_project("hero", primitives::cube(1.0), "builtin:cube", None, 128).unwrap());
        app.session.path = Some(own.display().to_string());
        app.session.modified = true;
        let autosave = folder.path().join("autosave");

        assert!(!poll(&mut app, || &autosave), "nothing happens while the device works");
        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Unknown);
        let stopped = poll(&mut app, || &autosave);

        assert!(stopped, "the frame must not use the lost device");
        let reset = app.gpu_reset().cloned().expect("a restart is requested");
        let copy = reset.reopen.expect("the restart reopens the project");
        assert!(copy.starts_with(&autosave) && copy.is_file(), "the project is saved to its autosave copy: {copy:?}");
        assert!(!own.exists(), "the user's own file is not overwritten");
        assert!(reset.message.contains(&copy.display().to_string()), "the message names the copy: {}", reset.message);
        let reopened = texturecraft_engine::file_cmds::open_path(&copy.display().to_string()).unwrap();
        assert_eq!(reopened.doc.project.name, app.session.doc.project.name);
        assert!(poll(&mut app, || &autosave) && std::fs::read_dir(&autosave).unwrap().count() == 1, "the project is saved once");
    }

    #[test]
    fn a_driver_reset_reopens_the_copy_when_a_clean_projects_file_was_deleted() {
        let folder = tempfile::tempdir().unwrap();
        let own = folder.path().join("own.tcraft");
        let path = own.to_str().unwrap();
        let open = texturecraft_engine::file_cmds::open_path;
        let original = Session::new_project("Original", primitives::cube(1.0), "builtin:cube", None, 128).unwrap();
        original.save_task(path, false).run(None).unwrap();
        let mut app = app(open(path).unwrap());
        std::fs::remove_file(&own).unwrap();
        assert!(!app.session.modified);
        let autosave = folder.path().join("autosave");

        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Unknown);
        assert!(poll(&mut app, || &autosave));

        let copy = app.gpu_reset().unwrap().reopen.as_deref().unwrap();
        assert!(copy.starts_with(&autosave));
        assert_eq!(open(copy.to_str().unwrap()).unwrap().doc.project.name, "Original");
        assert!(!own.exists());
    }

    #[test]
    fn a_driver_reset_reopens_the_copy_when_a_clean_projects_file_was_replaced() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("own.tcraft");
        let path_text = path.to_str().unwrap();
        let open = texturecraft_engine::file_cmds::open_path;
        let original = Session::new_project("Original", primitives::cube(1.0), "builtin:cube", None, 128).unwrap();
        original.save_task(path_text, false).run(None).unwrap();
        let mut app = app(open(path_text).unwrap());
        let replacement = Session::new_project("Replacement", primitives::cube(1.0), "builtin:cube", None, 128).unwrap();
        replacement.save_task(path_text, false).run(None).unwrap();
        assert!(!app.session.modified);
        let autosave = folder.path().join("autosave");

        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Unknown);
        assert!(poll(&mut app, || &autosave));

        let reopened = app.gpu_reset().unwrap().reopen.as_deref().unwrap();
        assert_eq!(open(reopened.to_str().unwrap()).unwrap().doc.project.name, "Original");
        assert!(reopened.starts_with(&autosave));
        assert_eq!(open(path_text).unwrap().doc.project.name, "Replacement");
    }

    #[test]
    fn a_driver_reset_names_the_previous_path_when_the_recovery_copy_fails() {
        let folder = tempfile::tempdir().unwrap();
        let previous = folder.path().join("own.tcraft");
        let path = previous.to_str().unwrap();
        let original = Session::new_project("Original", primitives::cube(1.0), "builtin:cube", None, 128).unwrap();
        original.save_task(path, false).run(None).unwrap();
        let mut app = app(texturecraft_engine::file_cmds::open_path(path).unwrap());
        let blocked = folder.path().join("autosave");
        std::fs::write(&blocked, []).unwrap();

        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Unknown);
        assert!(poll(&mut app, || &blocked));

        let reset = app.gpu_reset().unwrap();
        assert!(reset.reopen.is_none());
        assert!(reset.message.contains("the recovery copy could not be saved"));
        assert!(reset.message.contains(path));
    }

    #[test]
    fn a_driver_reset_reports_a_save_as_that_failed() {
        let folder = tempfile::tempdir().unwrap();
        let blocked = folder.path().join("blocked.tcraft");
        std::fs::create_dir(&blocked).unwrap();
        let mut app = app(Session::new_project("hero", primitives::cube(1.0), "builtin:cube", None, 128).unwrap());
        let autosave = folder.path().join("autosave");

        assert!(app.start_save(blocked.to_str().unwrap(), true, false, false));
        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Unknown);
        assert!(poll(&mut app, || &autosave));

        let reset = app.gpu_reset().cloned().expect("a restart is requested");
        assert!(reset.message.starts_with("Could not save project:"), "the message names the failed save: {}", reset.message);
        assert!(blocked.is_dir());
        assert!(app.session.path.is_none());
        assert!(reset.reopen.is_some_and(|copy| copy.starts_with(&autosave) && copy.is_file()));
    }

    #[test]
    fn a_driver_reset_finishes_a_save_as_before_reopening_the_recovery_copy() {
        let folder = tempfile::tempdir().unwrap();
        let (old, new) = (folder.path().join("old.tcraft"), folder.path().join("new.tcraft"));
        let mut app = app(Session::new_project("hero", primitives::cube(1.0), "builtin:cube", None, 128).unwrap());
        app.session.path = Some(old.display().to_string());
        app.session.modified = false;
        assert!(app.start_save(&new.display().to_string(), true, false, false));

        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Unknown);
        assert!(poll(&mut app, || folder.path().join("autosave")));

        let reset = app.gpu_reset().cloned().expect("a restart is requested");
        let open = texturecraft_engine::file_cmds::open_path;
        assert_eq!(open(new.to_str().unwrap()).unwrap().doc.project.name, "hero");
        let copy = reset.reopen.unwrap();
        assert!(copy.starts_with(folder.path().join("autosave")));
        assert_eq!(open(copy.to_str().unwrap()).unwrap().doc.project.name, "hero");
        assert!(app.save_job.is_none());
    }

    #[test]
    fn a_driver_reset_waits_for_a_save_as_started_before_the_project_was_closed() {
        let folder = tempfile::tempdir().unwrap();
        let new = folder.path().join("new.tcraft");
        let mut app = app(Session::new_project("hero", primitives::cube(1.0), "builtin:cube", None, 128).unwrap());
        app.session.modified = false;
        assert!(app.start_save(&new.display().to_string(), true, false, false));
        app.session.project_open = false;

        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Unknown);
        assert!(poll(&mut app, || folder.path().join("autosave")));

        assert!(app.save_job.is_none() && new.is_file(), "the restart does not leave the user's save behind");
        assert_eq!(app.gpu_reset().and_then(|reset| reset.reopen.clone()), None);
    }

    #[test]
    fn a_recovery_save_drops_a_finished_cook_result_that_holds_the_allowance() {
        use texturecraft_engine::link_cmds::CookedMaterial;

        if !in_private_process() {
            return;
        }

        let folder = tempfile::tempdir().unwrap();
        let mut app = app(Session::new_project("hero", primitives::cube(1.0), "builtin:cube", None, 128).unwrap());
        let interface = serde_json::from_value(serde_json::json!({"name": "cooked", "graph": "", "parameters": [], "inputs": [], "presets": []})).unwrap();
        let (sender, rx) = std::sync::mpsc::channel();
        app.link_cooks.push(crate::LinkCook {
            layer: texturecraft_engine::core::LayerId(0),
            project: app.session.project_id,
            mesh: app.session.mesh_id,
            size: 128,
            baked_inputs: Vec::new(),
            canceled: Default::default(),
            values: Default::default(),
            rx,
        });

        // The result nobody applied yet owns the allowance
        let reservation = RamReservation::for_cook().unwrap();
        sender.send(Ok(CookedMaterial::new(interface, Vec::new(), 128).with_reservation(reservation))).unwrap();
        assert!(RamReservation::for_save().is_err(), "the finished cook holds the allowance");

        let copy = save_copy_after(&mut app, &folder.path().join("autosave"), || {});

        assert!(copy.is_ok_and(|copy| copy.is_file()), "the save starts once the cook result is dropped");
        assert!(app.link_cooks.is_empty());
    }

    #[test]
    fn a_device_the_app_destroys_is_no_reset() {
        let folder = tempfile::tempdir().unwrap();
        let mut app = app(Session::new_project("hero", primitives::cube(1.0), "builtin:cube", None, 128).unwrap());
        app.session.modified = true;

        lose_device(&app, texturecraft_render::wgpu::DeviceLostReason::Destroyed);

        assert!(!poll(&mut app, || folder.path()) && app.gpu_reset().is_none(), "closing the app destroys its device without a restart");
    }
}
