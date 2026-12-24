mod backend_manager;

use backend_manager::{BackendConnectionInfo, BackendManager};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tauri::{AppHandle, Emitter, Manager, RunEvent, WindowEvent};

fn sync_window_visibility(app: &AppHandle, last_visible: &AtomicBool, hint: Option<bool>) {
    let mut visible = hint.unwrap_or(true);
    if let Some(win) = app.get_webview_window("main") {
        let minimized = win.is_minimized().unwrap_or(false);
        let shown = win.is_visible().unwrap_or(true);
        visible = visible && !minimized && shown;
    }
    let prev = last_visible.swap(visible, Ordering::SeqCst);
    if prev != visible {
        let _ = app.emit("window-visibility", visible);
    }
}

#[tauri::command]
async fn get_backend_connection(state: tauri::State<'_, BackendManager>) -> Result<BackendConnectionInfo, String> {
    Ok(state.get_info().await)
}

#[tauri::command]
async fn is_window_visible(app: AppHandle) -> Result<bool, String> {
    if let Some(win) = app.get_webview_window("main") {
        let minimized = win.is_minimized().unwrap_or(false);
        let shown = win.is_visible().unwrap_or(true);
        return Ok(!minimized && shown);
    }
    Ok(true)
}

#[tauri::command]
async fn restart_backend(
    app: AppHandle,
    state: tauri::State<'_, BackendManager>,
) -> Result<BackendConnectionInfo, String> {
    state.stop().await;
    Ok(state.ensure_started(app).await)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let backend = BackendManager::new();
    let backend_for_exit = backend.clone();
    let backend_after = backend.clone();
    let last_visible = Arc::new(AtomicBool::new(true));

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.unminimize();
                let _ = win.show();
                let _ = win.set_focus();
                let _ = app.emit("window-visibility", true);
            }
        }))
        .manage(backend)
        .invoke_handler(tauri::generate_handler![
            get_backend_connection,
            is_window_visible,
            restart_backend
        ])
        .setup(|app| {
            let handle = app.handle().clone();
            let mgr = app.state::<BackendManager>().inner().clone();
            tauri::async_runtime::spawn(async move {
                mgr.ensure_started(handle).await;
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building J.A.R.V.I.S. Tauri application");

    let vis_ref = last_visible.clone();
    app.run(move |app_handle, event| {
        match event {
            RunEvent::WindowEvent { label, event, .. } if label == "main" => match event {
                WindowEvent::Resized(_) | WindowEvent::Focused(_) | WindowEvent::Moved(_) => {
                    sync_window_visibility(app_handle, &vis_ref, None);
                }
                WindowEvent::Destroyed => {
                    vis_ref.store(false, Ordering::SeqCst);
                }
                _ => {}
            },
            RunEvent::ExitRequested { .. } | RunEvent::Exit => {
                backend_for_exit.stop_blocking();
            }
            _ => {}
        }
    });
    backend_after.stop_blocking();
}
