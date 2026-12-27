mod backend_manager;

use backend_manager::{resolve_data_dir, BackendConnectionInfo, BackendManager};
use serde::{Deserialize, Serialize};
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{
    AppHandle, Emitter, LogicalPosition, LogicalSize, Manager, Monitor, Position, RunEvent, Size,
    WebviewUrl, WebviewWindow, WebviewWindowBuilder, WindowEvent, Wry,
};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SavedWindowBounds {
    x: i32,
    y: i32,
    width: u32,
    height: u32,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct StartupDesktopJson {
    general: Option<StartupGeneralJson>,
    floating: Option<StartupFloatingJson>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct StartupGeneralJson {
    start_minimized: Option<bool>,
    startup_mode: Option<String>,
    last_app_mode: Option<String>,
    close_behavior: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct StartupFloatingJson {
    enabled: Option<bool>,
    always_on_top: Option<bool>,
    exclude_from_capture: Option<bool>,
}

pub struct TrayMenuHandles {
    pub status_personality: MenuItem<Wry>,
    pub status_connection: MenuItem<Wry>,
    pub show_floating: MenuItem<Wry>,
    pub hide_floating: MenuItem<Wry>,
    pub toggle_mic: MenuItem<Wry>,
    pub switch_jarvis: MenuItem<Wry>,
    pub switch_friday: MenuItem<Wry>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ShortcutStatus {
    pub id: String,
    pub combo: String,
    pub description: String,
    pub registered: bool,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DesktopPlatformDescriptor {
    pub os: String,
    pub arch: String,
    pub session_type: String,
    pub desktop_environment: Option<String>,
    pub titlebar_style: String,
    pub window_controls_side: String,
    pub transparency_supported: bool,
    pub always_on_top_supported: bool,
    pub shortcut_modifier: String,
    pub tray_supported: bool,
    pub wayland_limitations: Vec<String>,
}

fn detect_linux_session_type() -> String {
    if !cfg!(target_os = "linux") {
        return "native".to_string();
    }
    if let Ok(st) = std::env::var("XDG_SESSION_TYPE") {
        let low = st.trim().to_lowercase();
        if !low.is_empty() {
            return low;
        }
    }
    if std::env::var("WAYLAND_DISPLAY").is_ok() {
        return "wayland".to_string();
    }
    if std::env::var("DISPLAY").is_ok() {
        return "x11".to_string();
    }
    "unknown".to_string()
}

fn build_platform_descriptor() -> DesktopPlatformDescriptor {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let session_type = detect_linux_session_type();
    let desktop_environment = if cfg!(target_os = "linux") {
        std::env::var("XDG_CURRENT_DESKTOP")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    } else {
        None
    };

    let is_macos = os == "macos";
    let is_wayland = os == "linux" && session_type == "wayland";
    let mut wayland_limitations = Vec::new();
    if is_wayland {
        wayland_limitations.push("Global X11 hotkeys may require compositor shortcuts on Wayland.".to_string());
        wayland_limitations.push("Always-on-top & transparent floating overlay placement are compositor-managed.".to_string());
    }

    DesktopPlatformDescriptor {
        os,
        arch,
        session_type,
        desktop_environment,
        titlebar_style: if is_macos {
            "overlay_traffic_lights".to_string()
        } else {
            "custom_native_controls".to_string()
        },
        window_controls_side: if is_macos {
            "left".to_string()
        } else {
            "right".to_string()
        },
        transparency_supported: !is_wayland,
        always_on_top_supported: !is_wayland,
        shortcut_modifier: if is_macos {
            "Cmd".to_string()
        } else {
            "Ctrl".to_string()
        },
        tray_supported: true,
        wayland_limitations,
    }
}

#[tauri::command]
fn get_desktop_platform_info() -> DesktopPlatformDescriptor {
    build_platform_descriptor()
}

#[derive(Debug, Clone, Serialize)]
pub struct MonitorRect {
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    pub scale_factor: f64,
    pub is_primary: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct FloatingLayoutResult {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub monitor: MonitorRect,
}

pub struct FloatingRuntimeState {
    pub mode: Mutex<String>, // "desktop" | "floating" | "background"
    pub always_on_top: Mutex<bool>,
    pub exclude_from_capture: Mutex<bool>,
    pub floating_enabled: Mutex<bool>,
    pub close_to_background: Mutex<bool>,
    pub shortcuts: Mutex<Vec<ShortcutStatus>>,
    pub main_visible: Arc<AtomicBool>,
    pub floating_visible: Arc<AtomicBool>,
    pub pending_fs_exit: Arc<AtomicBool>,
    pub picker_active: Arc<AtomicBool>,
    pub pending_fs_nav: Mutex<Option<String>>,
    pub pending_fs_trans: Mutex<Option<String>>,
    pub last_floating_frame: Mutex<Option<(i32, i32, u32, u32, bool, bool)>>,
    pub last_saved_main_bounds: Mutex<Option<(i32, i32, u32, u32)>>,
}

impl FloatingRuntimeState {
    fn new() -> Self {
        Self {
            mode: Mutex::new("desktop".to_string()),
            always_on_top: Mutex::new(true),
            exclude_from_capture: Mutex::new(true),
            floating_enabled: Mutex::new(true),
            close_to_background: Mutex::new(false),
            shortcuts: Mutex::new(Vec::new()),
            main_visible: Arc::new(AtomicBool::new(true)),
            floating_visible: Arc::new(AtomicBool::new(false)),
            pending_fs_exit: Arc::new(AtomicBool::new(false)),
            picker_active: Arc::new(AtomicBool::new(false)),
            pending_fs_nav: Mutex::new(None),
            pending_fs_trans: Mutex::new(None),
            last_floating_frame: Mutex::new(None),
            last_saved_main_bounds: Mutex::new(None),
        }
    }
}

fn read_startup_settings() -> StartupDesktopJson {
    let p = resolve_data_dir().join("desktop_settings.json");
    fs::read_to_string(p)
        .ok()
        .and_then(|s| serde_json::from_str::<StartupDesktopJson>(&s).ok())
        .unwrap_or_default()
}

fn save_main_window_bounds(win: &WebviewWindow) {
    if is_macos_window_fullscreen(win)
        || win.is_minimized().unwrap_or(false)
        || !win.is_visible().unwrap_or(true)
    {
        return;
    }
    let scale = win.scale_factor().unwrap_or(2.0).max(1.0);
    let Ok(pos) = win.outer_position() else {
        return;
    };
    let Ok(sz) = win.inner_size() else {
        return;
    };
    let w = (sz.width as f64 / scale).round() as u32;
    let h = (sz.height as f64 / scale).round() as u32;
    if w < 520 || h < 420 {
        return;
    }
    let x = (pos.x as f64 / scale).round() as i32;
    let y = (pos.y as f64 / scale).round() as i32;
    let key = (x, y, w, h);
    let st = win.app_handle().state::<FloatingRuntimeState>();
    if st.last_saved_main_bounds.lock().ok().and_then(|g| *g) == Some(key) {
        return;
    }
    if let Ok(mut g) = st.last_saved_main_bounds.lock() {
        *g = Some(key);
    }
    let bounds = SavedWindowBounds {
        x,
        y,
        width: w,
        height: h,
    };
    let data_dir = resolve_data_dir();
    let _ = fs::create_dir_all(&data_dir);
    let path = data_dir.join("window_bounds.json");
    if let Ok(raw) = serde_json::to_string(&bounds) {
        let _ = fs::write(path, raw);
    }
}

fn restore_main_window_bounds(app: &AppHandle, win: &WebviewWindow) {
    let path = resolve_data_dir().join("window_bounds.json");
    let Ok(raw) = fs::read_to_string(path) else {
        return;
    };
    let Ok(b) = serde_json::from_str::<SavedWindowBounds>(&raw) else {
        return;
    };
    if b.width < 620 || b.height < 520 {
        return;
    }
    let monitors = collect_monitors(app);
    let cx = b.x + (b.width as i32) / 2;
    let cy = b.y + (b.height as i32) / 2;
    let target = pick_monitor_for_point(&monitors, cx, cy);
    let clamped_w = b.width.min(target.width.max(620) as u32);
    let clamped_h = b.height.min(target.height.max(520) as u32);
    let min_x = target.x;
    let max_x = (target.x + target.width - clamped_w as i32).max(min_x);
    let min_y = target.y;
    let max_y = (target.y + target.height - clamped_h as i32).max(min_y);
    let nx = b.x.clamp(min_x, max_x);
    let ny = b.y.clamp(min_y, max_y);
    let _ = win.set_size(Size::Logical(LogicalSize::new(clamped_w as f64, clamped_h as f64)));
    let _ = win.set_position(Position::Logical(LogicalPosition::new(nx as f64, ny as f64)));
}

fn is_macos_window_fullscreen(win: &WebviewWindow) -> bool {
    #[cfg(target_os = "macos")]
    {
        use objc2_app_kit::{NSWindow, NSWindowStyleMask};
        if let Ok(ns_ptr) = win.ns_window() {
            if !ns_ptr.is_null() {
                unsafe {
                    let ns_win = &*(ns_ptr as *const NSWindow);
                    return ns_win.styleMask().contains(NSWindowStyleMask::FullScreen);
                }
            }
        }
    }
    win.is_fullscreen().unwrap_or(false)
}

fn complete_post_fullscreen_transition(app: &AppHandle) {
    let st = app.state::<FloatingRuntimeState>();
    if !st.pending_fs_exit.swap(false, Ordering::SeqCst) {
        return;
    }
    let mode = st.mode.lock().map(|g| g.clone()).unwrap_or_default();
    let nav_copy = st.pending_fs_nav.lock().ok().and_then(|mut g| g.take());
    let trans_copy = st
        .pending_fs_trans
        .lock()
        .ok()
        .and_then(|mut g| g.take())
        .unwrap_or_else(|| "desktop-to-floating".to_string());

    if mode == "desktop" {
        return;
    }

    if let Some(mw) = app.get_webview_window("main") {
        let _ = mw.hide();
    }
    emit_visibility(app, "main", false);

    // Second-pass guard in case macOS AppKit re-orders the exited window 100ms after Resized
    let app_guard = app.clone();
    tauri::async_runtime::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(140)).await;
        let cur = app_guard
            .state::<FloatingRuntimeState>()
            .mode
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        if cur != "desktop" {
            let app_ui = app_guard.clone();
            let _ = app_guard.run_on_main_thread(move || {
                if let Some(mw) = app_ui.get_webview_window("main") {
                    if mw.is_visible().unwrap_or(false) {
                        let _ = mw.hide();
                    }
                }
                emit_visibility(&app_ui, "main", false);
            });
        }
    });

    if mode == "floating" {
        if let Some(fw) = app.get_webview_window("floating") {
            let aot_now = st.always_on_top.lock().map(|g| *g).unwrap_or(true);
            let _ = fw.set_focusable(false);
            let _ = fw.show();
            configure_macos_floating_window(&fw, aot_now, true);
            emit_visibility(app, "floating", true);
            let _ = fw.emit("mode-transition", trans_copy);
            if let Some(act) = nav_copy {
                let _ = fw.emit("floating-nav-action", act);
            }
        }
    }
}

fn monitor_to_work_rect(m: &Monitor, primary_name: Option<&str>) -> MonitorRect {
    let scale = m.scale_factor().max(1.0);
    let wa = m.work_area();
    let x = (wa.position.x as f64 / scale).round() as i32;
    let y = (wa.position.y as f64 / scale).round() as i32;
    let w = (wa.size.width as f64 / scale).round() as i32;
    let h = (wa.size.height as f64 / scale).round() as i32;
    let name = m
        .name()
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("display-{}x{}", w, h));
    let is_primary = primary_name.map(|p| p == name).unwrap_or(false);
    MonitorRect {
        name,
        x,
        y,
        width: w.max(320),
        height: h.max(240),
        scale_factor: scale,
        is_primary,
    }
}

fn collect_monitors(app: &AppHandle) -> Vec<MonitorRect> {
    let primary_name = app
        .primary_monitor()
        .ok()
        .flatten()
        .and_then(|m| m.name().map(|s| s.to_string()));
    let list = app.available_monitors().unwrap_or_default();
    let mut out: Vec<MonitorRect> = list
        .iter()
        .map(|m| monitor_to_work_rect(m, primary_name.as_deref()))
        .collect();
    if out.is_empty() {
        out.push(MonitorRect {
            name: "default".to_string(),
            x: 0,
            y: 25,
            width: 1440,
            height: 840,
            scale_factor: 2.0,
            is_primary: true,
        });
    }
    out
}

fn pick_monitor_for_point(monitors: &[MonitorRect], px: i32, py: i32) -> MonitorRect {
    for m in monitors {
        if px >= m.x && px < (m.x + m.width) && py >= m.y && py < (m.y + m.height) {
            return m.clone();
        }
    }
    // Nearest monitor fallback if disconnected monitor coordinate fell outside current displays
    let mut best = monitors[0].clone();
    let mut best_dist = i64::MAX;
    for m in monitors {
        let cx = m.x + m.width / 2;
        let cy = m.y + m.height / 2;
        let dx = (px - cx) as i64;
        let dy = (py - cy) as i64;
        let d = dx * dx + dy * dy;
        if d < best_dist {
            best_dist = d;
            best = m.clone();
        }
    }
    best
}

fn clamp_floating_pos(
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    m: &MonitorRect,
    margin: i32,
    snap_edges: bool,
) -> (i32, i32) {
    let safe_margin = margin.clamp(0, 64);
    let min_x = m.x + safe_margin;
    let max_x = (m.x + m.width - w - safe_margin).max(min_x);
    let min_y = m.y + safe_margin;
    let max_y = (m.y + m.height - h - safe_margin).max(min_y);

    let mut nx = x.clamp(min_x, max_x);
    let mut ny = y.clamp(min_y, max_y);

    if snap_edges {
        let snap_thresh = 18;
        if (nx - min_x).abs() <= snap_thresh {
            nx = min_x;
        } else if (max_x - nx).abs() <= snap_thresh {
            nx = max_x;
        }
        if (ny - min_y).abs() <= snap_thresh {
            ny = min_y;
        } else if (max_y - ny).abs() <= snap_thresh {
            ny = max_y;
        }
    }
    (nx, ny)
}

fn emit_visibility(app: &AppHandle, label: &str, visible: bool) {
    let state = app.state::<FloatingRuntimeState>();
    let target_flag = if label == "floating" {
        &state.floating_visible
    } else {
        &state.main_visible
    };
    target_flag.store(visible, Ordering::SeqCst);
    let _ = app.emit_to(label, "window-visibility", visible);
}

fn sync_window_visibility(app: &AppHandle, last_visible: &AtomicBool, label: &str, hint: Option<bool>) {
    let mut visible = hint.unwrap_or(true);
    if let Some(win) = app.get_webview_window(label) {
        let minimized = win.is_minimized().unwrap_or(false);
        let shown = win.is_visible().unwrap_or(true);
        visible = visible && !minimized && shown;
    }
    let prev = last_visible.swap(visible, Ordering::SeqCst);
    if prev != visible {
        let _ = app.emit_to(label, "window-visibility", visible);
    }
}

fn configure_macos_floating_window(win: &WebviewWindow, always_on_top: bool, order_front: bool) {
    #[cfg(target_os = "macos")]
    {
        let win_c = win.clone();
        let picker_open = win
            .app_handle()
            .state::<FloatingRuntimeState>()
            .picker_active
            .load(Ordering::SeqCst);
        let _ = win.with_webview(move |webview| {
            use objc2_app_kit::{
                NSScreenSaverWindowLevel, NSWindow, NSWindowCollectionBehavior,
            };
            let ns_ptr = webview.ns_window();
            if !ns_ptr.is_null() {
                unsafe {
                    let ns_win = &*(ns_ptr as *const NSWindow);
                    ns_win.setHidesOnDeactivate(false);
                    ns_win.setCanHide(false);
                    let behavior = NSWindowCollectionBehavior::CanJoinAllSpaces
                        | NSWindowCollectionBehavior::FullScreenAuxiliary
                        | NSWindowCollectionBehavior::Stationary
                        | NSWindowCollectionBehavior::IgnoresCycle;
                    ns_win.setCollectionBehavior(behavior);
                    // Drop below NSModalPanelWindowLevel (8) while Finder/file picker is open so NSOpenPanel stays in front.
                    let target_level = if picker_open {
                        0
                    } else if always_on_top {
                        NSScreenSaverWindowLevel
                    } else {
                        0
                    };
                    ns_win.setLevel(target_level);
                    if order_front && always_on_top && !picker_open && win_c.is_visible().unwrap_or(false) {
                        ns_win.orderFrontRegardless();
                    }
                }
            }
        });
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (win, always_on_top, order_front);
    }
}

fn ensure_floating_window(app: &AppHandle) -> Result<WebviewWindow, String> {
    if let Some(win) = app.get_webview_window("floating") {
        return Ok(win);
    }
    let monitors = collect_monitors(app);
    let primary = monitors
        .iter()
        .find(|m| m.is_primary)
        .unwrap_or(&monitors[0])
        .clone();
    let default_w = 144.0;
    let default_h = 144.0;
    let init_x = (primary.x + primary.width - 144 - 24).max(primary.x + 16) as f64;
    let init_y = (primary.y + primary.height - 144 - 24).max(primary.y + 16) as f64;

    let win = WebviewWindowBuilder::new(
        app,
        "floating",
        WebviewUrl::App("index.html?view=floating".into()),
    )
    .title("J.A.R.V.I.S. Floating")
    .inner_size(default_w, default_h)
    .position(init_x, init_y)
    .transparent(true)
    .decorations(false)
    .shadow(false)
    .always_on_top(true)
    .resizable(false)
    .disable_drag_drop_handler()
    .skip_taskbar(true)
    .visible(false)
    .focused(false)
    .visible_on_all_workspaces(true)
    .content_protected(true)
    .build()
    .map_err(|e| e.to_string())?;

    let _ = win.set_focusable(false);
    configure_macos_floating_window(&win, true, false);
    Ok(win)
}

fn apply_app_mode(app: &AppHandle, target_mode: &str, nav_action: Option<String>) -> Result<String, String> {
    let requested = match target_mode {
        "desktop" | "floating" | "background" => target_mode,
        other => return Err(format!("Unknown app mode: {}", other)),
    };

    let state = app.state::<FloatingRuntimeState>();
    let float_enabled = state.floating_enabled.lock().map(|g| *g).unwrap_or(true);
    let mode = if requested == "floating" && !float_enabled {
        "desktop".to_string()
    } else {
        requested.to_string()
    };

    let prev_mode = {
        let mut guard = state.mode.lock().map_err(|_| "Mode lock poisoned".to_string())?;
        let prev = guard.clone();
        *guard = mode.clone();
        prev
    };

    let _ = app.emit("app-mode-changed", &mode);

    if mode == "desktop" {
        state.pending_fs_exit.store(false, Ordering::SeqCst);
        if let Ok(mut g) = state.pending_fs_nav.lock() {
            *g = None;
        }
        if let Ok(mut g) = state.pending_fs_trans.lock() {
            *g = None;
        }
        if let Some(main_win) = app.get_webview_window("main") {
            let _ = main_win.unminimize();
            let _ = main_win.show();
            let _ = main_win.set_focus();
            emit_visibility(app, "main", true);
            if prev_mode == "floating" {
                let _ = main_win.emit("mode-transition", "floating-to-desktop");
            }
            if let Some(act) = nav_action {
                let _ = main_win.emit("desktop-nav-action", act);
            }
            let app_recheck = app.clone();
            tauri::async_runtime::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_millis(90)).await;
                let still_desktop = app_recheck
                    .state::<FloatingRuntimeState>()
                    .mode
                    .lock()
                    .map(|g| g.as_str() == "desktop")
                    .unwrap_or(false);
                if still_desktop {
                    let app_ui = app_recheck.clone();
                    let _ = app_recheck.run_on_main_thread(move || {
                        emit_visibility(&app_ui, "main", true);
                    });
                }
            });
        }
        if let Some(float_win) = app.get_webview_window("floating") {
            emit_visibility(app, "floating", false);
            let _ = float_win.emit("mode-transition", "floating-to-desktop");
            let app_clone = app.clone();
            tauri::async_runtime::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_millis(75)).await;
                let still_desktop = app_clone
                    .state::<FloatingRuntimeState>()
                    .mode
                    .lock()
                    .map(|g| g.as_str() == "desktop")
                    .unwrap_or(false);
                if still_desktop {
                    if let Some(fw) = app_clone.get_webview_window("floating") {
                        let _ = fw.set_focusable(false);
                        let _ = fw.hide();
                    }
                }
            });
        }
    } else if mode == "floating" {
        let float_win = ensure_floating_window(app)?;
        let aot = state.always_on_top.lock().map(|g| *g).unwrap_or(true);
        let protected = state.exclude_from_capture.lock().map(|g| *g).unwrap_or(true);
        #[cfg(not(target_os = "macos"))]
        let _ = float_win.set_always_on_top(aot);
        let _ = float_win.set_content_protected(protected);
        let _ = float_win.set_focusable(false);
        let transition_name = if prev_mode == "background" {
            "background-to-floating"
        } else {
            "desktop-to-floating"
        };

        let was_fullscreen = app
            .get_webview_window("main")
            .map(|mw| is_macos_window_fullscreen(&mw) || mw.is_fullscreen().unwrap_or(false))
            .unwrap_or(false);

        if was_fullscreen {
            state.pending_fs_exit.store(true, Ordering::SeqCst);
            if let Ok(mut g) = state.pending_fs_nav.lock() {
                *g = nav_action;
            }
            if let Ok(mut g) = state.pending_fs_trans.lock() {
                *g = Some(transition_name.to_string());
            }
            if let Some(main_win) = app.get_webview_window("main") {
                let mw_c = main_win.clone();
                let _ = app.run_on_main_thread(move || {
                    let _ = mw_c.set_fullscreen(false);
                });
            }
            let app_clone = app.clone();
            tauri::async_runtime::spawn(async move {
                // Wait for real AppKit fullscreen exit (fallback cap ~1.6s if Resized doesn't fire)
                for _ in 0..32 {
                    if !app_clone
                        .state::<FloatingRuntimeState>()
                        .pending_fs_exit
                        .load(Ordering::SeqCst)
                    {
                        return;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                }
                let app_ui = app_clone.clone();
                let _ = app_clone.run_on_main_thread(move || {
                    complete_post_fullscreen_transition(&app_ui);
                });
            });
        } else {
            // Pause main WebGL loop immediately so both GPU canvases never contend during transition
            emit_visibility(app, "main", false);
            let _ = float_win.show();
            configure_macos_floating_window(&float_win, aot, true);
            emit_visibility(app, "floating", true);
            let _ = float_win.emit("mode-transition", transition_name);
            if let Some(act) = nav_action {
                let _ = float_win.emit("floating-nav-action", act);
            }
            if let Some(main_win) = app.get_webview_window("main") {
                let _ = main_win.emit("mode-transition", transition_name);
                let _ = main_win.hide();
            }
        }
    } else {
        // Background mode: pause all rendering and hide both windows while keeping wake-word & backend alive
        if let Some(float_win) = app.get_webview_window("floating") {
            let _ = float_win.emit("mode-transition", "floating-to-background");
        }
        let main_was_fs = app
            .get_webview_window("main")
            .map(|mw| is_macos_window_fullscreen(&mw) || mw.is_fullscreen().unwrap_or(false))
            .unwrap_or(false);
        if main_was_fs {
            state.pending_fs_exit.store(true, Ordering::SeqCst);
            if let Ok(mut g) = state.pending_fs_nav.lock() {
                *g = None;
            }
            if let Ok(mut g) = state.pending_fs_trans.lock() {
                *g = None;
            }
            if let Some(main_win) = app.get_webview_window("main") {
                let mw_c = main_win.clone();
                let _ = app.run_on_main_thread(move || {
                    let _ = mw_c.set_fullscreen(false);
                });
            }
            let app_c = app.clone();
            tauri::async_runtime::spawn(async move {
                for _ in 0..32 {
                    if !app_c
                        .state::<FloatingRuntimeState>()
                        .pending_fs_exit
                        .load(Ordering::SeqCst)
                    {
                        return;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                }
                let app_ui = app_c.clone();
                let _ = app_c.run_on_main_thread(move || {
                    complete_post_fullscreen_transition(&app_ui);
                });
            });
        } else {
            if let Some(main_win) = app.get_webview_window("main") {
                let _ = main_win.hide();
            }
            emit_visibility(app, "main", false);
        }
        let app_clone = app.clone();
        tauri::async_runtime::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(220)).await;
            let still_bg = app_clone
                .state::<FloatingRuntimeState>()
                .mode
                .lock()
                .map(|g| g.as_str() == "background")
                .unwrap_or(false);
            if still_bg {
                if let Some(fw) = app_clone.get_webview_window("floating") {
                    let _ = fw.set_focusable(false);
                    let _ = fw.hide();
                }
                emit_visibility(&app_clone, "floating", false);
            }
        });
    }

    Ok(mode)
}

async fn call_backend_post(app: &AppHandle, path: &str) {
    let mgr = app.state::<BackendManager>().inner().clone();
    let info = mgr.get_info().await;
    if info.url.is_empty() {
        return;
    }
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(4))
        .build();
    if let Ok(c) = client {
        let mut req = c.post(format!("{}{}", info.url, path));
        if !info.token.is_empty() {
            req = req.header("X-Jarvis-Token", info.token);
        }
        let _ = req.send().await;
    }
}

#[tauri::command]
async fn get_backend_connection(
    state: tauri::State<'_, BackendManager>,
) -> Result<BackendConnectionInfo, String> {
    Ok(state.get_info().await)
}

#[tauri::command]
async fn is_window_visible(window: WebviewWindow) -> Result<bool, String> {
    let minimized = window.is_minimized().unwrap_or(false);
    let shown = window.is_visible().unwrap_or(true);
    Ok(!minimized && shown)
}

#[tauri::command]
async fn restart_backend(
    app: AppHandle,
    state: tauri::State<'_, BackendManager>,
) -> Result<BackendConnectionInfo, String> {
    state.stop().await;
    Ok(state.ensure_started(app).await)
}

#[tauri::command]
fn get_app_mode(state: tauri::State<'_, FloatingRuntimeState>) -> String {
    state
        .mode
        .lock()
        .map(|g| g.clone())
        .unwrap_or_else(|_| "desktop".to_string())
}

#[tauri::command]
fn switch_app_mode(
    app: AppHandle,
    mode: String,
    nav_action: Option<String>,
) -> Result<String, String> {
    apply_app_mode(&app, mode.trim(), nav_action)
}

#[tauri::command]
fn get_floating_monitors(app: AppHandle) -> Vec<MonitorRect> {
    collect_monitors(&app)
}

#[tauri::command]
fn set_floating_frame(
    app: AppHandle,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    focusable: bool,
    always_on_top: bool,
    margin: i32,
    snap_edges: bool,
) -> Result<FloatingLayoutResult, String> {
    let win = ensure_floating_window(&app)?;
    if let Ok(mut g) = app.state::<FloatingRuntimeState>().always_on_top.lock() {
        *g = always_on_top;
    }
    let monitors = collect_monitors(&app);
    let target_m = pick_monitor_for_point(&monitors, x + (width as i32) / 2, y + (height as i32) / 2);
    let (cx, cy) = clamp_floating_pos(
        x,
        y,
        width as i32,
        height as i32,
        &target_m,
        margin,
        snap_edges,
    );

    let st = app.state::<FloatingRuntimeState>();
    let next_tuple = (cx, cy, width, height, focusable, always_on_top);
    let prev_tuple = st.last_floating_frame.lock().ok().and_then(|g| *g);
    if prev_tuple != Some(next_tuple) {
        if let Ok(mut g) = st.last_floating_frame.lock() {
            *g = Some(next_tuple);
        }
        let size_changed = prev_tuple.map(|p| (p.2, p.3) != (width, height)).unwrap_or(true);
        let pos_changed = prev_tuple.map(|p| (p.0, p.1) != (cx, cy)).unwrap_or(true);
        let focus_changed = prev_tuple.map(|p| p.4 != focusable).unwrap_or(true);
        let aot_changed = prev_tuple.map(|p| p.5 != always_on_top).unwrap_or(true);

        if focus_changed {
            let _ = win.set_focusable(focusable);
        }
        if size_changed {
            let _ = win.set_size(Size::Logical(LogicalSize::new(width as f64, height as f64)));
        }
        if pos_changed {
            let _ = win.set_position(Position::Logical(LogicalPosition::new(cx as f64, cy as f64)));
        }
        #[cfg(not(target_os = "macos"))]
        if aot_changed {
            let _ = win.set_always_on_top(always_on_top);
        }
        if aot_changed || size_changed {
            let is_floating_mode = st.mode.lock().map(|g| g.as_str() == "floating").unwrap_or(false);
            configure_macos_floating_window(&win, always_on_top, is_floating_mode);
        }
    }
    if focusable {
        let _ = win.set_focus();
    }

    Ok(FloatingLayoutResult {
        x: cx,
        y: cy,
        width,
        height,
        monitor: target_m,
    })
}

#[tauri::command]
fn set_floating_capture_excluded(app: AppHandle, excluded: bool) -> Result<(), String> {
    let st = app.state::<FloatingRuntimeState>();
    if let Ok(mut g) = st.exclude_from_capture.lock() {
        *g = excluded;
    }
    if let Some(win) = app.get_webview_window("floating") {
        let _ = win.set_content_protected(excluded);
    }
    Ok(())
}

#[tauri::command]
fn set_floating_always_on_top(app: AppHandle, always_on_top: bool) -> Result<(), String> {
    let st = app.state::<FloatingRuntimeState>();
    if let Ok(mut g) = st.always_on_top.lock() {
        *g = always_on_top;
    }
    let is_floating = st.mode.lock().map(|g| g.as_str() == "floating").unwrap_or(false);
    if let Some(win) = app.get_webview_window("floating") {
        #[cfg(not(target_os = "macos"))]
        let _ = win.set_always_on_top(always_on_top);
        configure_macos_floating_window(&win, always_on_top, is_floating);
    }
    Ok(())
}

#[tauri::command]
fn set_floating_enabled(app: AppHandle, enabled: bool) -> Result<(), String> {
    let st = app.state::<FloatingRuntimeState>();
    if let Ok(mut g) = st.floating_enabled.lock() {
        *g = enabled;
    }
    if !enabled {
        let is_floating = st.mode.lock().map(|g| g.as_str() == "floating").unwrap_or(false);
        if is_floating {
            let _ = apply_app_mode(&app, "desktop", None);
        }
    }
    Ok(())
}

#[tauri::command]
fn set_floating_picker_active(app: AppHandle, active: bool) -> Result<(), String> {
    let st = app.state::<FloatingRuntimeState>();
    st.picker_active.store(active, Ordering::SeqCst);
    let aot = st.always_on_top.lock().map(|g| *g).unwrap_or(true);
    let is_floating = st.mode.lock().map(|g| g.as_str() == "floating").unwrap_or(false);
    if let Some(fw) = app.get_webview_window("floating") {
        if active {
            let _ = fw.set_focusable(true);
            configure_macos_floating_window(&fw, aot, false);
        } else {
            configure_macos_floating_window(&fw, aot, is_floating);
            if is_floating {
                let _ = fw.set_focusable(true);
                let _ = fw.set_focus();
            }
        }
    }
    Ok(())
}

#[tauri::command]
fn focus_floating_window(app: AppHandle) -> Result<(), String> {
    let st = app.state::<FloatingRuntimeState>();
    let aot = st.always_on_top.lock().map(|g| *g).unwrap_or(true);
    if let Some(fw) = app.get_webview_window("floating") {
        let _ = fw.set_focusable(true);
        configure_macos_floating_window(&fw, aot, false);
        let _ = fw.set_focus();
    }
    Ok(())
}

#[tauri::command]
fn start_floating_drag(window: WebviewWindow) -> Result<(), String> {
    window.start_dragging().map_err(|e| e.to_string())
}

#[tauri::command]
fn get_floating_position(app: AppHandle) -> Result<FloatingLayoutResult, String> {
    let win = ensure_floating_window(&app)?;
    let scale = win.scale_factor().unwrap_or(2.0).max(1.0);
    let pos = win.outer_position().map_err(|e| e.to_string())?;
    let sz = win.outer_size().map_err(|e| e.to_string())?;
    let lx = (pos.x as f64 / scale).round() as i32;
    let ly = (pos.y as f64 / scale).round() as i32;
    let lw = (sz.width as f64 / scale).round().max(1.0) as u32;
    let lh = (sz.height as f64 / scale).round().max(1.0) as u32;
    let monitors = collect_monitors(&app);
    let mon = pick_monitor_for_point(&monitors, lx + (lw as i32) / 2, ly + (lh as i32) / 2);
    Ok(FloatingLayoutResult {
        x: lx,
        y: ly,
        width: lw,
        height: lh,
        monitor: mon,
    })
}

#[tauri::command]
fn get_shortcut_status(state: tauri::State<'_, FloatingRuntimeState>) -> Vec<ShortcutStatus> {
    state
        .shortcuts
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default()
}

#[tauri::command]
fn set_close_behavior(state: tauri::State<'_, FloatingRuntimeState>, minimize_to_tray: bool) {
    if let Ok(mut g) = state.close_to_background.lock() {
        *g = minimize_to_tray;
    }
}

#[tauri::command]
fn send_native_notification(title: String, body: String) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let esc = |s: &str| {
            s.replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', " ")
                .replace('\r', " ")
        };
        let t = esc(title.trim());
        let b = esc(body.trim());
        let script = format!("display notification \"{}\" with title \"{}\"", b, t);
        std::process::Command::new("/usr/bin/osascript")
            .args(["-e", &script])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    #[cfg(target_os = "linux")]
    {
        let clean_t = title.trim().replace('\n', " ");
        let clean_b = body.trim().replace('\n', " ");
        let _ = std::process::Command::new("notify-send")
            .args(["--app-name=JARVIS", &clean_t, &clean_b])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn();
    }
    #[cfg(target_os = "windows")]
    {
        let esc = |s: &str| s.replace('\'', "''").replace('\n', " ").replace('\r', " ");
        let t = esc(title.trim());
        let b = esc(body.trim());
        let ps = format!(
            "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null; \
            $xml = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02); \
            $nodes = $xml.GetElementsByTagName('text'); \
            $nodes.Item(0).AppendChild($xml.CreateTextNode('{}')) > $null; \
            $nodes.Item(1).AppendChild($xml.CreateTextNode('{}')) > $null; \
            $toast = [Windows.UI.Notifications.ToastNotification]::new($xml); \
            [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('JARVIS').Show($toast)",
            t, b
        );
        let _ = std::process::Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", &ps])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn();
    }
    Ok(())
}

#[tauri::command]
fn open_system_privacy_pane(pane: String) -> Result<(), String> {
    let key = pane.trim().to_lowercase();
    #[cfg(target_os = "macos")]
    {
        let url = match key.as_str() {
            "microphone" => "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
            "camera" => "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera",
            "screen_recording" => "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
            "accessibility" => "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
            "automation" => "x-apple.systempreferences:com.apple.preference.security?Privacy_Automation",
            "bluetooth" => "x-apple.systempreferences:com.apple.preference.security?Privacy_Bluetooth",
            "notifications" => "x-apple.systempreferences:com.apple.Notifications-Settings.extension",
            "files" => "x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles",
            _ => "x-apple.systempreferences:com.apple.preference.security?Privacy",
        };
        std::process::Command::new("/usr/bin/open")
            .arg(url)
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    #[cfg(target_os = "windows")]
    {
        let uri = match key.as_str() {
            "microphone" => "ms-settings:privacy-microphone",
            "camera" => "ms-settings:privacy-webcam",
            "notifications" => "ms-settings:notifications",
            "bluetooth" => "ms-settings:bluetooth",
            "wifi" => "ms-settings:network-wifi",
            "files" => "ms-settings:privacy-broadfilesystemaccess",
            _ => "ms-settings:privacy",
        };
        std::process::Command::new("explorer")
            .arg(uri)
            .spawn()
            .map_err(|e| e.to_string())?;
    }
    #[cfg(target_os = "linux")]
    {
        let panel = match key.as_str() {
            "microphone" | "camera" | "screen_recording" => "privacy",
            "notifications" => "notifications",
            "bluetooth" => "bluetooth",
            "wifi" => "wifi",
            _ => "privacy",
        };
        if std::process::Command::new("gnome-control-center")
            .arg(panel)
            .spawn()
            .is_err()
        {
            let _ = std::process::Command::new("systemsettings").spawn();
        }
    }
    Ok(())
}

#[tauri::command]
fn open_macos_privacy_pane(pane: String) -> Result<(), String> {
    open_system_privacy_pane(pane)
}

#[tauri::command]
fn simulate_system_wake(app: AppHandle) {
    let _ = app.emit("system-wake", true);
}

fn mic_shortcut_hint() -> &'static str {
    if cfg!(target_os = "macos") {
        "⌥M"
    } else {
        "Alt+M"
    }
}

#[tauri::command]
fn sync_tray_state(
    app: AppHandle,
    personality_name: String,
    personality_id: String,
    status_label: String,
    mic_active: bool,
    mic_muted: bool,
    floating_enabled: bool,
) {
    if let Some(handles) = app.try_state::<TrayMenuHandles>() {
        let _ = handles
            .status_personality
            .set_text(format!("Personality: {}", personality_name));
        let _ = handles
            .status_connection
            .set_text(format!("Status: {}", status_label));
        let _ = handles.show_floating.set_enabled(floating_enabled);
        let hint = mic_shortcut_hint();
        let mic_txt = if !mic_active {
            format!("Enable Voice Mic ({})", hint)
        } else if mic_muted {
            format!("Unmute Microphone ({})", hint)
        } else {
            format!("Mute Microphone ({})", hint)
        };
        let _ = handles.toggle_mic.set_text(mic_txt);
        let is_friday = personality_id.eq_ignore_ascii_case("friday");
        let _ = handles.switch_jarvis.set_text(if !is_friday {
            "✓ J.A.R.V.I.S."
        } else {
            "Switch to J.A.R.V.I.S."
        });
        let _ = handles.switch_friday.set_text(if is_friday {
            "✓ FRIDAY"
        } else {
            "Switch to FRIDAY"
        });
    }
}

#[tauri::command]
fn emit_sync_event(app: AppHandle, event_name: String, payload: serde_json::Value) {
    let _ = app.emit(&event_name, payload);
}

#[tauri::command]
fn quit_application(app: AppHandle) {
    app.exit(0);
}

fn setup_tray_menu(app: &AppHandle) -> Result<(), String> {
    let status_personality =
        MenuItem::with_id(app, "status_personality", "Personality: J.A.R.V.I.S.", false, None::<&str>)
            .map_err(|e| e.to_string())?;
    let status_connection =
        MenuItem::with_id(app, "status_connection", "Status: Connecting…", false, None::<&str>)
            .map_err(|e| e.to_string())?;
    let (open_lbl, show_lbl, mic_lbl, pref_lbl, quit_lbl) = if cfg!(target_os = "macos") {
        (
            "Open JARVIS (⌥⇧J)",
            "Show Floating Assistant (⌥J)",
            "Mute Microphone (⌥M)",
            "Preferences… (⌘,)",
            "Quit JARVIS (⌘Q)",
        )
    } else {
        (
            "Open JARVIS (Alt+Shift+J)",
            "Show Floating Assistant (Alt+J)",
            "Mute Microphone (Alt+M)",
            "Preferences… (Ctrl+,)",
            "Quit JARVIS (Ctrl+Q)",
        )
    };
    let open_app = MenuItem::with_id(app, "open_app", open_lbl, true, None::<&str>)
        .map_err(|e| e.to_string())?;
    let show_float = MenuItem::with_id(app, "show_floating", show_lbl, true, None::<&str>)
        .map_err(|e| e.to_string())?;
    let hide_float = MenuItem::with_id(app, "hide_floating", "Hide Floating Assistant", true, None::<&str>)
        .map_err(|e| e.to_string())?;
    let new_chat = MenuItem::with_id(app, "new_chat", "New Conversation", true, None::<&str>)
        .map_err(|e| e.to_string())?;
    let toggle_mic = MenuItem::with_id(app, "toggle_mic", mic_lbl, true, None::<&str>)
        .map_err(|e| e.to_string())?;
    let switch_jarvis = MenuItem::with_id(app, "switch_jarvis", "✓ J.A.R.V.I.S.", true, None::<&str>)
        .map_err(|e| e.to_string())?;
    let switch_friday = MenuItem::with_id(app, "switch_friday", "Switch to FRIDAY", true, None::<&str>)
        .map_err(|e| e.to_string())?;
    let dash_memory = MenuItem::with_id(app, "dash_memory", "Memory Dashboard", true, None::<&str>)
        .map_err(|e| e.to_string())?;
    let dash_vision = MenuItem::with_id(app, "dash_vision", "Computer Vision", true, None::<&str>)
        .map_err(|e| e.to_string())?;
    let dash_tasks = MenuItem::with_id(app, "dash_tasks", "Agent Activity", true, None::<&str>)
        .map_err(|e| e.to_string())?;
    let settings = MenuItem::with_id(app, "settings", pref_lbl, true, None::<&str>)
        .map_err(|e| e.to_string())?;
    let about = MenuItem::with_id(app, "about", "About JARVIS", true, None::<&str>)
        .map_err(|e| e.to_string())?;
    let quit = MenuItem::with_id(app, "quit", quit_lbl, true, None::<&str>)
        .map_err(|e| e.to_string())?;

    let sep0 = PredefinedMenuItem::separator(app).map_err(|e| e.to_string())?;
    let sep1 = PredefinedMenuItem::separator(app).map_err(|e| e.to_string())?;
    let sep2 = PredefinedMenuItem::separator(app).map_err(|e| e.to_string())?;
    let sep3 = PredefinedMenuItem::separator(app).map_err(|e| e.to_string())?;

    let menu = Menu::with_items(
        app,
        &[
            &status_personality,
            &status_connection,
            &sep0,
            &open_app,
            &show_float,
            &hide_float,
            &sep1,
            &new_chat,
            &toggle_mic,
            &switch_jarvis,
            &switch_friday,
            &sep2,
            &dash_memory,
            &dash_vision,
            &dash_tasks,
            &settings,
            &about,
            &sep3,
            &quit,
        ],
    )
    .map_err(|e| e.to_string())?;

    app.manage(TrayMenuHandles {
        status_personality: status_personality.clone(),
        status_connection: status_connection.clone(),
        show_floating: show_float.clone(),
        hide_floating: hide_float.clone(),
        toggle_mic: toggle_mic.clone(),
        switch_jarvis: switch_jarvis.clone(),
        switch_friday: switch_friday.clone(),
    });

    let mut builder = TrayIconBuilder::with_id("jarvis-tray")
        .menu(&menu)
        .tooltip("JARVIS / FRIDAY Assistant")
        .show_menu_on_left_click(true)
        .on_menu_event(|app_handle, event| {
            let id = event.id().as_ref();
            match id {
                "open_app" => {
                    let _ = apply_app_mode(app_handle, "desktop", None);
                }
                "show_floating" => {
                    let _ = apply_app_mode(app_handle, "floating", None);
                }
                "hide_floating" => {
                    let _ = apply_app_mode(app_handle, "background", None);
                }
                "new_chat" => {
                    let cur = app_handle
                        .state::<FloatingRuntimeState>()
                        .mode
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_else(|_| "desktop".to_string());
                    let target = if cur == "background" { "floating" } else { cur.as_str() };
                    let _ = apply_app_mode(app_handle, target, Some("new_chat".to_string()));
                }
                "switch_jarvis" => {
                    let app_c = app_handle.clone();
                    tauri::async_runtime::spawn(async move {
                        call_backend_post(&app_c, "/desktop/personality/switch?personality_id=jarvis").await;
                    });
                }
                "switch_friday" => {
                    let app_c = app_handle.clone();
                    tauri::async_runtime::spawn(async move {
                        call_backend_post(&app_c, "/desktop/personality/switch?personality_id=friday").await;
                    });
                }
                "toggle_mic" => {
                    let app_c = app_handle.clone();
                    tauri::async_runtime::spawn(async move {
                        call_backend_post(&app_c, "/desktop/mic/toggle").await;
                    });
                }
                "dash_memory" => {
                    let _ = apply_app_mode(app_handle, "desktop", Some("memory".to_string()));
                }
                "dash_vision" => {
                    let _ = apply_app_mode(app_handle, "desktop", Some("vision".to_string()));
                }
                "dash_tasks" => {
                    let _ = apply_app_mode(app_handle, "desktop", Some("tasks".to_string()));
                }
                "settings" => {
                    let _ = apply_app_mode(app_handle, "desktop", Some("settings".to_string()));
                }
                "about" => {
                    let _ = apply_app_mode(app_handle, "desktop", Some("about".to_string()));
                }
                "quit" => {
                    app_handle.exit(0);
                }
                _ => {}
            }
        })
        .on_tray_icon_event(|_tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                // Menu opens cleanly via show_menu_on_left_click(true)
            }
        });

    #[cfg(target_os = "macos")]
    {
        let tmpl = tauri::image::Image::new(
            include_bytes!("../icons/tray-template.rgba"),
            44,
            44,
        );
        builder = builder.icon_templated(tmpl);
    }
    #[cfg(not(target_os = "macos"))]
    {
        if let Some(ico) = app.default_window_icon().cloned() {
            builder = builder.icon(ico);
        }
    }

    builder.build(app).map_err(|e| e.to_string())?;
    Ok(())
}

fn parse_shortcut_combo(combo: &str) -> Result<Shortcut, String> {
    let mut mods = Modifiers::empty();
    let mut key_code: Option<Code> = None;
    for raw in combo.split('+') {
        let tok = raw.trim();
        match tok.to_lowercase().as_str() {
            "alt" | "option" => mods |= Modifiers::ALT,
            "shift" => mods |= Modifiers::SHIFT,
            "ctrl" | "control" => mods |= Modifiers::CONTROL,
            "meta" | "cmd" | "command" | "super" => mods |= Modifiers::SUPER,
            "keya" | "a" => key_code = Some(Code::KeyA),
            "keyb" | "b" => key_code = Some(Code::KeyB),
            "keyc" | "c" => key_code = Some(Code::KeyC),
            "keyd" | "d" => key_code = Some(Code::KeyD),
            "keye" | "e" => key_code = Some(Code::KeyE),
            "keyf" | "f" => key_code = Some(Code::KeyF),
            "keyg" | "g" => key_code = Some(Code::KeyG),
            "keyh" | "h" => key_code = Some(Code::KeyH),
            "keyi" | "i" => key_code = Some(Code::KeyI),
            "keyj" | "j" => key_code = Some(Code::KeyJ),
            "keyk" | "k" => key_code = Some(Code::KeyK),
            "keyl" | "l" => key_code = Some(Code::KeyL),
            "keym" | "m" => key_code = Some(Code::KeyM),
            "keyn" | "n" => key_code = Some(Code::KeyN),
            "keyo" | "o" => key_code = Some(Code::KeyO),
            "keyp" | "p" => key_code = Some(Code::KeyP),
            "keyq" | "q" => key_code = Some(Code::KeyQ),
            "keyr" | "r" => key_code = Some(Code::KeyR),
            "keys" | "s" => key_code = Some(Code::KeyS),
            "keyt" | "t" => key_code = Some(Code::KeyT),
            "keyu" | "u" => key_code = Some(Code::KeyU),
            "keyv" | "v" => key_code = Some(Code::KeyV),
            "keyw" | "w" => key_code = Some(Code::KeyW),
            "keyx" | "x" => key_code = Some(Code::KeyX),
            "keyy" | "y" => key_code = Some(Code::KeyY),
            "keyz" | "z" => key_code = Some(Code::KeyZ),
            "space" => key_code = Some(Code::Space),
            "comma" | "," => key_code = Some(Code::Comma),
            "period" | "." => key_code = Some(Code::Period),
            "slash" | "/" => key_code = Some(Code::Slash),
            _ => return Err(format!("Unsupported shortcut key '{}'", tok)),
        }
    }
    let code = key_code.ok_or_else(|| format!("Missing key in shortcut '{}'", combo))?;
    if mods.is_empty() {
        return Err("Global shortcut requires a modifier key (Option, Shift, Ctrl, Cmd)".into());
    }
    Ok(Shortcut::new(Some(mods), code))
}

fn register_global_shortcuts_with_map(
    app: &AppHandle,
    overrides: &std::collections::HashMap<String, String>,
) -> Vec<ShortcutStatus> {
    let defaults = [
        ("toggle_floating", "Alt+KeyJ", "Show or hide floating assistant"),
        ("open_desktop", "Alt+Shift+KeyJ", "Open full desktop application"),
        ("toggle_mic", "Alt+KeyM", "Toggle microphone mute / wake standby"),
        ("hide_assistant", "Alt+KeyH", "Hide assistant to menu bar"),
        ("capture_screenshot", "Alt+Shift+KeyS", "Capture screen to chat"),
        ("switch_personality", "Alt+Shift+KeyP", "Switch assistant personality"),
    ];

    let gs = app.global_shortcut();
    let _ = gs.unregister_all();
    let mut statuses: Vec<ShortcutStatus> = Vec::new();

    for (id, def_combo, desc) in defaults {
        let combo = overrides
            .get(id)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or(def_combo)
            .to_string();
        match parse_shortcut_combo(&combo) {
            Ok(sc) => {
                let id_str = id.to_string();
                match gs.on_shortcut(sc, move |app_handle, _shortcut, event| {
                    if event.state() != ShortcutState::Pressed {
                        return;
                    }
                    match id_str.as_str() {
                        "toggle_floating" => {
                            let cur = app_handle
                                .state::<FloatingRuntimeState>()
                                .mode
                                .lock()
                                .map(|g| g.clone())
                                .unwrap_or_else(|_| "desktop".to_string());
                            let next = if cur == "floating" { "background" } else { "floating" };
                            let _ = apply_app_mode(app_handle, next, None);
                        }
                        "open_desktop" => {
                            let _ = apply_app_mode(app_handle, "desktop", None);
                        }
                        "hide_assistant" => {
                            let _ = apply_app_mode(app_handle, "background", None);
                        }
                        "capture_screenshot" => {
                            let _ = apply_app_mode(app_handle, "desktop", Some("capture_screen".to_string()));
                        }
                        "toggle_mic" => {
                            let app_c = app_handle.clone();
                            tauri::async_runtime::spawn(async move {
                                call_backend_post(&app_c, "/desktop/mic/toggle").await;
                            });
                        }
                        "switch_personality" => {
                            let app_c = app_handle.clone();
                            tauri::async_runtime::spawn(async move {
                                call_backend_post(&app_c, "/desktop/personality/switch").await;
                            });
                        }
                        _ => {}
                    }
                }) {
                    Ok(_) => statuses.push(ShortcutStatus {
                        id: id.to_string(),
                        combo,
                        description: desc.to_string(),
                        registered: true,
                        error: None,
                    }),
                    Err(err) => {
                        let msg = if cfg!(target_os = "linux") && detect_linux_session_type() == "wayland" {
                            format!("{} (Wayland global hotkeys may require compositor settings; in-app shortcuts remain active.)", err)
                        } else {
                            err.to_string()
                        };
                        statuses.push(ShortcutStatus {
                            id: id.to_string(),
                            combo,
                            description: desc.to_string(),
                            registered: false,
                            error: Some(msg),
                        });
                    }
                }
            }
            Err(err) => statuses.push(ShortcutStatus {
                id: id.to_string(),
                combo,
                description: desc.to_string(),
                registered: false,
                error: Some(err),
            }),
        }
    }

    if let Ok(mut guard) = app.state::<FloatingRuntimeState>().shortcuts.lock() {
        *guard = statuses.clone();
    }
    statuses
}

#[tauri::command]
fn update_global_shortcuts(
    app: AppHandle,
    bindings: std::collections::HashMap<String, String>,
) -> Vec<ShortcutStatus> {
    register_global_shortcuts_with_map(&app, &bindings)
}

fn setup_global_shortcuts(app: &AppHandle) {
    let empty = std::collections::HashMap::new();
    register_global_shortcuts_with_map(app, &empty);
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let backend = BackendManager::new();
    let backend_for_exit = backend.clone();
    let backend_after = backend.clone();
    let runtime_state = FloatingRuntimeState::new();
    let main_vis_ref = runtime_state.main_visible.clone();
    let float_vis_ref = runtime_state.floating_visible.clone();

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            let cur_mode = app
                .state::<FloatingRuntimeState>()
                .mode
                .lock()
                .map(|g| g.clone())
                .unwrap_or_else(|_| "desktop".to_string());
            let target = if cur_mode == "background" {
                "floating"
            } else {
                cur_mode.as_str()
            };
            let _ = apply_app_mode(app, target, None);
        }))
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .manage(backend)
        .manage(runtime_state)
        .invoke_handler(tauri::generate_handler![
            get_backend_connection,
            is_window_visible,
            restart_backend,
            get_app_mode,
            get_desktop_platform_info,
            switch_app_mode,
            get_floating_monitors,
            set_floating_frame,
            set_floating_capture_excluded,
            set_floating_always_on_top,
            set_floating_enabled,
            set_close_behavior,
            send_native_notification,
            open_system_privacy_pane,
            open_macos_privacy_pane,
            simulate_system_wake,
            sync_tray_state,
            set_floating_picker_active,
            focus_floating_window,
            start_floating_drag,
            get_floating_position,
            get_shortcut_status,
            update_global_shortcuts,
            emit_sync_event,
            quit_application
        ])
        .setup(|app| {
            let startup_cfg = read_startup_settings();
            {
                let st = app.state::<FloatingRuntimeState>();
                if let Some(gen_cfg) = &startup_cfg.general {
                    if let Ok(mut g) = st.close_to_background.lock() {
                        *g = gen_cfg.close_behavior.as_deref() == Some("minimize_to_tray");
                    }
                }
                if let Some(fl_cfg) = &startup_cfg.floating {
                    if let Some(en) = fl_cfg.enabled {
                        if let Ok(mut g) = st.floating_enabled.lock() {
                            *g = en;
                        }
                    }
                    if let Some(aot) = fl_cfg.always_on_top {
                        if let Ok(mut g) = st.always_on_top.lock() {
                            *g = aot;
                        }
                    }
                    if let Some(ex) = fl_cfg.exclude_from_capture {
                        if let Ok(mut g) = st.exclude_from_capture.lock() {
                            *g = ex;
                        }
                    }
                }
            }

            if let Some(mw) = app.get_webview_window("main") {
                #[cfg(not(target_os = "macos"))]
                {
                    let _ = mw.set_decorations(false);
                    let _ = mw.set_shadow(true);
                }
                restore_main_window_bounds(app.handle(), &mw);
            }

            let handle = app.handle().clone();
            let mgr = app.state::<BackendManager>().inner().clone();
            tauri::async_runtime::spawn(async move {
                mgr.ensure_started(handle).await;
            });

            // Sleep/wake drift monitor: detect macOS sleep jump (>6s wall vs monotonic clock delta) cleanly
            let wake_app = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                let mut prev_wall = std::time::SystemTime::now();
                let mut prev_mono = std::time::Instant::now();
                loop {
                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                    let now_wall = std::time::SystemTime::now();
                    let now_mono = std::time::Instant::now();
                    let wall_ms = now_wall
                        .duration_since(prev_wall)
                        .map(|d| d.as_millis() as i128)
                        .unwrap_or(0);
                    let mono_ms = now_mono.duration_since(prev_mono).as_millis() as i128;
                    if wall_ms - mono_ms > 6000 {
                        let _ = wake_app.emit("system-wake", true);
                    }
                    prev_wall = now_wall;
                    prev_mono = now_mono;
                }
            });

            if let Err(err) = setup_tray_menu(app.handle()) {
                eprintln!("Tray icon initialization warning: {}", err);
            }
            setup_global_shortcuts(app.handle());
            let _ = ensure_floating_window(app.handle());

            // Restore preferred startup mode cleanly
            let start_mode = if let Some(gen_cfg) = &startup_cfg.general {
                if gen_cfg.start_minimized.unwrap_or(false) {
                    "background".to_string()
                } else {
                    match gen_cfg.startup_mode.as_deref() {
                        Some("remember") => gen_cfg
                            .last_app_mode
                            .clone()
                            .unwrap_or_else(|| "desktop".to_string()),
                        Some(m @ ("desktop" | "floating" | "background")) => m.to_string(),
                        _ => "desktop".to_string(),
                    }
                }
            } else {
                "desktop".to_string()
            };
            if start_mode != "desktop" {
                let _ = apply_app_mode(app.handle(), &start_mode, None);
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building J.A.R.V.I.S. Tauri application");

    app.run(move |app_handle, event| match event {
        RunEvent::WindowEvent { label, event, .. } => match event {
            WindowEvent::Focused(focused) => {
                if label == "main" {
                    let st = app_handle.state::<FloatingRuntimeState>();
                    let cur_mode = st.mode.lock().map(|g| g.clone()).unwrap_or_default();
                    if cur_mode != "desktop" {
                        if let Some(mw) = app_handle.get_webview_window("main") {
                            if !is_macos_window_fullscreen(&mw) {
                                if st.pending_fs_exit.load(Ordering::SeqCst) {
                                    complete_post_fullscreen_transition(app_handle);
                                } else if mw.is_visible().unwrap_or(false) {
                                    let _ = mw.hide();
                                    emit_visibility(app_handle, "main", false);
                                }
                            }
                        }
                    } else {
                        sync_window_visibility(app_handle, &main_vis_ref, "main", None);
                    }
                } else if label == "floating" {
                    sync_window_visibility(app_handle, &float_vis_ref, "floating", None);
                    if !focused {
                        let st = app_handle.state::<FloatingRuntimeState>();
                        if st.picker_active.load(Ordering::SeqCst) {
                            return;
                        }
                        let _ = app_handle.emit_to("floating", "floating-blur", true);
                        let is_floating = st.mode.lock().map(|g| g.as_str() == "floating").unwrap_or(false);
                        if is_floating {
                            let aot = st.always_on_top.lock().map(|g| *g).unwrap_or(true);
                            if let Some(fw) = app_handle.get_webview_window("floating") {
                                let _ = fw.set_focusable(false);
                                configure_macos_floating_window(&fw, aot, true);
                            }
                        }
                    }
                }
            }
            WindowEvent::Resized(_) | WindowEvent::Moved(_) => {
                if label == "main" {
                    let st = app_handle.state::<FloatingRuntimeState>();
                    let cur_mode = st.mode.lock().map(|g| g.clone()).unwrap_or_default();
                    if cur_mode != "desktop" {
                        if let Some(mw) = app_handle.get_webview_window("main") {
                            if !is_macos_window_fullscreen(&mw) {
                                if st.pending_fs_exit.load(Ordering::SeqCst) {
                                    complete_post_fullscreen_transition(app_handle);
                                } else if mw.is_visible().unwrap_or(false) {
                                    let _ = mw.hide();
                                    emit_visibility(app_handle, "main", false);
                                }
                            }
                        }
                    } else {
                        if let Some(mw) = app_handle.get_webview_window("main") {
                            save_main_window_bounds(&mw);
                        }
                        sync_window_visibility(app_handle, &main_vis_ref, "main", None);
                    }
                } else if label == "floating" {
                    sync_window_visibility(app_handle, &float_vis_ref, "floating", None);
                }
            }
            WindowEvent::CloseRequested { api, .. } => {
                let st = app_handle.state::<FloatingRuntimeState>();
                let mode = st
                    .mode
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_else(|_| "desktop".to_string());
                let close_bg = st.close_to_background.lock().map(|g| *g).unwrap_or(false);
                if label == "main" {
                    if let Some(mw) = app_handle.get_webview_window("main") {
                        save_main_window_bounds(&mw);
                    }
                    if close_bg || mode != "desktop" {
                        api.prevent_close();
                        let _ = apply_app_mode(app_handle, "background", None);
                    } else {
                        app_handle.exit(0);
                    }
                } else if label == "floating" {
                    api.prevent_close();
                    let _ = apply_app_mode(app_handle, "background", None);
                }
            }
            WindowEvent::Destroyed => {
                if label == "main" {
                    main_vis_ref.store(false, Ordering::SeqCst);
                } else if label == "floating" {
                    float_vis_ref.store(false, Ordering::SeqCst);
                }
            }
            _ => {}
        },
        #[cfg(target_os = "macos")]
        RunEvent::Reopen { has_visible_windows, .. } => {
            let cur_mode = app_handle
                .state::<FloatingRuntimeState>()
                .mode
                .lock()
                .map(|g| g.clone())
                .unwrap_or_else(|_| "desktop".to_string());
            if !has_visible_windows || cur_mode != "desktop" {
                let _ = apply_app_mode(app_handle, "desktop", None);
            }
        }
        RunEvent::ExitRequested { .. } | RunEvent::Exit => {
            let _ = app_handle.global_shortcut().unregister_all();
            let _ = app_handle.remove_tray_by_id("jarvis-tray");
            backend_for_exit.stop_blocking();
        }
        _ => {}
    });
    backend_after.stop_blocking();
}
