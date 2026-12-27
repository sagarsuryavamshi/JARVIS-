use serde::Serialize;
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use tauri::{AppHandle, Emitter};
use tokio::sync::Mutex;
use tokio::time::{sleep, Duration};

#[derive(Debug, Clone, Serialize)]
pub struct BackendConnectionInfo {
    pub url: String,
    pub ws_url: String,
    pub token: String,
    pub status: String,
    pub port: u16,
    pub python_path: String,
    pub pid: Option<u32>,
    pub error: Option<String>,
    pub standalone: bool,
}

struct ManagedProcess {
    child: Option<Child>,
    info: BackendConnectionInfo,
    pid_file: Option<PathBuf>,
}

fn terminate_child_gracefully(child: &mut Child) {
    #[cfg(unix)]
    {
        let pid = child.id();
        let _ = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        for _ in 0..22 {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
    #[cfg(target_os = "windows")]
    {
        let pid = child.id();
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        for _ in 0..15 {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

impl Drop for ManagedProcess {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            terminate_child_gracefully(&mut child);
        }
        if let Some(pid_path) = self.pid_file.take() {
            let _ = fs::remove_file(pid_path);
        }
    }
}

#[derive(Clone)]
pub struct BackendManager {
    inner: Arc<Mutex<ManagedProcess>>,
}

struct ResolvedBackendTarget {
    python_bin: PathBuf,
    work_dir: PathBuf,
    resources_dir: Option<PathBuf>,
    python_home: Option<PathBuf>,
    python_path_env: Option<String>,
    pid_file: PathBuf,
    stderr_log: PathBuf,
    app_bundle: Option<PathBuf>,
    standalone: bool,
}

fn generate_session_token() -> String {
    let mut bytes = [0u8; 24];
    if let Ok(mut f) = fs::File::open("/dev/urandom") {
        if f.read_exact(&mut bytes).is_ok() {
            return bytes.iter().map(|b| format!("{:02x}", b)).collect();
        }
    }
    // Cross-platform fallback (e.g., Windows without /dev/urandom) using SplitMix64 mixing
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e37_79b9_7f4a_7c15);
    let pid = std::process::id() as u64;
    let stack_addr = (&bytes as *const [u8; 24]) as usize as u64;
    let mut seed = nanos ^ (pid.wrapping_mul(0xbf58_476d_1ce4_e5b9)) ^ stack_addr;
    for chunk in bytes.chunks_exact_mut(8) {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        chunk.copy_from_slice(&z.to_le_bytes());
    }
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

fn user_app_support_dir() -> PathBuf {
    #[cfg(target_os = "macos")]
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(&home)
            .join("Library")
            .join("Application Support")
            .join("JARVIS");
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = std::env::var("APPDATA") {
            if !appdata.trim().is_empty() {
                return PathBuf::from(appdata).join("JARVIS");
            }
        }
        if let Ok(profile) = std::env::var("USERPROFILE") {
            if !profile.trim().is_empty() {
                return PathBuf::from(profile)
                    .join("AppData")
                    .join("Roaming")
                    .join("JARVIS");
            }
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("jarvis");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(&home).join(".local").join("share").join("jarvis");
        }
    }
    std::env::temp_dir().join("jarvis-data")
}

fn user_logs_dir() -> PathBuf {
    #[cfg(target_os = "macos")]
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(&home).join("Library").join("Logs").join("JARVIS");
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                return PathBuf::from(local).join("JARVIS").join("Logs");
            }
        }
        return user_app_support_dir().join("Logs");
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        if let Ok(xdg_state) = std::env::var("XDG_STATE_HOME") {
            if !xdg_state.trim().is_empty() {
                return PathBuf::from(xdg_state).join("jarvis").join("logs");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            return PathBuf::from(&home)
                .join(".local")
                .join("share")
                .join("jarvis")
                .join("logs");
        }
    }
    std::env::temp_dir().join("jarvis-logs")
}

fn current_app_bundle_path() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let mut cur = exe.parent();
    while let Some(p) = cur {
        if p.extension().and_then(|s| s.to_str()) == Some("app") {
            return Some(p.to_path_buf());
        }
        cur = p.parent();
    }
    None
}

fn find_bundled_runtime() -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("JARVIS_RESOURCES_DIR") {
        let p = PathBuf::from(explicit);
        if p.join("jarvis").join("main.py").is_file() {
            return Some(p);
        }
    }
    let exe = std::env::current_exe().ok()?;
    // Inside macOS .app: Contents/MacOS/jarvis-desktop -> Contents/Resources/runtime
    let resources_runtime = exe.parent()?.parent()?.join("Resources").join("runtime");
    if resources_runtime.join("jarvis").join("main.py").is_file() {
        return Some(resources_runtime);
    }
    None
}

pub fn resolve_data_dir() -> PathBuf {
    if find_bundled_runtime().is_some()
        || std::env::var("JARVIS_USE_OS_DIRS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    {
        return user_app_support_dir().join("data");
    }
    if let Some(root) = find_repo_root() {
        return root.join("data");
    }
    user_app_support_dir().join("data")
}

fn find_repo_root() -> Option<PathBuf> {
    if let Ok(env_root) = std::env::var("JARVIS_REPO_ROOT") {
        let p = PathBuf::from(env_root);
        if p.join("jarvis").is_dir() {
            return Some(p);
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            candidates.push(p.to_path_buf());
        }
    }
    for base in candidates {
        let mut cur: Option<&Path> = Some(base.as_path());
        while let Some(dir) = cur {
            if dir.join("jarvis").is_dir() && dir.join("jarvis").join("main.py").is_file() {
                return Some(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }
    None
}

fn locate_dev_python(repo_root: &Path) -> PathBuf {
    if let Ok(explicit) = std::env::var("JARVIS_PYTHON_BIN") {
        if !explicit.trim().is_empty() && Path::new(&explicit).is_file() {
            return PathBuf::from(explicit);
        }
    }
    #[cfg(target_os = "windows")]
    {
        let venv_win = repo_root.join(".venv").join("Scripts").join("python.exe");
        if venv_win.is_file() {
            return venv_win;
        }
        return PathBuf::from("python");
    }
    #[cfg(not(target_os = "windows"))]
    {
        let venv_unix = repo_root.join(".venv").join("bin").join("python");
        if venv_unix.is_file() {
            return venv_unix;
        }
        PathBuf::from("python3")
    }
}

fn resolve_backend_target() -> Option<ResolvedBackendTarget> {
    let app_bundle = current_app_bundle_path();
    let use_bundled = find_bundled_runtime();
    if let Some(runtime_dir) = use_bundled {
        let py_base = runtime_dir.join("python");
        let py_bin = if py_base.join("bin").join("python3.12").is_file() {
            py_base.join("bin").join("python3.12")
        } else if py_base.join("bin").join("python3").is_file() {
            py_base.join("bin").join("python3")
        } else {
            PathBuf::from("python3")
        };
        let sp = runtime_dir.join("site-packages");
        let py_path = if sp.is_dir() {
            format!("{}:{}", runtime_dir.display(), sp.display())
        } else {
            runtime_dir.display().to_string()
        };
        let data_root = user_app_support_dir();
        let logs_dir = user_logs_dir();
        return Some(ResolvedBackendTarget {
            python_bin: py_bin,
            work_dir: data_root.clone(),
            resources_dir: Some(runtime_dir),
            python_home: if py_base.is_dir() { Some(py_base) } else { None },
            python_path_env: Some(py_path),
            pid_file: data_root.join("run").join("desktop_backend.pid"),
            stderr_log: logs_dir.join("desktop_backend_stderr.log"),
            app_bundle,
            standalone: true,
        });
    }

    let repo_root = find_repo_root()?;
    let python_bin = locate_dev_python(&repo_root);
    let logs_dir = repo_root.join("logs");
    Some(ResolvedBackendTarget {
        python_bin,
        work_dir: repo_root.clone(),
        resources_dir: None,
        python_home: None,
        python_path_env: None,
        pid_file: repo_root.join("data").join("desktop_backend.pid"),
        stderr_log: logs_dir.join("desktop_backend_stderr.log"),
        app_bundle,
        standalone: false,
    })
}

fn ensure_ollama_running() {
    let addr: std::net::SocketAddr = match "127.0.0.1:11434".parse() {
        Ok(a) => a,
        Err(_) => return,
    };
    if std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_ok() {
        return;
    }

    #[cfg(target_os = "macos")]
    {
        let ollama_app = std::path::Path::new("/Applications/Ollama.app");
        if ollama_app.exists() {
            let _ = Command::new("open")
                .args(["-g", "-a", "/Applications/Ollama.app"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();
            return;
        }
    }

    let _ = Command::new("ollama")
        .arg("serve")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

fn pick_available_port(preferred: u16) -> u16 {
    if let Ok(l) = TcpListener::bind(("127.0.0.1", preferred)) {
        drop(l);
        return preferred;
    }
    TcpListener::bind(("127.0.0.1", 0))
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(preferred)
}

fn is_jarvis_backend_pid(pid: u32) -> bool {
    #[cfg(unix)]
    {
        let out = Command::new("ps")
            .args(["-p", &pid.to_string(), "-o", "command="])
            .output();
        if let Ok(o) = out {
            if o.status.success() {
                let cmdline = String::from_utf8_lossy(&o.stdout);
                return cmdline.contains("jarvis.main:app");
            }
        }
        false
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        false
    }
}

fn prepare_bounded_stderr_stdio(log_path: &Path) -> Stdio {
    if let Some(parent) = log_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(meta) = fs::metadata(log_path) {
        if meta.len() > 2 * 1024 * 1024 {
            let rotated = log_path.with_extension("log.1");
            let _ = fs::rename(log_path, rotated);
        }
    }
    match OpenOptions::new().create(true).append(true).open(log_path) {
        Ok(f) => Stdio::from(f),
        Err(_) => Stdio::null(),
    }
}

fn tail_log_snippet(log_path: &Path) -> Option<String> {
    let raw = fs::read_to_string(log_path).ok()?;
    let lines: Vec<&str> = raw.lines().rev().take(6).collect();
    if lines.is_empty() {
        return None;
    }
    let ordered: Vec<&str> = lines.into_iter().rev().collect();
    Some(ordered.join(" | "))
}

impl BackendManager {
    pub fn new() -> Self {
        let token = generate_session_token();
        let port = pick_available_port(8765);
        Self {
            inner: Arc::new(Mutex::new(ManagedProcess {
                child: None,
                pid_file: None,
                info: BackendConnectionInfo {
                    url: format!("http://127.0.0.1:{}", port),
                    ws_url: format!("ws://127.0.0.1:{}/ws/desktop", port),
                    token,
                    status: "connecting".to_string(),
                    port,
                    python_path: String::new(),
                    pid: None,
                    error: None,
                    standalone: false,
                },
            })),
        }
    }

    pub async fn get_info(&self) -> BackendConnectionInfo {
        let guard = self.inner.lock().await;
        guard.info.clone()
    }

    pub async fn ensure_started(&self, app: AppHandle) -> BackendConnectionInfo {
        let mut guard = self.inner.lock().await;
        if let Some(child) = guard.child.as_mut() {
            if let Ok(None) = child.try_wait() {
                if guard.info.status == "ready" {
                    return guard.info.clone();
                }
            }
        }

        let Some(target) = resolve_backend_target() else {
            guard.info.status = "error".to_string();
            guard.info.error = Some(
                "Could not locate JARVIS Python backend runtime inside application Resources or workspace."
                    .to_string(),
            );
            let snapshot = guard.info.clone();
            let _ = app.emit("backend-status", &snapshot);
            return snapshot;
        };

        let _ = fs::create_dir_all(&target.work_dir);
        if let Some(parent) = target.pid_file.parent() {
            let _ = fs::create_dir_all(parent);
        }

        // Prevent duplicate owned backend processes from prior crash without touching unrelated Python processes
        if let Ok(raw_pid) = fs::read_to_string(&target.pid_file) {
            if let Ok(old_pid) = raw_pid.trim().parse::<u32>() {
                if old_pid != std::process::id() && is_jarvis_backend_pid(old_pid) {
                    #[cfg(unix)]
                    let _ = Command::new("kill")
                        .args(["-TERM", &old_pid.to_string()])
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status();
                    std::thread::sleep(std::time::Duration::from_millis(300));
                }
            }
        }

        let port = pick_available_port(guard.info.port);
        ensure_ollama_running();
        let token = guard.info.token.clone();
        guard.info.port = port;
        guard.info.url = format!("http://127.0.0.1:{}", port);
        guard.info.ws_url = format!("ws://127.0.0.1:{}/ws/desktop", port);
        guard.info.python_path = target.python_bin.to_string_lossy().to_string();
        guard.info.standalone = target.standalone;
        guard.info.status = "connecting".to_string();
        guard.info.error = None;
        guard.pid_file = Some(target.pid_file.clone());

        let mut cmd = Command::new(&target.python_bin);
        cmd.current_dir(&target.work_dir)
            .args([
                "-m",
                "uvicorn",
                "jarvis.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
            ])
            .env("JARVIS_DESKTOP_TOKEN", &token)
            .env("JARVIS_PARENT_PID", std::process::id().to_string())
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(prepare_bounded_stderr_stdio(&target.stderr_log));

        if let Some(bundle_path) = &target.app_bundle {
            cmd.env("JARVIS_APP_BUNDLE_PATH", bundle_path);
        }
        if target.standalone {
            cmd.env("JARVIS_USE_OS_DIRS", "1");
            cmd.env("PYTHONDONTWRITEBYTECODE", "1");
            if let Some(res_dir) = &target.resources_dir {
                cmd.env("JARVIS_RESOURCES_DIR", res_dir);
            }
            if let Some(py_home) = &target.python_home {
                cmd.env("PYTHONHOME", py_home);
            }
            if let Some(py_path) = &target.python_path_env {
                cmd.env("PYTHONPATH", py_path);
                cmd.env("PYTHONNOUSERSITE", "1");
            }
        }

        match cmd.spawn() {
            Ok(child) => {
                let child_pid = child.id();
                let _ = fs::write(&target.pid_file, child_pid.to_string());
                guard.info.pid = Some(child_pid);
                guard.child = Some(child);
            }
            Err(exc) => {
                guard.info.status = "error".to_string();
                guard.info.error = Some(format!(
                    "Failed to start Python backend ({}): {}",
                    target.python_bin.display(),
                    exc
                ));
                let snapshot = guard.info.clone();
                let _ = app.emit("backend-status", &snapshot);
                return snapshot;
            }
        }

        let health_url = format!("{}/health", guard.info.url);
        let stderr_path_copy = target.stderr_log.clone();
        drop(guard);

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        let mut ready = false;
        let mut last_err: Option<String> = None;
        for _ in 0..40 {
            {
                let mut g = self.inner.lock().await;
                if let Some(ch) = g.child.as_mut() {
                    if let Ok(Some(exit_status)) = ch.try_wait() {
                        last_err = Some(format!(
                            "Backend exited early ({}). {}",
                            exit_status,
                            tail_log_snippet(&stderr_path_copy).unwrap_or_default()
                        ));
                        break;
                    }
                }
            }
            if let Ok(resp) = client.get(&health_url).send().await {
                if resp.status().is_success() {
                    ready = true;
                    break;
                }
                last_err = Some(format!("Health endpoint returned {}", resp.status()));
            }
            sleep(Duration::from_millis(400)).await;
        }

        let mut guard = self.inner.lock().await;
        if ready {
            guard.info.status = "ready".to_string();
            guard.info.error = None;
        } else {
            guard.info.status = "disconnected".to_string();
            guard.info.error = Some(
                last_err.unwrap_or_else(|| "Timed out waiting for Python backend /health.".to_string()),
            );
        }
        let snapshot = guard.info.clone();
        let _ = app.emit("backend-status", &snapshot);
        snapshot
    }

    pub async fn stop(&self) {
        let mut guard = self.inner.lock().await;
        if let Some(mut child) = guard.child.take() {
            terminate_child_gracefully(&mut child);
        }
        if let Some(pid_path) = guard.pid_file.take() {
            let _ = fs::remove_file(pid_path);
        }
        guard.info.pid = None;
        guard.info.status = "disconnected".to_string();
    }

    pub fn stop_blocking(&self) {
        if let Ok(mut guard) = self.inner.try_lock() {
            if let Some(mut child) = guard.child.take() {
                terminate_child_gracefully(&mut child);
            }
            if let Some(pid_path) = guard.pid_file.take() {
                let _ = fs::remove_file(pid_path);
            }
        }
    }
}
