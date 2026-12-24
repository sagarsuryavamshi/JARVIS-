use serde::Serialize;
use std::fs;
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
}

struct ManagedProcess {
    child: Option<Child>,
    info: BackendConnectionInfo,
    pid_file: Option<PathBuf>,
}

impl Drop for ManagedProcess {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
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

fn generate_session_token() -> String {
    let mut bytes = [0u8; 24];
    if let Ok(mut f) = fs::File::open("/dev/urandom") {
        if f.read_exact(&mut bytes).is_ok() {
            return bytes.iter().map(|b| format!("{:02x}", b)).collect();
        }
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("jarvis-{:x}-{}", nanos, std::process::id())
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
            if dir.join("jarvis").is_dir() && dir.join("run_cli.py").is_file() {
                return Some(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }
    None
}

fn locate_python(repo_root: &Path) -> String {
    if let Ok(explicit) = std::env::var("JARVIS_PYTHON_BIN") {
        if !explicit.trim().is_empty() && Path::new(&explicit).is_file() {
            return explicit;
        }
    }
    let venv_unix = repo_root.join(".venv").join("bin").join("python");
    if venv_unix.is_file() {
        return venv_unix.to_string_lossy().to_string();
    }
    let venv_win = repo_root.join(".venv").join("Scripts").join("python.exe");
    if venv_win.is_file() {
        return venv_win.to_string_lossy().to_string();
    }
    "python3".to_string()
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

fn pid_is_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        false
    }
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
        if guard.child.is_some() && guard.info.status == "ready" {
            return guard.info.clone();
        }

        let Some(repo_root) = find_repo_root() else {
            guard.info.status = "error".to_string();
            guard.info.error = Some(
                "Could not locate JARVIS Python repository directory. Set JARVIS_REPO_ROOT if running standalone."
                    .to_string(),
            );
            let snapshot = guard.info.clone();
            let _ = app.emit("backend-status", &snapshot);
            return snapshot;
        };

        // Check PID lockfile to prevent duplicate managed backends from prior stale launches
        let pid_file = repo_root.join("data").join("desktop_backend.pid");
        if let Some(parent) = pid_file.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(raw_pid) = fs::read_to_string(&pid_file) {
            if let Ok(old_pid) = raw_pid.trim().parse::<u32>() {
                if pid_is_alive(old_pid) {
                    #[cfg(unix)]
                    let _ = Command::new("kill")
                        .args(["-TERM", &old_pid.to_string()])
                        .status();
                    std::thread::sleep(std::time::Duration::from_millis(250));
                }
            }
        }

        let python_bin = locate_python(&repo_root);
        let port = pick_available_port(guard.info.port);
        let token = guard.info.token.clone();
        guard.info.port = port;
        guard.info.url = format!("http://127.0.0.1:{}", port);
        guard.info.ws_url = format!("ws://127.0.0.1:{}/ws/desktop", port);
        guard.info.python_path = python_bin.clone();
        guard.info.status = "connecting".to_string();
        guard.info.error = None;
        guard.pid_file = Some(pid_file.clone());

        let mut cmd = Command::new(&python_bin);
        cmd.current_dir(&repo_root)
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
            .stderr(Stdio::piped());

        match cmd.spawn() {
            Ok(child) => {
                let child_pid = child.id();
                let _ = fs::write(&pid_file, child_pid.to_string());
                guard.info.pid = Some(child_pid);
                guard.child = Some(child);
            }
            Err(exc) => {
                guard.info.status = "error".to_string();
                guard.info.error = Some(format!("Failed to start Python backend ({}): {}", python_bin, exc));
                let snapshot = guard.info.clone();
                let _ = app.emit("backend-status", &snapshot);
                return snapshot;
            }
        }

        let health_url = format!("{}/health", guard.info.url);
        drop(guard);

        // Non-blocking readiness check with bounded retries
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        let mut ready = false;
        let mut last_err: Option<String> = None;
        for _ in 0..30 {
            if let Ok(resp) = client.get(&health_url).send().await {
                if resp.status().is_success() {
                    ready = true;
                    break;
                }
                last_err = Some(format!("Health endpoint returned {}", resp.status()));
            }
            sleep(Duration::from_millis(500)).await;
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
            let _ = child.kill();
            let _ = child.wait();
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
                let _ = child.kill();
                let _ = child.wait();
            }
            if let Some(pid_path) = guard.pid_file.take() {
                let _ = fs::remove_file(pid_path);
            }
        }
    }
}
