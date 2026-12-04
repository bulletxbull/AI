//! Sandbox Manager + Command Executor + Process Manager.
//!
//! Every program the AI (or the user through `/terminal`) runs goes through here:
//!
//!   systemd-run --user --scope  (cgroup v2: MemoryMax, MemorySwapMax=0, TasksMax, CPUQuota)
//!     └─ bwrap  (new user/pid/net/ipc/uts/cgroup namespaces, read-only /usr, no /home, no /etc
//!                except linker/alternatives, private /tmp, only the task directory writable)
//!          └─ aether_runner  (rlimits: file size, open files, CPU s; measures the program)
//!               └─ program
//!
//! Network is off unless the caller explicitly enables it (that requires the user's permission upstream).
//! Without `systemd-run` the cgroup layer is replaced by rlimits (address space) and the result says so.
//! Without `bwrap` nothing is executed at all: untrusted code never runs unisolated.
//! Not implemented: seccomp filters (namespaces + cgroups + rlimits are the isolation used).
use std::collections::HashMap;
use std::io::Read;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq)]
pub struct Limits {
    pub time_ms: u64,
    pub memory_mb: u64,
    pub tasks: u32,
    pub file_mb: u64,
    /// CPU share in percent of one core (200 = two cores)
    pub cpu_percent: u32,
    /// stdout / stderr kept per stream; the rest is drained and dropped
    pub output_bytes: usize,
    pub network: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { time_ms: 10_000, memory_mb: 512, tasks: 64, file_mb: 64, cpu_percent: 200, output_bytes: 64 * 1024, network: false }
    }
}

impl Limits {
    /// Compilers need more memory and time than the programs they build.
    pub fn for_compiler() -> Self {
        Limits { time_ms: 60_000, memory_mb: 1536, tasks: 128, ..Default::default() }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Isolation {
    /// namespaces (bwrap) + cgroup v2 limits (systemd-run --user --scope)
    BwrapCgroup,
    /// namespaces (bwrap) + rlimits only (no per-sandbox process limit)
    BwrapRlimit,
    /// cannot isolate: execution refused
    Unavailable(String),
}

impl Isolation {
    pub fn describe(&self) -> String {
        match self {
            Isolation::BwrapCgroup => "bubblewrap (przestrzenie nazw: użytkownik, procesy, sieć, IPC) + cgroup v2 (RAM, procesy, CPU) + rlimity".into(),
            Isolation::BwrapRlimit => "bubblewrap (przestrzenie nazw) + rlimity; brak cgroup — limit procesów nieaktywny".into(),
            Isolation::Unavailable(why) => format!("niedostępna ({why}) — uruchamianie kodu wyłączone"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExecStatus {
    Success,
    /// program ended with a non-zero code or a signal
    Failed,
    Timeout,
    /// killed by the OOM killer inside its memory limit (or allocation refused by RLIMIT_AS)
    MemoryLimit,
    /// stopped by the user / process manager
    Stopped,
    /// the sandbox itself could not run the command (missing program, isolation unavailable…)
    SandboxError,
}

impl ExecStatus {
    pub fn name(&self) -> &'static str {
        match self {
            ExecStatus::Success => "success",
            ExecStatus::Failed => "failed",
            ExecStatus::Timeout => "timeout",
            ExecStatus::MemoryLimit => "memory_limit",
            ExecStatus::Stopped => "stopped",
            ExecStatus::SandboxError => "sandbox_error",
        }
    }
}

/// Measured result of one execution. Fields that could not be measured are `None`, never guessed.
#[derive(Debug, Clone)]
pub struct ExecResult {
    pub status: ExecStatus,
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub stdout_truncated: bool,
    pub stderr_truncated: bool,
    pub time_ms: u64,
    pub memory_kb: Option<u64>,
    pub cpu_ms: Option<u64>,
    pub isolation: Isolation,
}

impl ExecResult {
    pub fn ok(&self) -> bool {
        self.status == ExecStatus::Success
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "status": self.status.name(), "exit_code": self.exit_code, "signal": self.signal,
            "stdout": self.stdout, "stderr": self.stderr,
            "stdout_truncated": self.stdout_truncated, "stderr_truncated": self.stderr_truncated,
            "execution_time_ms": self.time_ms,
            "memory_usage_bytes": self.memory_kb.map(|k| k * 1024),
            "memory_measured": self.memory_kb.is_some(),
            "cpu_time_ms": self.cpu_ms,
        })
    }

    fn refused(why: String, isolation: Isolation) -> ExecResult {
        ExecResult { status: ExecStatus::SandboxError, exit_code: None, signal: None, stdout: String::new(), stderr: why,
                     stdout_truncated: false, stderr_truncated: false, time_ms: 0, memory_kb: None, cpu_ms: None, isolation }
    }
}

/// One command to run inside the sandbox.
#[derive(Debug, Clone)]
pub struct ExecSpec {
    pub argv: Vec<String>,
    /// host directory mounted read-write at /work
    pub work_dir: PathBuf,
    /// working directory relative to /work
    pub cwd: String,
    pub stdin: Option<String>,
    pub env: Vec<(String, String)>,
    pub limits: Limits,
    /// label shown in the process list
    pub label: String,
}

impl ExecSpec {
    pub fn new(argv: &[&str], work_dir: &Path, limits: Limits) -> ExecSpec {
        ExecSpec { argv: argv.iter().map(|s| s.to_string()).collect(), work_dir: work_dir.to_path_buf(), cwd: String::new(),
                   stdin: None, env: vec![], limits, label: argv.join(" ") }
    }
}

// ───────────────────────── Process Manager ─────────────────────────

#[derive(Debug, Clone)]
pub struct ProcInfo {
    pub id: u64,
    pub pid: i32,
    pub label: String,
    pub started: Instant,
}

struct ProcEntry {
    info: ProcInfo,
    stop_requested: Arc<std::sync::atomic::AtomicBool>,
}

fn table() -> &'static Mutex<HashMap<u64, ProcEntry>> {
    static T: OnceLock<Mutex<HashMap<u64, ProcEntry>>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(HashMap::new()))
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Processes currently running in sandboxes.
pub fn processes() -> Vec<ProcInfo> {
    let mut v: Vec<ProcInfo> = table().lock().unwrap().values().map(|e| e.info.clone()).collect();
    v.sort_by_key(|p| p.id);
    v
}

/// Stop a running sandboxed process (kills its whole process group). Returns false if it is unknown.
pub fn stop(id: u64) -> bool {
    let t = table().lock().unwrap();
    let Some(e) = t.get(&id) else { return false };
    e.stop_requested.store(true, Ordering::SeqCst);
    unsafe {
        libc::kill(-e.info.pid, libc::SIGKILL);
    }
    true
}

// ───────────────────────── Sandbox ─────────────────────────

#[derive(Debug, Clone)]
pub struct Sandbox {
    bwrap: Option<PathBuf>,
    systemd_run: Option<PathBuf>,
    runner: Option<PathBuf>,
    /// extra read-only host directories (toolchains outside /usr, e.g. the Rust sysroot)
    pub extra_ro: Vec<PathBuf>,
    /// helper binaries mounted read-only inside: (host path, path inside the sandbox)
    pub helpers: Vec<(PathBuf, String)>,
    /// extra entries for PATH inside the sandbox
    pub extra_path: Vec<String>,
    pub isolation: Isolation,
}

/// Read-only /usr plus the merged-usr symlinks (or real dirs) the dynamic linker needs.
fn root_mounts(c: &mut Command) {
    c.args(["--ro-bind", "/usr", "/usr"]);
    for d in ["/bin", "/sbin", "/lib", "/lib64", "/lib32"] {
        let p = Path::new(d);
        if let Ok(t) = std::fs::read_link(p) {
            c.arg("--symlink").arg(t).arg(d);
        } else if p.is_dir() {
            c.args(["--ro-bind", d, d]);
        }
    }
}

fn which(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|p| std::env::split_paths(&p).map(|d| d.join(name)).find(|p| p.is_file()))
}

/// A helper binary (aether_runner, aether_sql) next to the current executable
/// (target/release, or its parent for test binaries in deps/), else on PATH.
pub fn find_helper(name: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    [dir.join(name), dir.parent().map(|p| p.join(name)).unwrap_or_default()]
        .into_iter().find(|p| p.is_file()).or_else(|| which(name))
}

impl Sandbox {
    /// Detect what isolation this machine supports (runs two tiny probes).
    pub fn detect() -> Sandbox {
        let bwrap = which("bwrap");
        let runner = find_helper("aether_runner");
        let mut sb = Sandbox { bwrap: bwrap.clone(), systemd_run: None, runner, extra_ro: vec![], helpers: vec![], extra_path: vec![],
                               isolation: Isolation::Unavailable(String::new()) };
        let Some(bw) = bwrap else {
            sb.isolation = Isolation::Unavailable("brak bubblewrap (bwrap) — zainstaluj pakiet bubblewrap".into());
            return sb;
        };
        if sb.runner.is_none() {
            sb.isolation = Isolation::Unavailable("brak aether_runner (cargo build --release -p aether-app)".into());
            return sb;
        }
        let mut probe = Command::new(&bw);
        probe.args(["--unshare-all", "--die-with-parent"]);
        root_mounts(&mut probe);
        let probe = probe.arg("/usr/bin/true").stdout(Stdio::null()).stderr(Stdio::null()).status();
        if !probe.is_ok_and(|s| s.success()) {
            sb.isolation = Isolation::Unavailable("bwrap nie może utworzyć przestrzeni nazw (user namespaces wyłączone?)".into());
            return sb;
        }
        if let Some(sr) = which("systemd-run") {
            let ok = Command::new(&sr).args(["--user", "--scope", "--quiet", "-p", "MemoryMax=64M", "-p", "TasksMax=8", "/usr/bin/true"])
                .stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success());
            if ok {
                sb.systemd_run = Some(sr);
            }
        }
        sb.isolation = if sb.systemd_run.is_some() { Isolation::BwrapCgroup } else { Isolation::BwrapRlimit };
        sb
    }

    pub fn available(&self) -> bool {
        !matches!(self.isolation, Isolation::Unavailable(_))
    }

    fn command(&self, spec: &ExecSpec) -> Command {
        let l = &spec.limits;
        let bwrap = self.bwrap.clone().unwrap();
        let runner = self.runner.clone().unwrap();
        let mut c = if let (Isolation::BwrapCgroup, Some(sr)) = (&self.isolation, &self.systemd_run) {
            let mut c = Command::new(sr);
            c.args(["--user", "--scope", "--quiet", "--collect"]);
            for p in [format!("MemoryMax={}M", l.memory_mb), "MemorySwapMax=0".into(), format!("TasksMax={}", l.tasks),
                      format!("CPUQuota={}%", l.cpu_percent), "OOMPolicy=continue".into()] {
                c.arg("-p").arg(p);
            }
            c.arg(&bwrap);
            c
        } else {
            Command::new(&bwrap)
        };
        c.args(["--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--hostname", "aether-sandbox"]);
        if l.network {
            c.arg("--share-net");
        }
        root_mounts(&mut c);
        // only what dynamic linking and Debian/Ubuntu `alternatives` symlinks need from /etc
        for e in ["/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/alternatives"] {
            if Path::new(e).exists() {
                c.args(["--ro-bind", e, e]);
            }
        }
        if let Ok(rd) = std::fs::read_dir("/etc") {
            for e in rd.filter_map(Result::ok) {
                let n = e.file_name().to_string_lossy().into_owned();
                if n.starts_with("java-") {
                    let p = e.path();
                    c.arg("--ro-bind").arg(&p).arg(&p);
                }
            }
        }
        for d in &self.extra_ro {
            c.arg("--ro-bind").arg(d).arg(d);
        }
        c.args(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]);
        c.arg("--bind").arg(&spec.work_dir).arg("/work");
        c.arg("--ro-bind").arg(&runner).arg("/.aether-runner");
        for (host, inside) in &self.helpers {
            c.arg("--ro-bind").arg(host).arg(inside);
        }
        let cwd = if spec.cwd.is_empty() { "/work".to_string() } else { format!("/work/{}", spec.cwd.trim_matches('/')) };
        c.args(["--chdir", &cwd, "--clearenv"]);
        let mut path = self.extra_path.join(":");
        if !path.is_empty() {
            path.push(':');
        }
        path.push_str("/usr/local/bin:/usr/bin:/bin");
        for (k, v) in [("PATH", path.as_str()), ("HOME", "/work"), ("TMPDIR", "/tmp"), ("LANG", "C.UTF-8"),
                       ("CARGO_HOME", "/tmp/cargo"), ("CARGO_TARGET_DIR", "/work/target"), ("PYTHONDONTWRITEBYTECODE", "1")] {
            c.args(["--setenv", k, v]);
        }
        for (k, v) in &spec.env {
            c.arg("--setenv").arg(k).arg(v);
        }
        c.arg("/.aether-runner");
        c.args(["--fsize-mb", &l.file_mb.to_string(), "--nofile", "256", "--cpu-s", &(l.time_ms / 1000 * 2 + 2).to_string()]);
        if self.isolation == Isolation::BwrapRlimit {
            c.args(["--as-mb", &(l.memory_mb * 2).to_string()]);
        }
        c.arg("--");
        c.args(&spec.argv);
        c
    }

    /// Run a command in the sandbox, enforcing time, memory, process and output limits.
    pub fn run(&self, spec: &ExecSpec) -> ExecResult {
        if !self.available() {
            return ExecResult::refused(format!("izolacja {}", self.isolation.describe()), self.isolation.clone());
        }
        if spec.argv.is_empty() {
            return ExecResult::refused("puste polecenie".into(), self.isolation.clone());
        }
        let mut cmd = self.command(spec);
        cmd.stdin(if spec.stdin.is_some() { Stdio::piped() } else { Stdio::null() }).stdout(Stdio::piped()).stderr(Stdio::piped());
        // measurement channel: pipe whose write end becomes fd 3 in the child
        let mut fds = [0i32; 2];
        let have_pipe = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } == 0;
        let wfd = fds[1];
        unsafe {
            cmd.pre_exec(move || {
                libc::setsid(); // own process group: kill(-pid) reaches everything
                if have_pipe && libc::dup2(wfd, 3) == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let t0 = Instant::now();
        let child = cmd.spawn();
        if have_pipe {
            unsafe {
                libc::close(wfd);
            }
        }
        let mut child = match child {
            Ok(c) => c,
            Err(e) => {
                if have_pipe {
                    unsafe { libc::close(fds[0]) };
                }
                return ExecResult::refused(format!("nie można uruchomić piaskownicy: {e}"), self.isolation.clone());
            }
        };
        let pid = child.id() as i32;
        let id = NEXT_ID.fetch_add(1, Ordering::SeqCst);
        let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        table().lock().unwrap().insert(id, ProcEntry {
            info: ProcInfo { id, pid, label: spec.label.clone(), started: t0 },
            stop_requested: stop_flag.clone(),
        });
        if let (Some(input), Some(mut sin)) = (spec.stdin.clone(), child.stdin.take()) {
            std::thread::spawn(move || {
                use std::io::Write;
                let _ = sin.write_all(input.as_bytes());
            });
        }
        let cap = spec.limits.output_bytes;
        let reader = |s: Option<Box<dyn Read + Send>>| {
            std::thread::spawn(move || {
                let mut kept = Vec::new();
                let mut truncated = false;
                if let Some(mut s) = s {
                    let mut buf = [0u8; 8192];
                    while let Ok(n) = s.read(&mut buf) {
                        if n == 0 {
                            break;
                        }
                        let room = cap.saturating_sub(kept.len());
                        kept.extend_from_slice(&buf[..n.min(room)]);
                        truncated |= n > room;
                    }
                }
                (String::from_utf8_lossy(&kept).into_owned(), truncated)
            })
        };
        let out_t = reader(child.stdout.take().map(|s| Box::new(s) as Box<dyn Read + Send>));
        let err_t = reader(child.stderr.take().map(|s| Box::new(s) as Box<dyn Read + Send>));
        let stats_t = have_pipe.then(|| {
            let rfd = fds[0];
            std::thread::spawn(move || {
                let mut f = unsafe { <std::fs::File as std::os::fd::FromRawFd>::from_raw_fd(rfd) };
                let mut s = String::new();
                let _ = f.read_to_string(&mut s);
                s
            })
        });

        let deadline = Duration::from_millis(spec.limits.time_ms);
        let mut timed_out = false;
        let status = loop {
            match child.try_wait() {
                Ok(Some(s)) => break Some(s),
                Ok(None) => {}
                Err(_) => break None,
            }
            if t0.elapsed() >= deadline {
                timed_out = true;
                unsafe {
                    libc::kill(-pid, libc::SIGKILL);
                }
                break child.wait().ok();
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        // make sure nothing of the group survives (bwrap --die-with-parent + pid namespace do the rest)
        unsafe {
            libc::kill(-pid, libc::SIGKILL);
        }
        let time_ms = t0.elapsed().as_millis() as u64;
        table().lock().unwrap().remove(&id);
        let (stdout, stdout_truncated) = out_t.join().unwrap_or_default();
        let (stderr, stderr_truncated) = err_t.join().unwrap_or_default();
        let stats: Option<serde_json::Value> = stats_t.and_then(|t| t.join().ok()).and_then(|s| serde_json::from_str(s.trim()).ok());

        // the program's own status comes from the runner; the outer status covers the sandbox layers
        let (mut code, mut signal) = (status.and_then(|s| s.code()), status.and_then(|s| s.signal()));
        if let Some(st) = &stats {
            code = st["code"].as_i64().map(|c| c as i32);
            signal = st["signal"].as_i64().map(|s| s as i32);
        }
        let memory_kb = stats.as_ref().and_then(|s| s["maxrss_kb"].as_u64()).filter(|k| *k > 0);
        let cpu_ms = stats.as_ref().and_then(|s| Some(s["user_ms"].as_u64()? + s["sys_ms"].as_u64()?));
        let stopped = stop_flag.load(Ordering::SeqCst);
        let runner_missing_prog = code == Some(127) && stderr.contains("aether_runner: nie można uruchomić");
        let status = if stopped {
            ExecStatus::Stopped
        } else if timed_out {
            ExecStatus::Timeout
        } else if runner_missing_prog || (stats.is_none() && status.is_some_and(|s| !s.success()) && stderr.contains("bwrap:")) {
            ExecStatus::SandboxError
        } else if signal == Some(libc::SIGKILL) || (stats.is_none() && status.is_some_and(|s| s.signal() == Some(libc::SIGTERM))) {
            // SIGKILL we did not send comes from the cgroup OOM killer
            ExecStatus::MemoryLimit
        } else if code == Some(0) {
            ExecStatus::Success
        } else {
            ExecStatus::Failed
        };
        ExecResult { status, exit_code: code, signal, stdout, stderr, stdout_truncated, stderr_truncated, time_ms,
                     memory_kb, cpu_ms, isolation: self.isolation.clone() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("aether-sbx-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn sb() -> Option<Sandbox> {
        let s = Sandbox::detect();
        if !s.available() {
            // a missing sandbox must not look like a passing test
            assert!(std::env::var("AETHER_ALLOW_NO_SANDBOX").is_ok(), "piaskownica niedostępna: {}", s.isolation.describe());
            eprintln!("POMINIĘTE (AETHER_ALLOW_NO_SANDBOX): {}", s.isolation.describe());
            return None;
        }
        Some(s)
    }

    #[test]
    fn stdout_stderr_exit_code_and_measurement() {
        let Some(s) = sb() else { return };
        let d = dir("io");
        let r = s.run(&ExecSpec::new(&["/bin/sh", "-c", "echo out; echo err >&2; exit 3"], &d, Limits::default()));
        assert_eq!(r.stdout.trim(), "out");
        assert_eq!(r.stderr.trim(), "err");
        assert_eq!(r.exit_code, Some(3));
        assert_eq!(r.status, ExecStatus::Failed);
        assert!(r.memory_kb.is_some(), "pomiar pamięci z aether_runner");
        let mut spec = ExecSpec::new(&["/bin/cat"], &d, Limits::default());
        spec.stdin = Some("wejście".into());
        assert_eq!(s.run(&spec).stdout, "wejście");
    }

    #[test]
    fn filesystem_and_network_are_isolated() {
        let Some(s) = sb() else { return };
        let d = dir("fs");
        let home = std::env::var("HOME").unwrap();
        let r = s.run(&ExecSpec::new(&["/bin/sh", "-c", &format!(
            "ls {home} >/dev/null 2>&1 && echo HOME-WIDOCZNY; cat /etc/passwd >/dev/null 2>&1 && echo PASSWD; \
             touch /usr/x 2>/dev/null && echo USR-ZAPIS; echo ok > /work/plik && echo WORK-ZAPIS; \
             cat /proc/net/route 2>/dev/null | wc -l")], &d, Limits::default()));
        assert!(!r.stdout.contains("HOME-WIDOCZNY") && !r.stdout.contains("PASSWD") && !r.stdout.contains("USR-ZAPIS"), "{}", r.stdout);
        assert!(r.stdout.contains("WORK-ZAPIS"));
        assert_eq!(std::fs::read_to_string(d.join("plik")).unwrap().trim(), "ok");
        // only the loopback interface's header line: no routes = no network
        assert_eq!(r.stdout.lines().last().unwrap().trim(), "1");
    }

    #[test]
    fn timeout_kills_the_process_tree() {
        let Some(s) = sb() else { return };
        let d = dir("timeout");
        let r = s.run(&ExecSpec::new(&["/bin/sh", "-c", "sleep 30 & sleep 30"], &d, Limits { time_ms: 300, ..Default::default() }));
        assert_eq!(r.status, ExecStatus::Timeout);
        assert!(r.time_ms < 3000);
    }

    #[test]
    fn stop_from_process_manager() {
        let Some(s) = sb() else { return };
        let d = dir("stop");
        let h = std::thread::spawn(move || s.run(&ExecSpec { label: "długi-proces".into(), ..ExecSpec::new(&["/bin/sleep", "30"], &d, Limits::default()) }));
        let t0 = Instant::now();
        let id = loop {
            if let Some(p) = processes().into_iter().find(|p| p.label == "długi-proces") {
                break p.id;
            }
            assert!(t0.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(10));
        };
        assert!(stop(id));
        assert_eq!(h.join().unwrap().status, ExecStatus::Stopped);
    }

    #[test]
    fn output_is_capped() {
        let Some(s) = sb() else { return };
        let d = dir("cap");
        let r = s.run(&ExecSpec::new(&["/bin/sh", "-c", "yes x | head -c 1000000"], &d, Limits { output_bytes: 1000, ..Default::default() }));
        assert_eq!(r.stdout.len(), 1000);
        assert!(r.stdout_truncated);
    }
}
