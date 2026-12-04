//! aether_runner — runs *inside* the sandbox, in front of the user's program.
//!
//!   aether_runner [--fsize-mb N] [--nofile N] [--cpu-s N] [--as-mb N] -- program args…
//!
//! Applies rlimits (file size, open files, CPU seconds, optionally address space), runs the program,
//! waits for it and writes the measured resource usage of the program as one JSON line to fd 3
//! (if the executor opened it): {"maxrss_kb":…,"user_ms":…,"sys_ms":…,"code":…,"signal":…}.
//! Exit status mirrors the program (128+signal when it was killed by a signal).
use std::io::Write;
use std::os::unix::process::{CommandExt, ExitStatusExt};

fn set(res: libc::__rlimit_resource_t, v: u64) {
    let r = libc::rlimit { rlim_cur: v as libc::rlim_t, rlim_max: v as libc::rlim_t };
    unsafe {
        libc::setrlimit(res, &r);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(sep) = args.iter().position(|a| a == "--") else {
        eprintln!("aether_runner: brak `--`");
        std::process::exit(125);
    };
    let opt = |k: &str| args[..sep].iter().position(|a| a == k).and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<u64>().ok());
    let prog = &args[sep + 1..];
    if prog.is_empty() {
        std::process::exit(125);
    }
    let (fsize, nofile, cpu, asmb) = (opt("--fsize-mb"), opt("--nofile"), opt("--cpu-s"), opt("--as-mb"));
    let mut cmd = std::process::Command::new(&prog[0]);
    cmd.args(&prog[1..]);
    unsafe {
        cmd.pre_exec(move || {
            set(libc::RLIMIT_CORE, 0);
            if let Some(m) = fsize {
                set(libc::RLIMIT_FSIZE, m * 1024 * 1024);
            }
            if let Some(n) = nofile {
                set(libc::RLIMIT_NOFILE, n);
            }
            if let Some(s) = cpu {
                set(libc::RLIMIT_CPU, s);
            }
            if let Some(m) = asmb {
                set(libc::RLIMIT_AS, m * 1024 * 1024);
            }
            // fd 3 (measurement channel) must not leak into the program
            libc::close(3);
            Ok(())
        });
    }
    let status = match cmd.status() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("aether_runner: nie można uruchomić „{}”: {e}", prog[0]);
            report(None, None);
            std::process::exit(127);
        }
    };
    report(status.code(), status.signal());
    std::process::exit(status.code().unwrap_or_else(|| 128 + status.signal().unwrap_or(0)));
}

fn report(code: Option<i32>, signal: Option<i32>) {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe {
        libc::getrusage(libc::RUSAGE_CHILDREN, &mut ru);
    }
    let ms = |t: libc::timeval| t.tv_sec as i64 * 1000 + t.tv_usec as i64 / 1000;
    let line = format!(
        "{{\"maxrss_kb\":{},\"user_ms\":{},\"sys_ms\":{},\"code\":{},\"signal\":{}}}\n",
        ru.ru_maxrss, ms(ru.ru_utime), ms(ru.ru_stime),
        code.map(|c| c.to_string()).unwrap_or("null".into()),
        signal.map(|s| s.to_string()).unwrap_or("null".into())
    );
    // fd 3 is only present when the executor asked for measurements
    if unsafe { libc::fcntl(3, libc::F_GETFD) } != -1 {
        let mut f = unsafe { <std::fs::File as std::os::fd::FromRawFd>::from_raw_fd(3) };
        let _ = f.write_all(line.as_bytes());
    }
}
