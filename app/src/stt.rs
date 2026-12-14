//! Speech-to-text for the web UI.
//!
//! AETHER has no speech model of its own. This module connects a local engine when one is installed:
//! whisper.cpp's CLI (`whisper-cli`, or the command in `AETHER_STT_CMD`) with a ggml model
//! (`AETHER_STT_MODEL`, or the first `*.bin` in `~/.aether/stt/`). Without both, [`Stt::detect`]
//! returns None and the API answers 501 — the UI then says that no engine is connected instead of
//! pretending to listen. Audio stays on this machine.
//!
//! Input: 16-bit PCM WAV (the browser records and converts it). Output: the recognised text.
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Languages the UI offers; "auto" lets the engine detect it.
pub const LANGUAGES: [&str; 6] = ["pl", "en", "de", "fr", "es", "auto"];
/// Longest recording accepted (bytes of WAV: ~5 min of 16 kHz mono 16-bit).
pub const MAX_AUDIO: usize = 10 * 1024 * 1024;
const TIMEOUT: Duration = Duration::from_secs(180);

#[derive(Debug, Clone)]
pub struct Stt {
    pub command: PathBuf,
    pub model: PathBuf,
}

fn on_path(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|p| std::env::split_paths(&p).map(|d| d.join(name)).find(|f| f.is_file()))
}

impl Stt {
    /// Find an installed engine and model. Nothing is downloaded or installed.
    pub fn detect(home: &Path) -> Option<Stt> {
        let command = match std::env::var_os("AETHER_STT_CMD") {
            Some(c) => Some(PathBuf::from(c)),
            None => ["whisper-cli", "whisper-cpp"].iter().find_map(|n| on_path(n)),
        }?;
        let model = match std::env::var_os("AETHER_STT_MODEL") {
            Some(m) => Some(PathBuf::from(m)),
            None => std::fs::read_dir(home.join("stt")).ok()?.flatten().map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e == "bin")).min(),
        }?;
        (command.is_file() && model.is_file()).then_some(Stt { command, model })
    }

    pub fn describe(&self) -> String {
        format!("whisper.cpp ({}, model {})", self.command.display(), self.model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())
    }

    /// Transcribe a WAV recording. `lang` must be one of [`LANGUAGES`].
    pub fn transcribe(&self, wav: &[u8], lang: &str) -> Result<String, String> {
        if !LANGUAGES.contains(&lang) {
            return Err(format!("nieobsługiwany język „{lang}”"));
        }
        if wav.len() > MAX_AUDIO {
            return Err("nagranie jest za długie".into());
        }
        if wav.len() < 44 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
            return Err("to nie jest plik WAV".into());
        }
        let dir = std::env::temp_dir().join(format!("aether-stt-{}-{:016x}", std::process::id(), rand_u64()));
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let file = dir.join("audio.wav");
        let result = (|| {
            std::fs::write(&file, wav).map_err(|e| e.to_string())?;
            let mut child = Command::new(&self.command)
                .args(["-m"]).arg(&self.model).args(["-l", lang, "-nt", "-np", "-f"]).arg(&file)
                .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped())
                .spawn().map_err(|e| format!("nie można uruchomić silnika STT: {e}"))?;
            let t0 = Instant::now();
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) if t0.elapsed() > TIMEOUT => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err("silnik STT nie zakończył pracy w czasie".into());
                    }
                    Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                    Err(e) => return Err(e.to_string()),
                }
            }
            let out = child.wait_with_output().map_err(|e| e.to_string())?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                return Err(format!("silnik STT zgłosił błąd: {}", err.lines().last().unwrap_or("").trim()));
            }
            let text = String::from_utf8_lossy(&out.stdout).lines().map(str::trim).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" ");
            Ok(text)
        })();
        let _ = std::fs::remove_dir_all(&dir);
        result
    }
}

fn rand_u64() -> u64 {
    let mut b = [0u8; 8];
    let _ = getrandom::getrandom(&mut b);
    u64::from_le_bytes(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav() -> Vec<u8> {
        let mut v = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        v.resize(44 + 3200, 0);
        v
    }

    #[test]
    fn rejects_bad_input_before_running_anything() {
        let s = Stt { command: "/nonexistent".into(), model: "/nonexistent".into() };
        assert!(s.transcribe(b"not audio", "pl").unwrap_err().contains("WAV"));
        assert!(s.transcribe(&wav(), "xx").unwrap_err().contains("język"));
    }

    /// The plumbing (arguments, temp file, output collection) with a stand-in command — not a speech engine.
    #[test]
    fn passes_language_and_file_and_collects_text() {
        let dir = std::env::temp_dir().join(format!("aether-stt-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cmd = dir.join("engine.sh");
        std::fs::write(&cmd, "#!/bin/sh\n# args: -m model -l LANG -nt -np -f FILE\n[ -s \"$8\" ] && echo \"  język $4  \" && echo ok\n").unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&cmd, std::fs::Permissions::from_mode(0o755)).unwrap();
        let s = Stt { command: cmd, model: dir.join("model.bin") };
        assert_eq!(s.transcribe(&wav(), "pl").unwrap(), "język pl ok");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
