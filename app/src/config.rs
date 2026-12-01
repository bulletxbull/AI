//! Persistent settings (~/.aether/aim.json). Values are validated; a broken file never prevents start-up:
//! AETHER starts with safe defaults and says what was wrong.

use crate::effort::Level;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Settings {
    pub effort: String,
    pub show_reasoning: bool,
    pub diagnostics: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { effort: "high".into(), show_reasoning: true, diagnostics: false }
    }
}

impl Settings {
    pub fn effort(&self) -> Level {
        Level::parse(&self.effort).unwrap_or(Level::High)
    }
}

pub fn path(home: &Path) -> PathBuf {
    home.join("aim.json")
}

/// Load settings; returns the settings and an optional warning to show the user.
pub fn load(home: &Path) -> (Settings, Option<String>) {
    let p = path(home);
    let Ok(text) = std::fs::read_to_string(&p) else { return (Settings::default(), None) };
    match serde_json::from_str::<Settings>(&text) {
        Ok(s) if Level::parse(&s.effort).is_some() => (s, None),
        Ok(s) => {
            let w = format!("nieznany effort „{}” w {} — używam HIGH", s.effort, p.display());
            (Settings { effort: "high".into(), ..s }, Some(w))
        }
        Err(e) => (Settings::default(), Some(format!("uszkodzony plik ustawień {} ({e}) — używam ustawień domyślnych", p.display()))),
    }
}

pub fn save(home: &Path, s: &Settings) -> std::io::Result<()> {
    let p = path(home);
    let tmp = p.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(s).unwrap())?;
    std::fs::rename(tmp, p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_corruption() {
        let dir = std::env::temp_dir().join(format!("aether_cfg_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let s = Settings { effort: "ultra".into(), show_reasoning: false, diagnostics: true };
        save(&dir, &s).unwrap();
        assert_eq!(load(&dir), (s, None)); // survives a restart
        std::fs::write(path(&dir), "{ to nie jest json").unwrap();
        let (d, w) = load(&dir);
        assert_eq!(d, Settings::default());
        assert!(w.unwrap().contains("uszkodzony"));
        std::fs::write(path(&dir), r#"{"effort":"maximum","show_reasoning":true,"diagnostics":false}"#).unwrap();
        let (d, w) = load(&dir);
        assert_eq!(d.effort(), Level::High);
        assert!(w.is_some());
        std::fs::remove_dir_all(&dir).ok();
    }
}
