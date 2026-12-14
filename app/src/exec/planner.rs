//! Task Planner: a plan is a list of steps whose state follows real execution results.
//! It is not a fixed list: a failed step appends diagnosis / fix / retest steps.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StepStatus {
    Pending,
    Running,
    Done,
    Failed,
    Skipped,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Step {
    pub title: String,
    pub status: StepStatus,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Plan {
    pub task: String,
    pub steps: Vec<Step>,
}

impl Plan {
    pub fn new(task: &str, steps: &[&str]) -> Plan {
        Plan { task: task.into(), steps: steps.iter().map(|s| Step { title: s.to_string(), status: StepStatus::Pending, note: String::new() }).collect() }
    }

    /// Plan for "write code in <language>".
    pub fn for_code(task: &str, compiled: bool, n_tests: usize) -> Plan {
        let tests = if n_tests > 0 { format!("Przygotowanie testów ({n_tests} niezależnych przypadków)") } else { "Przygotowanie testów (brak gotowych przypadków — tylko uruchomienie)".into() };
        let mut steps = vec!["Analiza wymagań".to_string(), tests, "Generowanie kodu".into(), "Zapis plików".into()];
        if compiled {
            steps.push("Kompilacja".into());
        }
        steps.extend(["Uruchomienie testów".to_string(), "Analiza wyników".into(), "Raport".into()]);
        Plan { task: task.into(), steps: steps.into_iter().map(|t| Step { title: t, status: StepStatus::Pending, note: String::new() }).collect() }
    }

    fn find(&self, prefix: &str) -> Option<usize> {
        // the latest step with this title that is not finished yet
        self.steps.iter().rposition(|s| s.title.starts_with(prefix) && matches!(s.status, StepStatus::Pending | StepStatus::Running))
            .or_else(|| self.steps.iter().rposition(|s| s.title.starts_with(prefix)))
    }

    fn set(&mut self, prefix: &str, status: StepStatus, note: &str) {
        if let Some(i) = self.find(prefix) {
            self.steps[i].status = status;
            if !note.is_empty() {
                self.steps[i].note = note.into();
            }
        }
    }

    pub fn start(&mut self, prefix: &str) {
        self.set(prefix, StepStatus::Running, "");
    }
    pub fn done(&mut self, prefix: &str, note: &str) {
        self.set(prefix, StepStatus::Done, note);
    }
    pub fn fail(&mut self, prefix: &str, note: &str) {
        self.set(prefix, StepStatus::Failed, note);
    }
    pub fn skip(&mut self, prefix: &str, note: &str) {
        self.set(prefix, StepStatus::Skipped, note);
    }

    /// After a failed attempt: diagnosis, fix and retest steps go in before the analysis/report.
    pub fn replan_after_failure(&mut self, attempt: usize, diagnosis: &str, compiled: bool) {
        let at = self.steps.iter().position(|s| s.title.starts_with("Analiza wyników") && s.status == StepStatus::Pending).unwrap_or(self.steps.len());
        let mut new = vec![Step { title: format!("Diagnoza (próba {attempt})"), status: StepStatus::Done, note: diagnosis.into() },
                           Step { title: format!("Generowanie poprawki (próba {})", attempt + 1), status: StepStatus::Pending, note: String::new() }];
        if compiled {
            new.push(Step { title: format!("Kompilacja (próba {})", attempt + 1), status: StepStatus::Pending, note: String::new() });
        }
        new.push(Step { title: format!("Uruchomienie testów (próba {})", attempt + 1), status: StepStatus::Pending, note: String::new() });
        self.steps.splice(at..at, new);
    }

    /// Steps that never ran because the loop stopped early.
    pub fn skip_remaining(&mut self, note: &str) {
        for s in self.steps.iter_mut().filter(|s| s.status == StepStatus::Pending && !s.title.starts_with("Raport") && !s.title.starts_with("Analiza wyników")) {
            s.status = StepStatus::Skipped;
            s.note = note.into();
        }
    }

    pub fn render(&self) -> String {
        self.steps.iter().enumerate().map(|(i, s)| {
            let icon = match s.status {
                StepStatus::Pending => "○",
                StepStatus::Running => "▶",
                StepStatus::Done => "✔",
                StepStatus::Failed => "✘",
                StepStatus::Skipped => "–",
            };
            if s.note.is_empty() { format!("{icon} {}. {}", i + 1, s.title) } else { format!("{icon} {}. {} — {}", i + 1, s.title, s.note) }
        }).collect::<Vec<_>>().join("\n")
    }

    pub fn completed(&self) -> usize {
        self.steps.iter().filter(|s| s.status == StepStatus::Done).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_follows_results_and_replans() {
        let mut p = Plan::for_code("silnia w C++", true, 5);
        p.start("Analiza");
        p.done("Analiza", "funkcja, C++");
        p.done("Generowanie kodu", "");
        p.fail("Kompilacja", "błąd w linii 3");
        p.replan_after_failure(1, "brak średnika", true);
        assert!(p.steps.iter().any(|s| s.title == "Kompilacja (próba 2)" && s.status == StepStatus::Pending));
        p.done("Kompilacja (próba 2)", "ok");
        assert_eq!(p.steps.iter().find(|s| s.title == "Kompilacja (próba 2)").unwrap().status, StepStatus::Done);
        let back: Plan = serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
        assert_eq!(back, p);
        assert!(p.render().contains("✘ 5. Kompilacja — błąd w linii 3"));
    }
}
