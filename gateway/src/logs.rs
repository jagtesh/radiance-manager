//! Engine output and the gateway's own lines: every line goes to stdout (the journal) as
//! `[source] line`, into a ring for `/logs`, and to every live `/logs/stream` reader.

use std::collections::VecDeque;
use std::io::Write;
use std::sync::{Arc, Mutex};
use tokio::sync::broadcast;

#[derive(Clone, Debug)]
pub struct LogLine {
    pub model: Arc<str>,
    pub text: String,
}

pub struct Logs {
    ring: Mutex<VecDeque<LogLine>>,
    cap: Mutex<usize>,
    tx: broadcast::Sender<LogLine>,
}

impl Logs {
    pub fn new(cap: usize) -> Arc<Logs> {
        let (tx, _) = broadcast::channel(4096);
        Arc::new(Logs { ring: Mutex::new(VecDeque::new()), cap: Mutex::new(cap), tx })
    }
    pub fn set_cap(&self, cap: usize) {
        *self.cap.lock().unwrap() = cap;
    }
    /// One line of the engine (source "engine") or of the gateway itself (source "gateway").
    pub fn line(&self, model: &Arc<str>, text: &str) {
        let text = text.trim_end_matches(['\r', '\n']).to_string();
        {
            let out = std::io::stdout();
            let mut o = out.lock();
            let _ = writeln!(o, "[{model}] {text}");
        }
        let l = LogLine { model: model.clone(), text };
        {
            let cap = *self.cap.lock().unwrap();
            let mut r = self.ring.lock().unwrap();
            if cap > 0 {
                r.push_back(l.clone());
                while r.len() > cap {
                    r.pop_front();
                }
            }
        }
        let _ = self.tx.send(l);
    }
    /// The last `n` lines, of one model or all.
    pub fn tail(&self, model: Option<&str>, n: usize) -> Vec<LogLine> {
        let r = self.ring.lock().unwrap();
        let mut v: Vec<LogLine> =
            r.iter().rev().filter(|l| model.is_none_or(|m| &*l.model == m)).take(n).cloned().collect();
        v.reverse();
        v
    }
    pub fn subscribe(&self) -> broadcast::Receiver<LogLine> {
        self.tx.subscribe()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logs_ring_keeps_the_last_lines_per_model() {
        let l = Logs::new(3);
        let a: Arc<str> = "a".into();
        let b: Arc<str> = "b".into();
        let mut rx = l.subscribe();
        for i in 0..5 {
            l.line(if i % 2 == 0 { &a } else { &b }, &format!("line {i}\n"));
        }
        let all: Vec<String> = l.tail(None, 10).into_iter().map(|x| x.text).collect();
        assert_eq!(all, ["line 2", "line 3", "line 4"]);
        assert_eq!(l.tail(Some("a"), 10).len(), 2);
        assert_eq!(rx.try_recv().unwrap().text, "line 0");
    }
}
