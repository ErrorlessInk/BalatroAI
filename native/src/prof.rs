//! Wall-clock counters for the environment hot path, compiled only with the `profile`
//! cargo feature. Without it a scope is an empty value and costs nothing.
//!
//! Sections nest: `frame` contains `board` and `build`; `build` contains `exhaustive`,
//! `baseline`, `what_if` and `current`; those contain `advance`, `strength`, `best_play`
//! and `exact`. Times are summed over all threads.

#[cfg_attr(not(feature = "profile"), allow(dead_code))]
pub const SECTIONS: [&str; 23] = [
    "real_step",
    "shadow_step",
    "view",
    "rebuild",
    "frame",
    "board",
    "build",
    "exhaustive",
    "baseline",
    "what_if",
    "current",
    "advance",
    "strength",
    "best_play",
    "exact",
    "player_view",
    "public_view",
    "history",
    "slot_step",
    "batch_parallel",
    "output",
    "new_episode",
    "clone",
];
pub const REAL_STEP: usize = 0;
pub const SHADOW_STEP: usize = 1;
pub const VIEW: usize = 2;
pub const REBUILD: usize = 3;
pub const FRAME: usize = 4;
pub const BOARD: usize = 5;
pub const BUILD: usize = 6;
pub const EXHAUSTIVE: usize = 7;
pub const BASELINE: usize = 8;
pub const WHAT_IF: usize = 9;
pub const CURRENT: usize = 10;
pub const ADVANCE: usize = 11;
pub const STRENGTH: usize = 12;
pub const BEST_PLAY: usize = 13;
pub const EXACT: usize = 14;
pub const PLAYER_VIEW: usize = 15;
pub const PUBLIC_VIEW: usize = 16;
pub const HISTORY: usize = 17;
pub const SLOT_STEP: usize = 18;
pub const BATCH_PARALLEL: usize = 19;
pub const OUTPUT: usize = 20;
pub const NEW_EPISODE: usize = 21;
pub const CLONE: usize = 22;

#[cfg(feature = "profile")]
mod imp {
    use super::SECTIONS;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    static NANOS: [AtomicU64; SECTIONS.len()] = [const { AtomicU64::new(0) }; SECTIONS.len()];
    static CALLS: [AtomicU64; SECTIONS.len()] = [const { AtomicU64::new(0) }; SECTIONS.len()];

    pub struct Scope(usize, Instant);
    impl Drop for Scope {
        fn drop(&mut self) {
            NANOS[self.0].fetch_add(self.1.elapsed().as_nanos() as u64, Relaxed);
            CALLS[self.0].fetch_add(1, Relaxed);
        }
    }
    #[inline]
    pub fn scope(section: usize) -> Scope {
        Scope(section, Instant::now())
    }
    pub fn snapshot(reset: bool) -> Vec<(&'static str, u64, u64)> {
        SECTIONS
            .iter()
            .enumerate()
            .map(|(i, name)| {
                if reset {
                    (*name, NANOS[i].swap(0, Relaxed), CALLS[i].swap(0, Relaxed))
                } else {
                    (*name, NANOS[i].load(Relaxed), CALLS[i].load(Relaxed))
                }
            })
            .collect()
    }
}

#[cfg(not(feature = "profile"))]
mod imp {
    pub struct Scope;
    #[inline(always)]
    pub fn scope(_section: usize) -> Scope {
        Scope
    }
    pub fn snapshot(_reset: bool) -> Vec<(&'static str, u64, u64)> {
        Vec::new()
    }
}

pub use imp::{scope, snapshot};
