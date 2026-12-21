mod candidates;
mod cards;
mod features;
mod lookahead;
mod order;
mod prof;
mod public_draw;
mod public_history;
use public_history::{public_view, PublicHistory};
#[cfg(test)]
mod s08_tests;
mod simulation;
mod standins;
use features::{C, CENTER_COUNT, D, E, G, I, J};
use jackdaw_core::{
    action::Action,
    card::Card,
    game::Game,
    rebuild::{Rebuilt, Shadow, ViewIds},
};
use jackdaw_env::observation::Encoder;
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyDict, PyList, PyModule},
};
use rayon::{ThreadPool, ThreadPoolBuilder, prelude::*};
use serde_json::{Value, json};
use simulation::{Config, Frames, Outcome, Slot, rng, validate};
use std::collections::HashSet;

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;
fn bad(e: impl ToString) -> PyErr {
    PyValueError::new_err(e.to_string())
}
fn as_py<'py>(py: Python<'py>, v: &Value) -> PyResult<Bound<'py, PyAny>> {
    PyModule::import(py, "json")?
        .getattr("loads")?
        .call1((v.to_string(),))
}
fn frame_bytes<'py>(py: Python<'py>, frames: &[&Frames]) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let n = frames.len();
    for (name, width) in frames[0].cols() {
        let data = PyBytes::new_with(py, n * width * 4, |buf| {
            for (row, f) in buf.chunks_exact_mut(width * 4).zip(frames) {
                match name {
                    "global" => row.copy_from_slice(bytemuck::cast_slice(&f.b.global)),
                    "entities" => row.copy_from_slice(bytemuck::cast_slice(&f.b.entities)),
                    "inventory" => row.copy_from_slice(bytemuck::cast_slice(&f.b.inventory)),
                    "meta" => row.copy_from_slice(bytemuck::cast_slice(&f.b.meta)),
                    "candidates" => {
                        for (target, c) in row.chunks_exact_mut(C * 4).zip(&f.options) {
                            target.copy_from_slice(bytemuck::cast_slice(&c.row));
                        }
                    }
                    _ => unreachable!(),
                }
            }
            Ok(())
        })?;
        out.set_item(name, data)?;
    }
    // Training-only rows of the real run (`simulation::hidden_rows`), when the batch makes them.
    let hidden = frames[0].hidden.len();
    if hidden > 0 {
        let data = PyBytes::new_with(py, n * hidden * 4, |buf| {
            for (row, f) in buf.chunks_exact_mut(hidden * 4).zip(frames) {
                row.copy_from_slice(bytemuck::cast_slice(&f.hidden));
            }
            Ok(())
        })?;
        out.set_item("hidden", data)?;
    }
    let summary = frames[0].hidden_blind.len();
    if summary > 0 {
        let data = PyBytes::new_with(py, n * summary * 4, |buf| {
            for (row, f) in buf.chunks_exact_mut(summary * 4).zip(frames) {
                row.copy_from_slice(bytemuck::cast_slice(&f.hidden_blind));
            }
            Ok(())
        })?;
        out.set_item("hidden_blind", data)?;
    }
    let k = frames[0].k;
    out.set_item(
        "mask",
        PyBytes::new_with(py, n * k, |bytes| {
            for (row, f) in bytes.chunks_exact_mut(k).zip(frames) {
                row[..f.options.len()].fill(1);
            }
            Ok(())
        })?,
    )?;
    Ok(out)
}
fn packet<'py>(
    py: Python<'py>,
    frames: &[&Frames],
    events: &[Outcome],
) -> PyResult<Bound<'py, PyDict>> {
    let out = frame_bytes(py, frames)?;
    let n = frames.len();
    let mut rew = vec![0f32; n];
    let mut term = vec![0u8; n];
    let mut trunc = term.clone();
    let episodes = PyList::empty(py);
    let finals = PyDict::new(py);
    let mut applied = 0;
    let mut meaningful = 0;
    let mut refused = 0;
    let mut previews = 0;
    let mut overflow = 0;
    for (i, o) in events.iter().enumerate() {
        rew[i] = o.reward;
        term[i] = o.terminated.into();
        trunc[i] = o.truncated.into();
        applied += usize::from(o.applied);
        meaningful += usize::from(o.meaningful);
        refused += usize::from(o.refused);
        if let Some(v) = &o.episode {
            episodes.append(as_py(py, v)?)?;
        }
        if let Some(f) = &o.final_frame {
            finals.set_item(i, frame_bytes(py, &[f])?)?;
        }
        previews += o.extra_preview;
        overflow += o.extra_overflow;
    }
    out.set_item("rewards", PyBytes::new(py, bytemuck::cast_slice(&rew)))?;
    out.set_item("terminated", PyBytes::new(py, &term))?;
    out.set_item("truncated", PyBytes::new(py, &trunc))?;
    out.set_item("episodes", episodes)?;
    out.set_item("final_observations", finals)?;
    let stats = PyDict::new(py);
    for (k, v) in [
        ("decisions", applied),
        ("meaningful_decisions", meaningful),
        ("engine_steps", applied),
        ("refusals", refused),
        (
            "rebuild_errors",
            events.iter().filter(|o| o.rebuild_error).count(),
        ),
        (
            "preview_calls",
            previews + frames.iter().map(|f| f.preview).sum::<usize>(),
        ),
        (
            "overflows",
            overflow + frames.iter().map(|f| f.b.overflow).sum::<usize>(),
        ),
        ("candidate_pruned", frames.iter().map(|f| f.clipped).sum()),
    ] {
        stats.set_item(k, v)?;
    }
    out.set_item("stats", stats)?;
    Ok(out)
}
fn spec<'py>(py: Python<'py>, k: usize) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (name, n) in [
        ("schema_version", 7),
        ("action_version", 3),
        ("global_dim", G),
        ("entity_count", E),
        ("entity_dim", D),
        ("inventory_count", I),
        ("inventory_dim", J),
        ("candidate_dim", C),
        ("candidates", k),
        ("center_count", CENTER_COUNT),
        ("tactical_phase", 1),
    ] {
        d.set_item(name, n)?;
    }
    Ok(d)
}
#[pyclass]
struct NativeBatch {
    cfg: Config,
    slots: Vec<Slot>,
    pool: ThreadPool,
    n: usize,
    seed: u64,
    reset_count: u64,
    /// The index of this batch's first lane in a larger batch it is part of. Lane i is seeded
    /// as lane `lane_offset + i` of a batch with the same seed, so two batches of n/2 lanes
    /// with offsets 0 and n/2 are, lane for lane, the batch of n (see balatro_ai.env.SplitEnv).
    lane_offset: u64,
}
#[pymethods]
impl NativeBatch {
    #[new]
    #[pyo3(signature=(num_envs=128,num_threads=8,seed=123,stakes=None,decks=None,max_steps=1500,candidates=64,preview_budget=16,progress_reward_scale=0.,free_moves=true,exhaustive_preview=false,lookahead_samples=0,practice_fraction=0.,practice_min_ante=5,discard_samples=0,must_use=false,auto_order=false,order_choices=false,start_jokers=None,sell_what_if_shop_only=false,sell_what_if_boss_only=false,card_order=false,no_sales_between_rounds=false,money_columns=false,lane_offset=0,special_witnesses=false,hidden_draws=0,hidden_blind=false,replay_fraction=0.,replay_wins=3,exact_top=0,intended_discards=false,special_start_fraction=0.,special_start_pool=None,banned_jokers=None))]
    fn new(
        num_envs: usize,
        num_threads: usize,
        seed: u64,
        stakes: Option<Vec<u8>>,
        decks: Option<Vec<String>>,
        max_steps: u32,
        candidates: usize,
        preview_budget: usize,
        progress_reward_scale: f32,
        free_moves: bool,
        exhaustive_preview: bool,
        lookahead_samples: usize,
        practice_fraction: f32,
        practice_min_ante: u8,
        discard_samples: usize,
        must_use: bool,
        auto_order: bool,
        order_choices: bool,
        start_jokers: Option<Vec<String>>,
        sell_what_if_shop_only: bool,
        sell_what_if_boss_only: bool,
        card_order: bool,
        no_sales_between_rounds: bool,
        money_columns: bool,
        lane_offset: u64,
        special_witnesses: bool,
        hidden_draws: usize,
        hidden_blind: bool,
        replay_fraction: f32,
        replay_wins: u8,
        exact_top: usize,
        intended_discards: bool,
        special_start_fraction: f32,
        special_start_pool: Option<Vec<String>>,
        banned_jokers: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let special_start_pool = special_start_pool.unwrap_or_default();
        crate::simulation::validate_special_start(special_start_fraction, &special_start_pool).map_err(bad)?;
        if hidden_draws > 128 {
            return Err(bad("hidden_draws must be at most 128"));
        }
        if lookahead_samples > 16 || discard_samples > 16 {
            return Err(bad("lookahead_samples must be at most 16"));
        }
        if !practice_fraction.is_finite() || !(0. ..=0.95).contains(&practice_fraction) {
            return Err(bad("practice_fraction must be in [0, 0.95]"));
        }
        if !replay_fraction.is_finite() || !(0. ..=0.95).contains(&replay_fraction) || replay_wins == 0 {
            return Err(bad("replay_fraction must be in [0, 0.95] and replay_wins at least 1"));
        }
        let stakes = stakes.unwrap_or_else(|| vec![1]);
        let decks = decks.unwrap_or_else(|| vec!["b_red".into()]);
        validate(&stakes, &decks).map_err(bad)?;
        if !progress_reward_scale.is_finite() || !(0. ..=1.).contains(&progress_reward_scale) {
            return Err(bad("progress_reward_scale must be finite and in [0,1]"));
        }
        if order_choices && !auto_order {
            return Err(bad(
                "order_choices needs auto_order: the feeding choices belong to the automatic joker order",
            ));
        }
        if auto_order && free_moves {
            return Err(bad(
                "auto_order and free_moves cannot both be on: the lane would undo the policy's own joker moves",
            ));
        }
        if num_envs == 0 || num_threads == 0 || max_steps == 0 || !(23..=512).contains(&candidates)
        {
            return Err(bad(
                "positive envs/threads/max_steps and 23..512 candidates required",
            ));
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .map_err(bad)?;
        Ok(Self {
            cfg: Config {
                stakes,
                decks,
                k: candidates,
                budget: preview_budget,
                max_steps,
                progress_reward_scale,
                options: candidates::Options {
                    free_moves,
                    exhaustive: exhaustive_preview,
                    lookahead: lookahead_samples,
                    discard_samples,
                    must_use,
                    auto_order,
                    order_choices,
                    sell_what_if_shop_only,
                    sell_what_if_boss_only,
                    card_order,
                    no_sales_between_rounds,
                    money: money_columns,
                    special_witnesses,
                    exact_top,
                    intended_discards,
                },
                practice: practice_fraction,
                practice_min_ante: f64::from(practice_min_ante),
                replay: replay_fraction,
                replay_wins,
                special_start: special_start_fraction,
                special_start_pool,
                tape: false,
                smods_s08: false,
                start_jokers: start_jokers.unwrap_or_default(),
                banned_jokers: banned_jokers.unwrap_or_default(),
                hidden_draws,
                hidden_blind,
            },
            slots: vec![],
            pool,
            n: num_envs,
            seed,
            reset_count: 0,
            lane_offset,
        })
    }
    fn spec<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        spec(py, self.cfg.k)
    }
    fn set_curriculum(&mut self, stakes: Vec<u8>, decks: Vec<String>) -> PyResult<()> {
        validate(&stakes, &decks).map_err(bad)?;
        self.cfg.stakes = stakes;
        self.cfg.decks = decks;
        Ok(())
    }
    fn reset<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let run = self.reset_count;
        self.reset_count += 1;
        self.slots = py
            .detach(|| {
                self.pool.install(|| {
                    (0..self.n)
                        .into_par_iter()
                        .map(|i| {
                            Slot::new(
                                rng(self.seed ^ rng(self.lane_offset + i as u64) ^ rng(run + 0x65706f63)),
                                0,
                                &self.cfg,
                                None,
                                None,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()
                })
            })
            .map_err(bad)?;
        self.output(py, &[])
    }
    #[pyo3(signature=(seeds,stakes,decks,public_seeds=None))]
    fn reset_fixed<'py>(
        &mut self,
        py: Python<'py>,
        seeds: Vec<String>,
        stakes: Vec<u8>,
        decks: Vec<String>,
        public_seeds: Option<Vec<u64>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        validate(&stakes, &decks).map_err(bad)?;
        if seeds.len() != self.n || stakes.len() != self.n || decks.len() != self.n {
            return Err(bad("one seed, stake and deck per env required"));
        }
        if public_seeds.as_ref().is_some_and(|x| x.len() != self.n) {
            return Err(bad("one public seed per env required"));
        }
        self.slots = py
            .detach(|| {
                self.pool.install(|| {
                    (0..self.n)
                        .into_par_iter()
                        .map(|i| {
                            Slot::new(
                                rng(self.seed ^ rng(self.lane_offset + i as u64)),
                                0,
                                &self.cfg,
                                Some((&seeds[i], stakes[i], &decks[i])),
                                public_seeds.as_ref().map(|s| s[i]),
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()
                })
            })
            .map_err(bad)?;
        self.output(py, &[])
    }
    fn step<'py>(&mut self, py: Python<'py>, actions: Vec<usize>) -> PyResult<Bound<'py, PyDict>> {
        if actions.len() != self.n || self.slots.len() != self.n {
            return Err(bad("reset first and submit exactly one action per env"));
        }
        for (i, (&a, s)) in actions.iter().zip(&self.slots).enumerate() {
            if a >= s.frame.options.len() {
                return Err(bad(format!("invalid action {a} for env {i}")));
            }
        }
        let parallel = crate::prof::scope(crate::prof::BATCH_PARALLEL);
        let events = py
            .detach(|| {
                self.pool.install(|| {
                    self.slots
                        .par_iter_mut()
                        .zip(&actions)
                        .enumerate()
                        .map(|(i, (s, &a))| s.step(a, i, &self.cfg))
                        .collect::<Result<Vec<_>, _>>()
                })
            })
            .map_err(bad)?;
        drop(parallel);
        let _output = crate::prof::scope(crate::prof::OUTPUT);
        self.output(py, &events)
    }
    /// Give lane `index` fresh luck from here on (`Slot::reseed`): the same visible state, a
    /// different hidden future. Only for counterfactual tests (experiments/twin_probe.py).
    fn reseed(&mut self, index: usize, salt: u64) -> PyResult<()> {
        self.slots.get_mut(index).ok_or_else(|| bad("no such env"))?.reseed(salt);
        Ok(())
    }
    /// Make lanes into scouts (`Slot::scout`), in parallel: for each (source, target, salt),
    /// lane target becomes a scout of lane source as it is now (all built before any is placed,
    /// so a lane may be the source of others and a target itself). Only for luck estimates
    /// (experiments/luck_probe.py). Call `observe` afterwards for the scouts' frames.
    fn scout_many(&mut self, py: Python<'_>, jobs: Vec<(usize, usize, Option<u64>)>) -> PyResult<()> {
        let n = self.slots.len();
        let mut seen = std::collections::HashSet::new();
        for &(src, dst, _) in &jobs {
            if src >= n || dst >= n || !seen.insert(dst) {
                return Err(bad("each target once, every lane in range"));
            }
        }
        let slots = &self.slots;
        let cfg = &self.cfg;
        let built = py
            .detach(|| {
                self.pool.install(|| {
                    jobs.par_iter()
                        .map(|&(src, dst, salt)| slots[src].scout(cfg, salt).map(|s| (dst, s)))
                        .collect::<Result<Vec<_>, _>>()
                })
            })
            .map_err(bad)?;
        for (dst, slot) in built {
            self.slots[dst] = slot;
        }
        Ok(())
    }
    /// Test-time search (balatro_ai/search_native.py; training never calls it): for each
    /// (source, target, salt), lane `target` of this batch becomes an imagined lane of lane
    /// `source` of `from` (`Slot::imagine`): a world the player of that lane could be in, built
    /// from what that player knows, with the hidden parts drawn from `salt`. It shows the source
    /// lane's frame and offers its moves in the same order. Both batches need the same options.
    /// Call `observe` afterwards for the imagined lanes' frames.
    fn imagine_from(&mut self, py: Python<'_>, from: PyRef<'_, NativeBatch>, jobs: Vec<(usize, usize, u64)>) -> PyResult<()> {
        let (n, m) = (from.slots.len(), self.slots.len());
        let mut seen = std::collections::HashSet::new();
        for &(src, dst, _) in &jobs {
            if src >= n || dst >= m || !seen.insert(dst) {
                return Err(bad("each target once, every lane in range (reset both batches first)"));
            }
        }
        let slots = &from.slots;
        let cfg = &self.cfg;
        let built = py
            .detach(|| {
                self.pool.install(|| {
                    jobs.par_iter()
                        .map(|&(src, dst, salt)| slots[src].imagine(cfg, salt).map(|s| (dst, s)))
                        .collect::<Result<Vec<_>, _>>()
                })
            })
            .map_err(bad)?;
        for (dst, slot) in built {
            self.slots[dst] = slot;
        }
        Ok(())
    }
    /// The lanes' current frames as a packet, without a step (after `scout_many`).
    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.output(py, &[])
    }
    /// Diagnostic only (experiments/real_replay.py): record every engine action applied to the
    /// real runs; each finished episode's report then carries its actions as "tape".
    fn set_tape(&mut self, on: bool) {
        self.cfg.tape = on;
    }
    /// Diagnostic only (experiments/real_replay.py): real runs started after this roll Sigil,
    /// Grim, Familiar and Incantation as Steamodded does (docs/live.md S08); their reports carry
    /// "smods_s08": true. Call it before the reset. The policy's inputs stay as in training.
    fn set_smods_s08(&mut self, on: bool) {
        self.cfg.smods_s08 = on;
    }
    fn inspect(&self, index: usize) -> PyResult<String> {
        self.slots
            .get(index)
            .map(|s| s.frame.explain().to_string())
            .ok_or_else(|| bad("env index unavailable"))
    }
}

/// History derived exclusively from public views and observed action tapes. There is
/// intentionally no snapshot-import method: a rollout world's hidden deck must never
/// become the actor's observation merely because the search owns that world.
#[pyclass]
struct PublicObserver {
    shadow: Option<Rebuilt>,
    view: Option<Value>,
    gone: Vec<Card>,
    seed: String,
    pending: Option<Action>,
    history: Option<PublicHistory>,
    furthest_cleared: u8,
}

fn rekey_ids(old: &Value, new: &Value, known: &ViewIds, aliases: &mut ViewIds) {
    match (old, new) {
        (Value::Object(a), Value::Object(b)) => {
            if let (Some(from), Some(to)) = (
                a.get("id").and_then(Value::as_u64),
                b.get("id").and_then(Value::as_u64),
            ) {
                if let Some(id) = known.get(&from) {
                    aliases.insert(to, *id);
                }
            }
            for (key, value) in a {
                if let Some(other) = b.get(key) {
                    rekey_ids(value, other, known, aliases);
                }
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            for (from, to) in a.iter().zip(b) {
                rekey_ids(from, to, known, aliases);
            }
        }
        _ => {}
    }
}

#[pymethods]
impl PublicObserver {
    #[new]
    #[pyo3(signature=(seed="PUBLIC_OBSERVER"))]
    fn new(seed: &str) -> Self {
        Self {
            shadow: None,
            view: None,
            gone: vec![],
            seed: seed.into(),
            pending: None,
            history: None,
            furthest_cleared: 0,
        }
    }

    fn reset(&mut self) {
        self.shadow = None;
        self.view = None;
        self.gone.clear();
        self.pending = None;
        self.history = None;
        self.furthest_cleared = 0;
    }

    fn update(&mut self, view_json: &str) -> PyResult<()> {
        let view = public_view(serde_json::from_str(view_json).map_err(bad)?);
        let base = self.shadow.as_ref().map(|s| Shadow {
            game: &s.game,
            ids: &s.ids,
            gone: &self.gone,
        });
        let seed = if base.is_none() {
            Some(self.seed.as_str())
        } else {
            None
        };
        let rebuilt = crate::standins::rebuild(&view, base, seed).map_err(bad)?;
        // Only actual successive public outcomes update reward-relevant history.
        // A sampled shadow transition alone is not evidence of a real clear.
        if let Some(previous) = &self.view {
            if previous["phase"].as_str() == Some("selecting_hand")
                && view["phase"].as_str() == Some("round_eval") {
                use jackdaw_core::state::BlindSlot;
                let slot = match previous["game"]["blind_on_deck"].as_str() {
                    Some("Small") => Some(BlindSlot::Small),
                    Some("Big") => Some(BlindSlot::Big),
                    Some("Boss") => Some(BlindSlot::Boss),
                    _ => None,
                };
                let stage = simulation::cleared_stage(previous["game"]["ante"].as_f64().unwrap_or(0.), slot);
                self.furthest_cleared = self.furthest_cleared.max(stage);
            }
        }
        match (&mut self.history, &self.view) {
            (Some(history), Some(previous)) => history.observe(previous, self.pending.as_ref(), &view),
            _ => self.history = Some(PublicHistory::from_view(&view)),
        }
        self.shadow = Some(rebuilt);
        self.view = Some(view);
        self.gone.clear();
        self.pending = None;
        Ok(())
    }

    /// As with NativeBatch, a refused independent shadow is left unchanged; the next
    /// observed view corrects it. Return the refusal rather than concealing it.
    fn step(&mut self, action_json: &str) -> PyResult<bool> {
        let value: Value = serde_json::from_str(action_json).map_err(bad)?;
        let action = Action::from_json(&value).map_err(bad)?;
        let s = self
            .shadow
            .as_mut()
            .ok_or_else(|| bad("PublicObserver.step before update"))?;
        let old: Vec<_> = s.game.playing_cards().copied().collect();
        if self.pending.is_some() {
            return Err(bad("observe the preceding action outcome before stepping again"));
        }
        self.pending = Some(action.clone());
        if s.game.step(&action).is_err() {
            return Ok(false);
        }
        let alive: HashSet<_> = s.game.playing_cards().map(|c| c.sort_id).collect();
        self.gone
            .extend(old.into_iter().filter(|c| !alive.contains(&c.sort_id)));
        Ok(true)
    }

    #[pyo3(signature=(view_json=None,seed=None))]
    fn fork(&self, view_json: Option<&str>, seed: Option<&str>) -> PyResult<Self> {
        if self.pending.is_some() {
            return Err(bad("observe the public outcome with update before forking"));
        }
        let s = self
            .shadow
            .as_ref()
            .ok_or_else(|| bad("PublicObserver.fork before update"))?;
        let old = self.view.as_ref().expect("a rebuilt observer has a view");
        let view = match view_json {
            Some(text) => public_view(serde_json::from_str(text).map_err(bad)?),
            None => old.clone(),
        };
        let mut aliases = s.ids.clone();
        if view_json.is_some() {
            // Rebuilt worlds name the same publicly trackable cards under new opaque
            // IDs. Transfer identity by public position only at an unchanged root.
            // Optional scoring traces are not reproduced by from_player_view.
            let mut a = old.clone();
            let mut b = view.clone();
            a["last_play"] = Value::Null;
            b["last_play"] = Value::Null;
            if !jackdaw_core::rebuild::same_view(&a, &b) {
                return Err(bad("fork rekey requires the same public state"));
            }
            rekey_ids(&a, &b, &s.ids, &mut aliases);
        }
        let base = Shadow {
            game: &s.game,
            ids: &aliases,
            gone: &self.gone,
        };
        let shadow = crate::standins::rebuild(&view, Some(base), seed).map_err(bad)?;
        Ok(Self {
            shadow: Some(shadow),
            view: Some(view),
            gone: vec![],
            seed: seed.unwrap_or(&self.seed).into(),
            pending: None,
            history: self.history.clone(),
            furthest_cleared: self.furthest_cleared,
        })
    }

    #[pyo3(signature=(seed="SEARCH",candidates=64,preview_budget=16,rounds_beaten=0,free_moves=0))]
    fn encode<'py>(
        &self,
        py: Python<'py>,
        seed: &str,
        candidates: usize,
        preview_budget: usize,
        rounds_beaten: u32,
        free_moves: u8,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.pending.is_some() {
            return Err(bad(
                "observe the public outcome with update before encoding",
            ));
        }
        let s = self
            .shadow
            .as_ref()
            .ok_or_else(|| bad("PublicObserver.encode before update"))?;
        let view = self.view.as_ref().expect("a rebuilt observer has a view");
        let base = Shadow {
            game: &s.game,
            ids: &s.ids,
            gone: &self.gone,
        };
        // Independent actor reconstruction; never reuse the rollout world's hidden state.
        let actor = crate::standins::rebuild(view, Some(base), Some(seed)).map_err(bad)?;
        encode_frame(
            py,
            view.clone(),
            &actor.game,
            seed,
            candidates,
            preview_budget,
            rounds_beaten,
            free_moves,
            self.furthest_cleared,
            self.history.as_ref().expect("observed history"),
            candidates::Options::default(),
        )
    }
}

fn encode_frame<'py>(
    py: Python<'py>,
    v: Value,
    game: &Game,
    seed: &str,
    candidates: usize,
    preview_budget: usize,
    rounds_beaten: u32,
    free_moves: u8,
    furthest_cleared: u8,
    history: &PublicHistory,
    options: candidates::Options,
) -> PyResult<Bound<'py, PyDict>> {
    if !(23..=512).contains(&candidates) {
        return Err(bad("candidates must be 23..512"));
    }
    let cfg = Config {
        stakes: vec![],
        decks: vec![],
        k: candidates,
        budget: preview_budget,
        max_steps: 1,
        progress_reward_scale: 0.,
        options,
        practice: 0.,
        practice_min_ante: 5.,
        replay: 0.,
        replay_wins: 3,
        special_start: 0.,
        special_start_pool: vec![],
        tape: false,
        smods_s08: false,
        start_jokers: vec![],
        banned_jokers: vec![],
        hidden_draws: 0,
        hidden_blind: false,
    };
    let salt = seed.bytes().fold(0u64, |a, b| rng(a ^ b as u64));
    let f = Frames::new(
        v,
        game,
        &mut Encoder::new(),
        rounds_beaten,
        &cfg,
        free_moves,
        salt,
        furthest_cleared,
        history,
        [0.; 5],
    )
    .map_err(bad)?;
    let d = packet(py, &[&f], &[])?;
    d.set_item(
        "choices",
        as_py(
            py,
            &json!(
                f.options
                    .iter()
                    .map(candidates::Choice::explain)
                    .collect::<Vec<_>>()
            ),
        )?,
    )?;
    d.set_item("spec", spec(py, candidates)?)?;
    Ok(d)
}
impl NativeBatch {
    fn output<'py>(&self, py: Python<'py>, events: &[Outcome]) -> PyResult<Bound<'py, PyDict>> {
        let frames: Vec<_> = self.slots.iter().map(|s| &s.frame).collect();
        packet(py, &frames, events)
    }
}
#[pyfunction]
#[pyo3(signature=(view_json,seed="SEARCH",candidates=64,preview_budget=16,rounds_beaten=0,free_moves=0,offer_free_moves=true,exhaustive_preview=false,lookahead_samples=0,discard_samples=0,must_use=false,sell_what_if_shop_only=false,sell_what_if_boss_only=false,card_order=false,no_sales_between_rounds=false,money_columns=false,special_witnesses=false,exact_top=0,intended_discards=false))]
fn encode_public<'py>(
    py: Python<'py>,
    view_json: &str,
    seed: &str,
    candidates: usize,
    preview_budget: usize,
    rounds_beaten: u32,
    free_moves: u8,
    offer_free_moves: bool,
    exhaustive_preview: bool,
    lookahead_samples: usize,
    discard_samples: usize,
    must_use: bool,
    sell_what_if_shop_only: bool,
    sell_what_if_boss_only: bool,
    card_order: bool,
    no_sales_between_rounds: bool,
    money_columns: bool,
    special_witnesses: bool,
    exact_top: usize,
    intended_discards: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if lookahead_samples > 16 || discard_samples > 16 {
        return Err(bad("lookahead_samples must be at most 16"));
    }
    let v = public_view(serde_json::from_str(view_json).map_err(bad)?);
    let history = PublicHistory::from_view(&v);
    let s = crate::standins::rebuild(&v, None, Some(seed)).map_err(bad)?;
    encode_frame(
        py,
        v,
        &s.game,
        seed,
        candidates,
        preview_budget,
        rounds_beaten,
        free_moves,
        0,
        &history,
        candidates::Options {
            free_moves: offer_free_moves,
            exhaustive: exhaustive_preview,
            lookahead: lookahead_samples,
            discard_samples,
            must_use,
            // A search node is encoded as it stands; only a live run drags its jokers.
            auto_order: false,
            order_choices: false,
            sell_what_if_shop_only,
            sell_what_if_boss_only,
            card_order,
            no_sales_between_rounds,
            money: money_columns,
            special_witnesses,
            exact_top,
            intended_discards,
        },
    )
}
/// Apply the same public information boundary before external rollout reconstruction.
#[pyfunction]
fn sanitize_public_view(view_json: &str) -> PyResult<String> {
    Ok(public_view(serde_json::from_str(view_json).map_err(bad)?).to_string())
}
/// Accumulated (section, nanoseconds, calls) of the hot-path timers; empty unless the
/// module was built with the `profile` feature.
#[pyfunction]
#[pyo3(signature=(reset=false))]
fn profile_counters(reset: bool) -> Vec<(&'static str, u64, u64)> {
    prof::snapshot(reset)
}
#[pymodule]
fn balatro_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(profile_counters, m)?)?;
    m.add_function(wrap_pyfunction!(sanitize_public_view, m)?)?;
    m.add_class::<NativeBatch>()?;
    m.add_class::<PublicObserver>()?;
    m.add_function(wrap_pyfunction!(encode_public, m)?)?;
    Ok(())
}
