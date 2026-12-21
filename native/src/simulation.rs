use crate::{
    public_history::{PublicHistory, public_view},
    candidates::{Choice, Options, build},
    features::{Board, C, D, DECKS, E, G, I, J},
};
use jackdaw_core::state::Phase;
use jackdaw_core::{
    action::Action,
    card::Card,
    debug::{AddKey, AddSpec},
    game::Game,
    rebuild::{Rebuilt, Shadow},
    run::RunSpec,
    state::BlindSlot,
};
use jackdaw_env::{
    observation::Encoder,
    reward::{StateSummary, Transition},
};
use serde_json::{Value, json};
use std::collections::HashSet;

#[derive(Clone)]
pub struct Config {
    pub stakes: Vec<u8>,
    pub decks: Vec<String>,
    pub k: usize,
    pub budget: usize,
    pub max_steps: u32,
    pub progress_reward_scale: f32,
    pub options: Options,
    /// Share of automatic resets that restart from a saved late blind-select state of the
    /// same lane with fresh randomness, instead of a new run. Zero disables practice.
    pub practice: f32,
    /// Only blind-select states at or beyond this ante are saved for practice.
    pub practice_min_ante: f64,
    /// Diagnostic only: jokers every new run starts with (to study a rare joker on purpose).
    /// Never set by a training config.
    pub start_jokers: Vec<String>,
    /// Diagnostic only (author 12-11, joker-ban probe): jokers that never enter any pool of the real
    /// run (shops, packs, tags), the way a challenge bans cards. The policy is not told. Never set
    /// by a training config; empty leaves every run as it was.
    pub banned_jokers: Vec<String>,
    /// Rows of hidden information for a training-only critic: the next this many cards the
    /// real run will draw (`hidden_rows`). Zero leaves the frames without them.
    pub hidden_draws: usize,
    /// For the same critic: a summary of what the next blind does under greedy play with the
    /// real run's future (`hidden_blind`).
    pub hidden_blind: bool,
    /// Share of automatic resets that replay a seed this lane lost, from its first blind (the
    /// same real run; a fresh public guess). Zero disables replay. Applies to resets that are
    /// not practice restarts.
    pub replay: f32,
    /// A replayed seed leaves the lane's list once it has been won this many times.
    pub replay_wins: u8,
    /// Training only (author 12-03, special-joker starts): share of new random runs (not fixed
    /// seeds, practice restarts or replays) that start with one joker of `special_start_pool`,
    /// drawn on a stream of its own, so zero leaves every run as it was.
    pub special_start: f32,
    /// The jokers a special start draws from, uniformly.
    pub special_start_pool: Vec<String>,
    /// Diagnostic only (experiments/real_replay.py): every engine action applied to the real run
    /// is recorded, and the finished episode's report carries them, in order, as "tape". Never set
    /// by a training config; off, nothing is recorded and nothing else changes.
    pub tape: bool,
    /// Diagnostic only (experiments/real_replay.py): new real runs roll Sigil, Grim, Familiar and
    /// Incantation as Steamodded does (`GameState::smods_s08`, docs/live.md S08), so a replay
    /// stays in step with the real game. The shadow (the policy's inputs) stays vanilla. Never
    /// set by a training config.
    pub smods_s08: bool,
}

/// Columns of one hidden row: present, order / k, centre id + 1, rank id (2..14, 0 for none),
/// suit, edition, seal (each 1..4 as the entity rows count them, 0 for none), debuff.
pub const HIDDEN_COLS: usize = 8;

/// The next `k` cards the real run will draw, in order: information hidden from the player,
/// for a critic used only in training. It never enters a frame the policy reads.
///
/// During a round a card is drawn from the end of the draw pile (`Areas::draw_cards`). Between
/// rounds every card is back in the pile and the next blind's selection shuffles it
/// (`Game::new_round_shuffle`): sorted by sort id, then shuffled with the run's "nr<ante>"
/// stream. That shuffle is done here on copies, so a shop decision sees the draws of the
/// round that follows it, as long as the deck does not change before then. Cards held out of
/// the pile meanwhile (an Arcana pack's hand) are counted in, as the shuffle will count them.
pub fn hidden_rows(real: &Game, k: usize) -> Vec<f32> {
    use jackdaw_core::card::{EditionKind, Seal, Suit};
    let mut out = vec![0f32; k * HIDDEN_COLS];
    if k == 0 {
        return out;
    }
    for (i, c) in next_draws(real).iter().take(k).enumerate() {
        let r = &mut out[i * HIDDEN_COLS..(i + 1) * HIDDEN_COLS];
        r[0] = 1.;
        r[1] = i as f32 / k as f32;
        r[2] = f32::from(c.center.0) + 1.;
        r[3] = f32::from(c.get_id().unwrap_or(0));
        r[4] = c.base.as_ref().map_or(0., |b| match b.suit {
            Suit::Spades => 1.,
            Suit::Hearts => 2.,
            Suit::Clubs => 3.,
            Suit::Diamonds => 4.,
        });
        r[5] = c.edition.as_ref().map_or(0., |e| match e.kind {
            EditionKind::Foil => 1.,
            EditionKind::Holo => 2.,
            EditionKind::Polychrome => 3.,
            EditionKind::Negative => 4.,
        });
        r[6] = c.seal.as_ref().map_or(0., |s| match s {
            Seal::Red => 1.,
            Seal::Blue => 2.,
            Seal::Gold => 3.,
            Seal::Purple => 4.,
        });
        r[7] = f32::from(c.debuff);
    }
    out
}

/// Columns of the hidden summary of the next blind (`hidden_blind`).
pub const HIDDEN_BLIND_COLS: usize = 6;

/// What the next blind does under greedy play with the real run's own future, for the
/// separate critic only. A copy of the real run is walked to its next hand decision with the
/// default moves (leave the shop, select the blind, cash out, skip a pack; at a hand decision
/// it stays in the blind it is in), then every hand plays the best play the public preview
/// would pick (`lookahead::best_selection`, no discards, no joker reordering) until the blind
/// ends. Draws, shuffles and rolls are the real run's. Columns: valid, cleared,
/// ln((chips + 1) / blind chips) clamped to [-6, 3] / 4, hands played / hands left at the
/// start, ln(1 + the first hand's score) / 12, boss. All zero when it cannot be measured.
pub fn hidden_blind(real: &Game, shelter: bool) -> Vec<f32> {
    let mut out = vec![0f32; HIDDEN_BLIND_COLS];
    let run = || -> Option<[f32; HIDDEN_BLIND_COLS]> {
        let mut g = real.clone();
        if g.gs.phase != Phase::SelectingHand && !crate::lookahead::advance(&mut g, shelter) {
            return None;
        }
        let (need, boss) = {
            let b = g.gs.blind.as_ref()?;
            (b.chips.max(1.), b.boss)
        };
        let hands = g.gs.current_round.hands_left.max(1.);
        let mut memo = crate::lookahead::Memo::default();
        let mut played = 0f64;
        let mut first: Option<f64> = None;
        let mut chips = g.gs.chips;
        for _ in 0..16 {
            if g.gs.phase != Phase::SelectingHand {
                break;
            }
            let Some((sel, score)) = crate::lookahead::best_selection(&g, 0x5eed, &mut memo) else {
                break;
            };
            first.get_or_insert(score);
            g.step_in_place(&Action::PlayHand(sel.to_vec())).ok()?;
            played += 1.;
            chips = chips.max(g.gs.chips);
        }
        let cleared = matches!(g.gs.phase, Phase::RoundEval | Phase::Shop);
        if cleared {
            chips = chips.max(need);
        }
        Some([
            1.,
            f32::from(cleared),
            (((chips + 1.) / need).ln() as f32).clamp(-6., 3.) / 4.,
            (played / hands) as f32,
            (first.unwrap_or(0.).max(0.).ln_1p() as f32).min(80.) / 12.,
            f32::from(boss),
        ])
    };
    if let Ok(Some(row)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        if row.iter().all(|x| x.is_finite()) {
            out.copy_from_slice(&row);
        }
    }
    out
}

/// The training-only parts of a frame, from the real run (empty unless the config asks).
pub fn fill_hidden(frame: &mut Frames, real: &Game, cfg: &Config) {
    frame.hidden = hidden_rows(real, cfg.hidden_draws);
    frame.hidden_blind = if cfg.hidden_blind { hidden_blind(real, cfg.options.auto_order) } else { Vec::new() };
}

/// The cards of the real run in the order it will draw them, the next one first (see
/// `hidden_rows`).
pub fn next_draws(real: &Game) -> Vec<&Card> {
    use jackdaw_core::area::AreaId;
    let areas = &real.gs.areas;
    let mut cards: Vec<&Card> = if real.gs.phase == Phase::SelectingHand {
        areas.get(AreaId::Deck).into_iter().collect()
    } else {
        let mut all: Vec<&Card> = [AreaId::Deck, AreaId::Hand, AreaId::Discard, AreaId::Play]
            .into_iter()
            .flat_map(|a| areas.get(a))
            .collect();
        all.sort_by_key(|c| c.sort_id);
        let mut rng = real.gs.rng.clone();
        let key = jackdaw_core::rng::Key::new("nr").n(real.gs.round_resets.ante);
        jackdaw_core::rng::shuffle(&mut all, rng.seed(&key));
        all
    };
    cards.reverse();
    cards
}

/// A real run paused at a blind selection, with the run-level bookkeeping the rewards and
/// the public history need. It is training curriculum state and never enters an observation.
#[derive(Clone)]
struct Saved {
    game: Game,
    rounds: u32,
    max_ante: f64,
    furthest_cleared: u8,
    history: PublicHistory,
}
const SAVED_PER_LANE: usize = 12;

/// A seed this lane lost (a full run, not a practice restart), kept for replay. Training
/// curriculum state, never part of an observation.
#[derive(Clone, Debug, PartialEq)]
struct Lost {
    seed: String,
    stake: u8,
    deck: String,
    wins: u8,
}
const LOST_PER_LANE: usize = 12;

/// The lane's list after an episode: a replayed seed counts its wins and leaves at
/// `wins_to_retire`; a new loss (`admit`) joins, the oldest leaving when the list is full.
fn note_outcome(lost: &mut Vec<Lost>, replayed: Option<usize>, won: bool, admit: bool,
                run: Option<&(String, u8, String)>, wins_to_retire: u8) {
    if let Some(i) = replayed {
        if won && i < lost.len() {
            lost[i].wins += 1;
            if lost[i].wins >= wins_to_retire {
                lost.remove(i);
            }
        }
    } else if admit {
        if let Some((seed, stake, deck)) = run {
            if lost.len() >= LOST_PER_LANE {
                lost.remove(0);
            }
            lost.push(Lost { seed: seed.clone(), stake: *stake, deck: deck.clone(), wins: 0 });
        }
    }
}

/// Which listed seed the next reset replays, if any (its own draw, so the practice stream
/// is the same with replay on or off).
fn replay_pick(lost: &[Lost], root: u64, sequence: u64, share: f32) -> Option<usize> {
    if share <= 0. || lost.is_empty() {
        return None;
    }
    let draw = rng(rng(root ^ rng(sequence)) ^ 0x5265706c6179);
    let pick = (draw >> 11) as f64 / (1u64 << 53) as f64;
    (pick < f64::from(share)).then(|| (draw % lost.len() as u64) as usize)
}

/// The ordinal of the blind actually cleared, based on the pre-action ante.
/// The high-water mark prevents rewards from being farmed by lowering the ante.
pub fn cleared_stage(ante: f64, slot: Option<BlindSlot>) -> u8 {
    slot.map_or(0, |s| (3. * (ante - 1.) + s.index() as f64 + 1.).clamp(0., 24.) as u8)
}

fn progression_bonus(highest: &mut u8, cleared: u8, scale: f32) -> f32 {
    let previous = *highest;
    *highest = previous.max(cleared.min(24));
    scale * f32::from(*highest - previous) / 24.
}
/// A special-start share in [0, 1]; a share above zero needs a pool of joker keys.
pub fn validate_special_start(share: f32, pool: &[String]) -> Result<(), String> {
    if !share.is_finite() || !(0. ..=1.).contains(&share) {
        return Err("special_start_fraction must be in [0, 1]".into());
    }
    if share > 0. && pool.is_empty() {
        return Err("special_start_pool must name at least one joker when special_start_fraction is above 0".into());
    }
    for key in pool {
        if !AddKey::parse(key).is_some_and(|k| matches!(k, AddKey::Joker(_))) {
            return Err(format!("special_start_pool must name jokers ({key} is not one)"));
        }
    }
    Ok(())
}

pub fn validate(stakes: &[u8], decks: &[String]) -> Result<(), String> {
    if stakes.is_empty() || stakes.iter().any(|s| !(1..=8).contains(s)) {
        return Err("stakes must contain values in 1..8".into());
    }
    if decks.is_empty() || decks.iter().any(|d| !DECKS.contains(&d.as_str())) {
        return Err("decks must contain standard Balatro back keys".into());
    }
    Ok(())
}
pub fn rng(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
pub fn seedstr(s: u64) -> String {
    format!("{s:016X}")
}
pub struct Frames {
    pub view: Value,
    pub b: Board,
    pub options: Vec<Choice>,
    pub preview: usize,
    pub clipped: usize,
    pub k: usize,
    /// Build-strength features shown in global[1171..1176]; carried through a hand phase.
    pub strength: [f32; 5],
    /// `hidden_rows` of the real run (empty unless `Config::hidden_draws`); training only.
    pub hidden: Vec<f32>,
    /// `hidden_blind` of the real run (empty unless `Config::hidden_blind`); training only.
    pub hidden_blind: Vec<f32>,
}
impl Frames {
    pub fn new(
        view: Value,
        g: &Game,
        enc: &mut Encoder,
        rounds: u32,
        cfg: &Config,
        free: u8,
        salt: u64,
        furthest_cleared: u8,
        history: &PublicHistory,
        carried: [f32; 5],
    ) -> Result<Self, String> {
        let _frame_timer = crate::prof::scope(crate::prof::FRAME);
        let timer = crate::prof::scope(crate::prof::BOARD);
        let mut b = Board::new(&view, g, enc, rounds);
        drop(timer);
        b.global[1110] = f32::from(free.min(6)) / 6.;
        b.global[1111] = f32::from(furthest_cleared.min(24)) / 24.;
        history.encode(&mut b.global);
        let timer = crate::prof::scope(crate::prof::BUILD);
        let (options, preview, clipped, base) =
            build(g, &b, cfg.k, cfg.budget, free, salt, cfg.options)?;
        drop(timer);
        let mut strength = [0.; 5];
        if cfg.options.lookahead > 0 {
            // A run-level state measures the build against its next blind. During that
            // blind the same estimate stays visible, so the critic keeps a fixed reference.
            strength = match base {
                Some(s) => s.features(),
                None if g.gs.phase == Phase::SelectingHand => carried,
                None => [0.; 5],
            };
            b.global[1171..1176].copy_from_slice(&strength);
            // The best previewed play of this decision, which only candidates showed before.
            let mut ratio = 0f32;
            let mut score = 0f32;
            for c in &options {
                if c.row[0] == 0. && c.row[7] > 0. {
                    ratio = ratio.max(c.row[10]);
                    score = score.max(c.row[8]);
                }
            }
            b.global[1176] = ratio / 4.;
            b.global[1177] = score / 12.;
        }
        Ok(Self {
            view,
            b,
            options,
            preview,
            clipped,
            k: cfg.k,
            strength,
            hidden: Vec::new(),
            hidden_blind: Vec::new(),
        })
    }
    pub fn explain(&self) -> Value {
        json!({"view":self.view,"candidates": self.options.iter().map(Choice::explain).collect::<Vec<_>>()})
    }
    pub fn cols(&self) -> [(&'static str, usize); 5] {
        [
            ("global", G),
            ("entities", E * D),
            ("inventory", I * J),
            ("candidates", self.k * C),
            ("meta", 8),
        ]
    }
}
pub struct Slot {
    pub real: Game,
    pub shadow: Rebuilt,
    pub frame: Frames,
    encoder: Encoder,
    root: u64,
    public_root: Option<u64>,
    sequence: u64,
    key: u64,
    pub steps: u32,
    pub rounds: u32,
    max_ante: f64,
    furthest_cleared: u8,
    free: u8,
    history: PublicHistory,
    saved: Vec<Saved>,
    saved_seen: u64,
    /// This episode restarted from a saved state; it is reported apart from full runs.
    practice: bool,
    start_stage: u8,
    /// Joker centers, left to right, when the automatic order last looked at them.
    arranged: Vec<u16>,
    /// Blind selections of this episode that fed a joker to the Ceremonial Dagger.
    fed: u32,
    /// Seed, stake and deck of this run when it is a full run (None for a practice restart).
    run: Option<(String, u8, String)>,
    /// Seeds this lane lost, for replay (`Config::replay`).
    lost: Vec<Lost>,
    /// This episode replays `lost[i]`.
    replayed: Option<usize>,
    /// The engine actions applied to `real` this episode, when `Config::tape` is on.
    tape: Vec<Value>,
}
/// Map the ids of `new` (a screen like `old`, its cards under other ids) to the sort ids `known`
/// gives the same places of `old`: two views of one screen have the same shape, so the walk
/// pairs every card with its counterpart.
fn follow_ids(old: &Value, new: &Value, known: &jackdaw_core::rebuild::ViewIds, out: &mut jackdaw_core::rebuild::ViewIds) {
    match (old, new) {
        (Value::Object(a), Value::Object(b)) => {
            if let (Some(from), Some(to)) = (a.get("id").and_then(Value::as_u64), b.get("id").and_then(Value::as_u64)) {
                if let Some(id) = known.get(&from) {
                    out.insert(to, *id);
                }
            }
            for (key, value) in a {
                if let Some(other) = b.get(key) {
                    follow_ids(value, other, known, out);
                }
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            for (x, y) in a.iter().zip(b) {
                follow_ids(x, y, known, out);
            }
        }
        _ => {}
    }
}
/// Apply free joker drags to a run. The first one the engine refuses ends the sequence.
/// Returns how many were applied (the first that many of `drags`); when any was, the public
/// view has to be read again.
fn drag(real: &mut Game, drags: &[Action]) -> usize {
    let mut moved = 0;
    for step in drags {
        if real.step(step).is_err() {
            break;
        }
        moved += 1;
    }
    moved
}
#[derive(Default)]
pub struct Outcome {
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
    pub applied: bool,
    pub meaningful: bool,
    pub refused: bool,
    pub rebuild_error: bool,
    pub episode: Option<Value>,
    pub final_frame: Option<Frames>,
    pub extra_preview: usize,
    pub extra_overflow: usize,
}
impl Slot {
    pub fn new(
        root: u64,
        seq: u64,
        cfg: &Config,
        fixed: Option<(&str, u8, &str)>,
        public_root: Option<u64>,
    ) -> Result<Self, String> {
        let stream = rng(root ^ rng(seq));
        let public_stream = rng(public_root.unwrap_or(root) ^ rng(seq));
        let key = rng(public_stream ^ 0x56696577);
        let seed = seedstr(rng(stream ^ 0x5265616c));
        let guess = seedstr(rng(public_stream ^ 0x4775657373));
        let (seed, stake, deck) = fixed.unwrap_or((
            &seed,
            cfg.stakes[rng(stream ^ 1) as usize % cfg.stakes.len()],
            &cfg.decks[rng(stream ^ 2) as usize % cfg.decks.len()],
        ));
        let mut real = Game::new_run(&RunSpec {
            back: jackdaw_data::center_by_key(deck).ok_or("invalid back")?,
            stake,
            seed: seed.into(),
            challenge: None,
        })?;
        real.gs.smods_s08 = cfg.smods_s08;
        for joker in &cfg.banned_jokers {
            AddKey::parse(joker).filter(|k| matches!(k, AddKey::Joker(_))).ok_or("banned_jokers must name jokers")?;
            real.gs.sets.banned_keys.insert(joker.clone());
        }
        for joker in &cfg.start_jokers {
            let key = AddKey::parse(joker).filter(|k| matches!(k, AddKey::Joker(_))).ok_or("start_jokers must name jokers")?;
            real.debug_add(&AddSpec::new(key)).map_err(|e| e.to_string())?;
        }
        // A special start: only new random runs, on a stream no other draw uses.
        let mut special = false;
        if fixed.is_none() && cfg.special_start > 0. && !cfg.special_start_pool.is_empty() {
            let draw = rng(stream ^ 0x5370656369616c);
            if ((draw >> 11) as f64 / (1u64 << 53) as f64) < f64::from(cfg.special_start) {
                let joker = &cfg.special_start_pool[(draw % cfg.special_start_pool.len() as u64) as usize];
                let key = AddKey::parse(joker).filter(|k| matches!(k, AddKey::Joker(_))).ok_or("special_start_pool must name jokers")?;
                real.debug_add(&AddSpec::new(key)).map_err(|e| e.to_string())?;
                special = true;
            }
        }
        let mut view = public_view(real.player_view(key));
        let history = PublicHistory::from_view(&view);
        let mut shadow =
            crate::standins::rebuild(&view, None, Some(&guess)).map_err(|e| e.to_string())?;
        // Dealt jokers get the place a refresh would give them at a blind selection.
        let mut tape = Vec::new();
        if cfg.options.auto_order && (!cfg.start_jokers.is_empty() || special) {
            let drags = crate::order::shelter(&shadow.game);
            let moved = drag(&mut real, &drags);
            if cfg.tape {
                tape.extend(drags[..moved].iter().map(Action::to_json));
            }
            if moved > 0 {
                view = public_view(real.player_view(key));
                shadow = crate::standins::rebuild(&view, None, Some(&guess)).map_err(|e| e.to_string())?;
            }
        }
        let mut encoder = Encoder::new();
        let mut frame = Frames::new(
            view,
            &shadow.game,
            &mut encoder,
            0,
            cfg,
            0,
            rng(public_stream ^ 0x43616e64),
            0,
            &history,
            [0.; 5],
        )?;
        fill_hidden(&mut frame, &real, cfg);
        let max_ante = real.gs.round_resets.ante;
        Ok(Self {
            real,
            shadow,
            frame,
            encoder,
            root,
            public_root,
            sequence: seq,
            key,
            steps: 0,
            rounds: 0,
            max_ante,
            furthest_cleared: 0,
            free: 0,
            history,
            saved: Vec::new(),
            saved_seen: 0,
            practice: false,
            start_stage: 0,
            arranged: Vec::new(),
            fed: 0,
            run: Some((seed.to_string(), stake, deck.to_string())),
            lost: Vec::new(),
            replayed: None,
            tape,
        })
    }
    /// Restart from a saved blind selection. The real run gets a new seed, so every later
    /// shuffle, shop and roll is new; the shadow is rebuilt from the public view alone.
    fn practice(
        saved: &Saved,
        root: u64,
        seq: u64,
        cfg: &Config,
        public_root: Option<u64>,
    ) -> Result<Self, String> {
        let stream = rng(root ^ rng(seq));
        let public_stream = rng(public_root.unwrap_or(root) ^ rng(seq));
        let key = rng(public_stream ^ 0x56696577);
        let guess = seedstr(rng(public_stream ^ 0x4775657373));
        let mut real = saved.game.clone();
        real.gs.rng = jackdaw_core::rng::Rng::new(&seedstr(rng(stream ^ 0x5265616c)));
        let view = public_view(real.player_view(key));
        let history = saved.history.clone();
        let shadow =
            crate::standins::rebuild(&view, None, Some(&guess)).map_err(|e| e.to_string())?;
        let mut encoder = Encoder::new();
        let mut frame = Frames::new(
            view,
            &shadow.game,
            &mut encoder,
            saved.rounds,
            cfg,
            0,
            rng(public_stream ^ 0x43616e64),
            saved.furthest_cleared,
            &history,
            [0.; 5],
        )?;
        fill_hidden(&mut frame, &real, cfg);
        Ok(Self {
            real,
            shadow,
            frame,
            encoder,
            root,
            public_root,
            sequence: seq,
            key,
            steps: 0,
            rounds: saved.rounds,
            max_ante: saved.max_ante,
            furthest_cleared: saved.furthest_cleared,
            free: 0,
            history,
            saved: Vec::new(),
            saved_seen: 0,
            practice: true,
            start_stage: saved.furthest_cleared,
            arranged: Vec::new(),
            fed: 0,
            run: None,
            lost: Vec::new(),
            replayed: None,
            tape: Vec::new(),
        })
    }
    /// Fresh luck from here on, for same-state counterfactual tests (experiments/twin_probe.py;
    /// training never calls it). The real run's RNG is replaced by one keyed by `salt`, as a
    /// practice start does, so every later shuffle, shop, pack, tag and boss comes out
    /// differently, while nothing the player can see changes (the legality tests show that the
    /// frame never reads the RNG). Two lanes in the same state given the same salt stay twins.
    pub fn reseed(&mut self, salt: u64) {
        self.real.gs.rng = jackdaw_core::rng::Rng::new(&seedstr(rng(salt ^ 0x5477696e)));
    }
    /// A scout of this lane, for luck estimates (experiments/luck_probe.py; training never
    /// calls it): the same real run, rebuilt from its public view alone (a fresh public
    /// reconstruction, as a practice start makes, but keyed by this lane, so every scout of it
    /// shows the same frame). With `salt`, the scout's hidden future is drawn again from what
    /// the player knows: fresh luck (`reseed`) and the hidden order of the draw pile shuffled
    /// anew. Without, it keeps the real run's luck and order.
    pub fn scout(&self, cfg: &Config, salt: Option<u64>) -> Result<Slot, String> {
        use jackdaw_core::area::AreaId;
        let mut real = self.real.clone();
        if let Some(salt) = salt {
            real.gs.rng = jackdaw_core::rng::Rng::new(&seedstr(rng(salt ^ 0x53636f75)));
            let mut pile = real.gs.areas.get(AreaId::Deck).to_vec();
            let mut order = jackdaw_core::rng::Rng::new(&seedstr(rng(salt ^ 0x4465636b)));
            jackdaw_core::rng::shuffle(&mut pile, order.seed(&jackdaw_core::rng::Key::new("scout")));
            real.gs.areas.clear(AreaId::Deck);
            real.gs.areas.set(AreaId::Deck, pile);
        }
        let view = public_view(real.player_view(self.key));
        let guess = seedstr(rng(self.key ^ 0x4775657373));
        let shadow = crate::standins::rebuild(&view, None, Some(&guess)).map_err(|e| e.to_string())?;
        self.lane_on(real, view, shadow, cfg)
    }
    /// A world the player could be in, for test-time search (balatro_ai/search_native.py;
    /// training never calls it). The world is rebuilt from what the player knows: the lane's
    /// screen, and what its public reconstruction knows from the lane's own actions (cards used
    /// or played this ante, hidden counters its purchases moved). Its hidden parts are drawn
    /// from `salt`: new luck, a new order of the draw pile, and stand-ins for face-down cards.
    /// Nothing the real run hides enters it.
    ///
    /// The returned lane plays that world from here. Its own picture of the world is the lane's
    /// reconstruction as it is, so it shows the lane's frame and offers the lane's moves in the
    /// same order, and it knows no more of the world it plays than the lane knows of the real run.
    pub fn imagine(&self, cfg: &Config, salt: u64) -> Result<Slot, String> {
        let base = Shadow { game: &self.shadow.game, ids: &self.shadow.ids, gone: &[] };
        let world = crate::standins::rebuild(&self.frame.view, Some(base), Some(&seedstr(rng(salt ^ 0x496d6167))))
            .map_err(|e| e.to_string())?;
        let view = public_view(world.game.player_view(self.key));
        // The imagined screen is the lane's, its cards under other ids: the lane's reconstruction
        // follows them by place.
        let mut ids = jackdaw_core::rebuild::ViewIds::new();
        follow_ids(&self.frame.view, &view, &self.shadow.ids, &mut ids);
        let shadow = Rebuilt { game: self.shadow.game.clone(), ids };
        self.lane_on(world.game, view, shadow, cfg)
    }
    /// A lane like this one, playing `real` from here, its frame built from `view` (`real`'s
    /// screen) and `shadow` (its public reconstruction); counters and history are this lane's.
    fn lane_on(&self, real: Game, view: Value, shadow: Rebuilt, cfg: &Config) -> Result<Slot, String> {
        let mut encoder = Encoder::new();
        let mut frame = Frames::new(
            view,
            &shadow.game,
            &mut encoder,
            self.rounds,
            cfg,
            self.free,
            rng(self.key ^ self.steps as u64),
            self.furthest_cleared,
            &self.history,
            self.frame.strength,
        )?;
        fill_hidden(&mut frame, &real, cfg);
        Ok(Self {
            real,
            shadow,
            frame,
            encoder,
            root: self.root,
            public_root: self.public_root,
            sequence: self.sequence,
            key: self.key,
            steps: self.steps,
            rounds: self.rounds,
            max_ante: self.max_ante,
            furthest_cleared: self.furthest_cleared,
            free: self.free,
            history: self.history.clone(),
            saved: Vec::new(),
            saved_seen: 0,
            practice: self.practice,
            start_stage: self.start_stage,
            arranged: self.arranged.clone(),
            fed: self.fed,
            run: None,
            lost: Vec::new(),
            replayed: None,
            tape: Vec::new(),
        })
    }
    /// The lane's next episode: a practice restart, a replayed lost seed, or a new run. The
    /// lane's saved states and lost seeds move to it.
    fn restart(&mut self, sequence: u64, cfg: &Config) -> Result<Slot, String> {
        let _restart_timer = crate::prof::scope(crate::prof::NEW_EPISODE);
        let draw = rng(rng(self.root ^ rng(sequence)) ^ 0x5072616374);
        let pick = (draw >> 11) as f64 / (1u64 << 53) as f64;
        let mut replayed = None;
        let mut new = if cfg.practice > 0. && !self.saved.is_empty() && pick < cfg.practice as f64 {
            let choice = &self.saved[(draw % self.saved.len() as u64) as usize];
            // A saved state that no longer rebuilds falls back to a new run.
            Slot::practice(choice, self.root, sequence, cfg, self.public_root)
                .or_else(|_| Slot::new(self.root, sequence, cfg, None, self.public_root))?
        } else if let Some(i) = replay_pick(&self.lost, self.root, sequence, cfg.replay) {
            let Lost { seed, stake, deck, .. } = self.lost[i].clone();
            match Slot::new(self.root, sequence, cfg, Some((&seed, stake, &deck)), self.public_root) {
                Ok(slot) => {
                    replayed = Some(i);
                    slot
                }
                Err(_) => Slot::new(self.root, sequence, cfg, None, self.public_root)?,
            }
        } else {
            Slot::new(self.root, sequence, cfg, None, self.public_root)?
        };
        new.saved = std::mem::take(&mut self.saved);
        new.saved_seen = self.saved_seen;
        new.lost = std::mem::take(&mut self.lost);
        new.replayed = replayed;
        Ok(new)
    }
    fn refresh(&mut self, cfg: &Config, gone: &[Card], action: &Action) -> Result<(), String> {
        let timer = crate::prof::scope(crate::prof::VIEW);
        let part = crate::prof::scope(crate::prof::PLAYER_VIEW);
        let raw = self.real.player_view(self.key);
        drop(part);
        let part = crate::prof::scope(crate::prof::PUBLIC_VIEW);
        let mut view = public_view(raw);
        drop(part);
        let part = crate::prof::scope(crate::prof::HISTORY);
        self.history.observe(&self.frame.view, Some(action), &view);
        drop(part);
        drop(timer);
        let timer = crate::prof::scope(crate::prof::REBUILD);
        let base = Shadow {
            game: &self.shadow.game,
            ids: &self.shadow.ids,
            gone,
        };
        self.shadow = crate::standins::rebuild(&view, Some(base), None).map_err(|e| e.to_string())?;
        drop(timer);
        if cfg.options.auto_order {
            // Free joker drags chosen on the public reconstruction, applied to the real run.
            // Before a blind is selected a Ceremonial Dagger goes where it destroys nothing;
            // otherwise the score order, before every hand and whenever the jokers changed.
            let centers = |g: &Game| -> Vec<u16> { g.gs.areas.jokers().iter().map(|c| c.center.0).collect() };
            let now = centers(&self.shadow.game);
            let phase = self.shadow.game.gs.phase;
            let drags = if phase == Phase::BlindSelect {
                crate::order::shelter(&self.shadow.game)
            } else if now.len() >= 2 && phase == Phase::SelectingHand {
                // The hand is on the table: the order is judged by the plays actually on offer.
                crate::order::plan_at_hand(&self.shadow.game, rng(self.key ^ self.steps as u64))
            } else if now.len() >= 2 && now != self.arranged {
                crate::order::plan(&self.shadow.game, rng(self.key ^ self.steps as u64))
            } else {
                vec![]
            };
            let moved = drag(&mut self.real, &drags);
            if cfg.tape {
                self.tape.extend(drags[..moved].iter().map(Action::to_json));
            }
            if moved > 0 {
                view = public_view(self.real.player_view(self.key));
                let base = Shadow {
                    game: &self.shadow.game,
                    ids: &self.shadow.ids,
                    gone: &[],
                };
                self.shadow = crate::standins::rebuild(&view, Some(base), None).map_err(|e| e.to_string())?;
            }
            self.arranged = centers(&self.shadow.game);
        }
        self.frame = Frames::new(
            view,
            &self.shadow.game,
            &mut self.encoder,
            self.rounds,
            cfg,
            self.free,
            rng(self.key ^ self.steps as u64),
            self.furthest_cleared,
            &self.history,
            self.frame.strength,
        )?;
        fill_hidden(&mut self.frame, &self.real, cfg);
        Ok(())
    }
    fn potential(&self, state: &StateSummary) -> f32 {
        // Bounded to keep a one-run win/loss return dominant and prevent profitable loops.
        let progress = (state.chips / state.blind_chips.max(1.)).clamp(0., 1.) as f32;
        0.17 * (self.rounds as f32 / 24.).min(1.) + 0.025 * progress
    }
    pub fn step(&mut self, ix: usize, index: usize, cfg: &Config) -> Result<Outcome, String> {
        let _step_timer = crate::prof::scope(crate::prof::SLOT_STEP);
        let choice = &self.frame.options[ix];
        let action = choice.engine.clone();
        let setup = choice.before.clone();
        let free = choice.a.action_type.is_free();
        let meaningful = !free
            && self
                .frame
                .options
                .iter()
                .filter(|c| !c.a.action_type.is_free())
                .take(2)
                .count()
                >= 2;
        let prev = StateSummary::of(&self.real);
        let prev_phase = self.real.gs.phase;
        let before = self.potential(&prev);
        let timer = crate::prof::scope(crate::prof::REAL_STEP);
        // A candidate that carries joker drags (feeding the Dagger) sets them up first, on a
        // copy: only when every drag is accepted does the run take them. Otherwise the action
        // runs on the untouched order, which feeds nothing.
        let mut fed = false;
        if !setup.is_empty() {
            let mut staged = self.real.clone();
            if setup.iter().all(|step| staged.step(step).is_ok()) {
                self.real = staged;
                if cfg.tape {
                    self.tape.extend(setup.iter().map(Action::to_json));
                }
                for step in &setup {
                    if self.shadow.game.step(step).is_err() {
                        break;
                    }
                }
                fed = true;
            }
        }
        // The order kept until now serves the best play of the hand, and the policy may have
        // chosen another (a Flush that wakes The Tribe): its own best order is set, free, right
        // before it is played, on the real run and on the reconstruction alike.
        if cfg.options.auto_order && matches!(action, Action::PlayHand(_)) {
            let drags = crate::order::for_play(&self.shadow.game, &action);
            let moved = drag(&mut self.real, &drags);
            if cfg.tape {
                self.tape.extend(drags[..moved].iter().map(Action::to_json));
            }
            for step in &drags[..moved] {
                if self.shadow.game.step(step).is_err() {
                    break;
                }
            }
        }
        let result = self.real.step(&action);
        drop(timer);
        let err = result.err().map(|e| e.to_string());
        let applied = err.is_none();
        if applied && cfg.tape {
            self.tape.push(action.to_json());
        }
        let mut gone = vec![];
        if applied {
            let old: Vec<_> = self.shadow.game.playing_cards().copied().collect();
            // Shadow and true draws may differ. A refused shadow stays at its preceding state,
            // then the new view overwrites everything that was observed.
            let _timer = crate::prof::scope(crate::prof::SHADOW_STEP);
            if self.shadow.game.step(&action).is_ok() {
                let alive: HashSet<_> = self
                    .shadow
                    .game
                    .playing_cards()
                    .map(|c| c.sort_id)
                    .collect();
                gone.extend(old.into_iter().filter(|c| !alive.contains(&c.sort_id)));
            }
            self.steps += 1;
            // Drags before a blind selection feed the Dagger; drags before a play only order its cards.
            self.fed += u32::from(fed && matches!(action, Action::SelectBlind));
            self.free = if free { self.free.saturating_add(1) } else { 0 };
        }
        let curr = StateSummary::of(&self.real);
        self.max_ante = self.max_ante.max(curr.ante);
        let terminated = curr.won || curr.done;
        let truncated = !terminated && (!applied || self.steps >= cfg.max_steps);
        let mut progress_bonus = 0.;
        if (Transition {
            prev,
            curr,
            terminated,
            truncated,
        })
        .blind_beaten()
        {
            self.rounds += 1;
            progress_bonus = progression_bonus(
                &mut self.furthest_cleared,
                cleared_stage(prev.ante, prev.blind_on_deck),
                cfg.progress_reward_scale,
            );
        }
        // The true engine accepted this action. A reconstruction fault is a separate fault
        // boundary: the completed transition is counted and the batch can keep running.
        let reconstruction_error = if !terminated && applied {
            self.refresh(cfg, &gone, &action).err()
        } else {
            None
        };
        // The game itself can leave a run without any move (an Arcana pack whose dealt hand
        // Immolate destroyed cannot be skipped, and its Tarots need hand cards). Nothing is
        // offered, so the run is over. No blind beat it and it did not win: it ends as its
        // own kind of ending, "stuck", neither won nor lost. It is not a fault of the
        // reconstruction. There is no terminal reward, and training leaves this one step out
        // (it is no win and no loss): the steps before it are then credited with what the
        // critic expected of the run, no more and no less. A terminal reward of zero would
        // be something else: where every other run ends at -1 it would be the best ending
        // there is, and the policy would learn to look for it.
        let stuck = reconstruction_error.as_deref() == Some(crate::candidates::NO_CHOICES);
        let reconstruction_error = if stuck { None } else { reconstruction_error };
        let truncated = truncated || stuck;
        // Reservoir of this lane's own late blind selections, for practice restarts.
        if cfg.practice > 0.
            && applied
            && !terminated
            && reconstruction_error.is_none()
            && self.real.gs.phase == Phase::BlindSelect
            && prev.ante >= cfg.practice_min_ante
            && self.real.gs.round_resets.ante >= cfg.practice_min_ante
            && prev_phase != Phase::BlindSelect
        {
            self.saved_seen += 1;
            let item = Saved {
                game: self.real.clone(),
                rounds: self.rounds,
                max_ante: self.max_ante,
                furthest_cleared: self.furthest_cleared,
                history: self.history.clone(),
            };
            if self.saved.len() < SAVED_PER_LANE {
                self.saved.push(item);
            } else {
                let slot = (rng(self.key ^ self.saved_seen.wrapping_mul(0x5361)) % self.saved_seen) as usize;
                if slot < SAVED_PER_LANE {
                    self.saved[slot] = item;
                }
            }
        }
        let truncated = truncated || reconstruction_error.is_some();
        let mut out = Outcome {
            terminated,
            truncated,
            applied,
            meaningful: applied && meaningful,
            refused: !applied,
            rebuild_error: reconstruction_error.is_some(),
            ..Outcome::default()
        };
        let after = self.potential(&curr);
        out.reward = if terminated {
            (if curr.won { 1. } else { -1. }) - before
        } else if !applied || reconstruction_error.is_some() || stuck {
            0.
        } else {
            after - before
        };
        if applied && reconstruction_error.is_none() {
            out.reward += progress_bonus;
        }
        if terminated || truncated {
            let reason = if curr.won {
                "win"
            } else if curr.done {
                "loss"
            } else if stuck {
                "stuck"
            } else if !applied {
                "refused"
            } else if reconstruction_error.is_some() {
                "public_rebuild"
            } else {
                "step_limit"
            };
            out.episode = Some(
                json!({"env":index,"stake":self.real.gs.stake,"deck":self.real.gs.back.key(),"won":curr.won,
                "ante":curr.ante as u32,"max_ante":self.max_ante as u32,
                "furthest_cleared":self.furthest_cleared,"progress_reward_scale":cfg.progress_reward_scale,
                "rounds":self.rounds,"steps":self.steps,"reason":reason,"error":err.or(reconstruction_error),
                "practice":self.practice,"replay":self.replayed.is_some(),"start_stage":self.start_stage,"dagger_fed":self.fed,"stuck":stuck}),
            );
            if cfg.tape {
                if let Some(Value::Object(report)) = out.episode.as_mut() {
                    report.insert("tape".into(), Value::Array(std::mem::take(&mut self.tape)));
                    report.insert("seed".into(), json!(self.run.as_ref().map(|r| r.0.clone())));
                }
            }
            if self.real.gs.smods_s08 {
                if let Some(Value::Object(report)) = out.episode.as_mut() {
                    report.insert("smods_s08".into(), json!(true));
                }
            }
            if cfg.replay > 0. {
                let admit = !self.practice && reason == "loss" && curr.ante < 8.;
                note_outcome(&mut self.lost, self.replayed, curr.won, admit, self.run.as_ref(), cfg.replay_wins);
            }
            let new = self.restart(self.sequence + 1, cfg)?;
            let old = std::mem::replace(self, new);
            if reason == "step_limit" {
                out.extra_preview = old.frame.preview;
                out.extra_overflow = old.frame.b.overflow;
                out.final_frame = Some(old.frame);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod progress_tests {
    use super::*;
    #[test]
    fn stage_uses_pre_clear_ante_and_handles_ante_zero() {
        assert_eq!(cleared_stage(1., Some(BlindSlot::Small)), 1);
        assert_eq!(cleared_stage(1., Some(BlindSlot::Boss)), 3);
        assert_eq!(cleared_stage(8., Some(BlindSlot::Boss)), 24);
        assert_eq!(cleared_stage(0., Some(BlindSlot::Boss)), 0);
        assert_eq!(cleared_stage(100., Some(BlindSlot::Boss)), 24);
    }
    #[test]
    fn repeated_lower_stages_cannot_farm_curriculum_reward() {
        let mut highest = 0;
        let total: f32 = [1, 3, 6, 3, 4, 5, 6, 8, 12, 10, 24, 24]
            .into_iter().map(|s| progression_bonus(&mut highest, s, 0.5)).sum();
        assert!((total - 0.5).abs() < 1e-6);
        assert_eq!(highest, 24);
        assert_eq!(progression_bonus(&mut highest, 24, 0.5), 0.);
    }
    #[test]
    fn sparse_control_still_tracks_observable_history_without_reward() {
        let mut highest = 0;
        assert_eq!(progression_bonus(&mut highest, 9, 0.), 0.);
        assert_eq!(highest, 9);
    }
}

#[cfg(test)]
mod order_tests {
    use super::*;
    use jackdaw_core::debug::SetField;
    use jackdaw_env::action::ActionType;

    /// The main line's native options, with the automatic joker order on or off.
    fn test_config(auto_order: bool) -> Config {
        Config {
            stakes: vec![1],
            decks: vec!["b_red".into()],
            k: 64,
            budget: 16,
            max_steps: 1500,
            progress_reward_scale: 0.5,
            options: Options {
                free_moves: false,
                exhaustive: true,
                lookahead: 2,
                discard_samples: 0,
                must_use: false,
                auto_order,
                order_choices: false,
                sell_what_if_shop_only: false,
                sell_what_if_boss_only: false,
                card_order: false,
                no_sales_between_rounds: false,
                money: false,
                special_witnesses: false,
                exact_top: 0,
                intended_discards: false,
            },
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
        }
    }

    fn test_config_with_choices() -> Config {
        let mut cfg = test_config(true);
        cfg.options.order_choices = true;
        cfg
    }

    /// A lane at its first blind selection holding these jokers, its frame built for them.
    fn at_blind_select_slot(cfg: &Config, jokers: &[&str]) -> Slot {
        let mut slot = Slot::new(1, 0, cfg, Some(("ORDER3", 1, "b_red")), None).unwrap();
        for key in jokers {
            slot.real.debug_add(&AddSpec::new(AddKey::parse(key).unwrap())).unwrap();
        }
        slot.refresh(cfg, &[], &Action::SelectBlind).unwrap();
        assert_eq!(slot.real.gs.phase, Phase::BlindSelect);
        slot
    }

    /// The offered blind selections: the plain one first, then one per joker to feed.
    fn select_blinds(slot: &Slot) -> Vec<&Choice> {
        slot.frame.options.iter().filter(|c| c.a.action_type == ActionType::SelectBlind).collect()
    }

    #[test]
    fn a_dagger_at_blind_select_offers_one_variant_per_victim() {
        let plain = at_blind_select_slot(&test_config(true), &["j_ceremonial", "j_joker", "j_cavendish"]);
        assert_eq!(select_blinds(&plain).len(), 1);
        let offered = at_blind_select_slot(&test_config_with_choices(), &["j_ceremonial", "j_joker", "j_cavendish"]);
        let selects = select_blinds(&offered);
        assert_eq!(selects.len(), 3);
        assert!(selects[0].before.is_empty() && selects[0].row[1] < 0.);
        for variant in &selects[1..] {
            assert_eq!(variant.engine, Action::SelectBlind);
            assert!(!variant.before.is_empty());
            assert!(variant.row[1] >= 0.);
            assert_eq!(variant.row[40], 1.); // a consequence was measured
        }
        assert_ne!(selects[1].row[1], selects[2].row[1]);
    }

    #[test]
    fn no_variants_without_a_dagger_or_with_the_switch_off() {
        let cfg = test_config_with_choices();
        assert_eq!(select_blinds(&at_blind_select_slot(&cfg, &["j_joker", "j_cavendish"])).len(), 1);
        let off = test_config(true);
        assert_eq!(select_blinds(&at_blind_select_slot(&off, &["j_ceremonial", "j_joker"])).len(), 1);
    }

    #[test]
    fn the_consequence_of_feeding_is_measured_on_the_fed_build() {
        // Without its Burglar the lane has fewer hands and a stronger Dagger: the variant's
        // coverage with all hands is its own number, not a copy of the lane's baseline.
        let cfg = test_config_with_choices();
        let slot = at_blind_select_slot(&cfg, &["j_ceremonial", "j_burglar"]);
        let selects = select_blinds(&slot);
        assert_eq!(selects.len(), 2);
        assert_eq!(selects[1].row[40], 1.);
        assert_ne!(selects[1].row[43], slot.frame.strength[3]);
        // The numbers of the row are those of the build after the drags and the selection,
        // and they are not those of selecting the blind as the jokers stand.
        let measure = |before: &[Action]| {
            let salt = rng(slot.key ^ slot.steps as u64);
            let mut memo = crate::lookahead::Memo::default();
            crate::lookahead::what_if(&slot.shadow.game, before, &Action::SelectBlind, cfg.options.lookahead, salt, false, true, &mut memo).unwrap()
        };
        let (fed, unfed) = (measure(&selects[1].before), measure(&[]));
        assert!(!selects[1].before.is_empty());
        assert_eq!((selects[1].row[42], selects[1].row[43], selects[1].row[44]), (fed.cover_one / 4., fed.cover_all / 4., fed.clear));
        assert_ne!((fed.log_score, fed.cover_all), (unfed.log_score, unfed.cover_all), "feeding the Burglar changes nothing: no test");
    }

    /// The blind selection that feeds the joker with this key.
    fn variant_for(slot: &Slot, key: &str) -> usize {
        let jokers = slot.shadow.game.gs.areas.jokers();
        let place = jokers.iter().position(|c| c.center.get().key == key).unwrap();
        let nth = crate::order::victims(&slot.shadow.game).iter().position(|v| *v == place).unwrap();
        let plain = slot.frame.options.iter().position(|c| c.a.action_type == ActionType::SelectBlind).unwrap();
        assert!(!slot.frame.options[plain + 1 + nth].before.is_empty());
        plain + 1 + nth
    }

    #[test]
    fn choosing_a_variant_feeds_that_joker_and_only_that_one() {
        let cfg = test_config_with_choices();
        let mut slot = at_blind_select_slot(&cfg, &["j_ceremonial", "j_joker", "j_cavendish"]);
        let ix = variant_for(&slot, "j_cavendish");
        let out = slot.step(ix, 0, &cfg).unwrap();
        assert!(out.applied);
        assert_eq!(joker_keys(&slot.real), ["j_joker", "j_ceremonial"]);
        let dagger = slot.real.gs.areas.jokers().iter().find(|c| c.center.get().key == "j_ceremonial").unwrap();
        assert!(dagger.ability.mult > 0.);
        assert_eq!(slot.fed, 1);
    }

    #[test]
    fn the_plain_select_blind_still_feeds_nothing() {
        let cfg = test_config_with_choices();
        let mut slot = at_blind_select_slot(&cfg, &["j_ceremonial", "j_joker", "j_cavendish"]);
        take(&mut slot, ActionType::SelectBlind, &cfg);
        assert_eq!(slot.real.gs.areas.jokers().len(), 3);
        assert_eq!(slot.fed, 0);
    }

    #[test]
    fn a_refused_drag_turns_the_variant_into_the_plain_action() {
        let cfg = test_config_with_choices();
        let mut slot = at_blind_select_slot(&cfg, &["j_ceremonial", "j_joker", "j_cavendish"]);
        let ix = variant_for(&slot, "j_cavendish");
        slot.frame.options[ix].before.push(Action::SwapJokersLeft(9));
        slot.step(ix, 0, &cfg).unwrap();
        assert_eq!(slot.real.gs.areas.jokers().len(), 3);
        assert_eq!(slot.fed, 0);
    }

    #[test]
    fn starting_jokers_are_dealt_and_arranged() {
        let mut cfg = test_config_with_choices();
        cfg.start_jokers = vec!["j_ceremonial".into(), "j_joker".into()];
        let slot = Slot::new(1, 0, &cfg, Some(("ORDER4", 1, "b_red")), None).unwrap();
        assert_eq!(joker_keys(&slot.real), ["j_joker", "j_ceremonial"]);
        assert_eq!(select_blinds(&slot).len(), 2);
    }

    /// Take the first offered action of this type.
    fn take(slot: &mut Slot, kind: ActionType, cfg: &Config) {
        let ix = slot
            .frame
            .options
            .iter()
            .position(|c| c.a.action_type == kind)
            .unwrap_or_else(|| panic!("{kind:?} is not offered"));
        let out = slot.step(ix, 0, cfg).unwrap();
        assert!(out.applied && !out.rebuild_error);
    }

    fn joker_keys(g: &Game) -> Vec<&'static str> {
        g.gs.areas.jokers().iter().map(|c| c.center.get().key).collect()
    }

    /// Reach a shop, receive a Dagger and a plain joker, leave for the blind selection and
    /// select the blind: no joker is lost, because nothing chose to feed the Dagger.
    #[test]
    fn the_dagger_destroys_nothing_unless_chosen() {
        let cfg = test_config(true);
        let mut slot = Slot::new(1, 0, &cfg, Some(("ORDER2", 1, "b_red")), None).unwrap();
        take(&mut slot, ActionType::SelectBlind, &cfg);
        slot.real.debug_set(SetField::Chips(1e9));
        take(&mut slot, ActionType::PlayHand, &cfg);
        take(&mut slot, ActionType::CashOut, &cfg);
        for key in ["j_ceremonial", "j_joker"] {
            slot.real.debug_add(&AddSpec::new(AddKey::parse(key).unwrap())).unwrap();
        }
        take(&mut slot, ActionType::NextRound, &cfg);
        assert_eq!(joker_keys(&slot.real), ["j_joker", "j_ceremonial"]);
        take(&mut slot, ActionType::SelectBlind, &cfg);
        assert_eq!(slot.real.gs.areas.jokers().len(), 2);
    }

    /// Right before a hand is played its jokers are put in the best order for that play:
    /// here the order was spoiled after the frame was built, and the drag back goes on the
    /// tape in front of the play. When the order is already right nothing is added.
    #[test]
    fn the_chosen_play_is_scored_in_its_own_best_order() {
        let mut cfg = test_config(true);
        cfg.tape = true;
        let lane = |spoil: bool| {
            let mut slot = Slot::new(1, 0, &cfg, Some(("ORDER2", 1, "b_red")), None).unwrap();
            take(&mut slot, ActionType::SelectBlind, &cfg);
            for key in ["j_joker", "j_cavendish"] {
                slot.real.debug_add(&AddSpec::new(AddKey::parse(key).unwrap())).unwrap();
            }
            slot.refresh(&cfg, &[], &Action::SelectBlind).unwrap();
            assert_eq!(joker_keys(&slot.real), ["j_joker", "j_cavendish"]);
            if spoil {
                slot.real.step(&Action::SwapJokersLeft(1)).unwrap();
                slot.shadow.game.step(&Action::SwapJokersLeft(1)).unwrap();
            }
            let start = slot.tape.len();
            take(&mut slot, ActionType::PlayHand, &cfg);
            slot.tape[start..].to_vec()
        };
        let spoiled = lane(true);
        assert_eq!(spoiled[0], Action::SwapJokersLeft(1).to_json());
        assert_eq!(spoiled[1][0], "PlayHand");
        assert_eq!(lane(false)[0][0], "PlayHand");
    }

    /// A drag the engine refuses ends the sequence: what came before stays, the rest is not
    /// tried, and the run is intact.
    #[test]
    fn a_refused_drag_stops_the_rest() {
        let mut g = Game::new_run(&RunSpec {
            back: jackdaw_data::center_by_key("b_red").unwrap(),
            stake: 1,
            seed: "ORDER2".into(),
            challenge: None,
        })
        .unwrap();
        g.step(&Action::SelectBlind).unwrap();
        for key in ["j_cavendish", "j_joker", "j_jolly"] {
            g.debug_add(&AddSpec::new(AddKey::parse(key).unwrap())).unwrap();
        }
        let drags = [Action::SwapJokersLeft(1), Action::SwapJokersLeft(9), Action::SwapJokersLeft(2)];
        assert!(drag(&mut g, &drags) > 0);
        assert_eq!(joker_keys(&g), ["j_joker", "j_cavendish", "j_jolly"]);
    }
}

#[cfg(test)]
mod sell_what_if_tests {
    use super::*;
    use jackdaw_core::debug::SetField;
    use jackdaw_env::action::ActionType;

    /// The main line's native options, with the sale consequences everywhere or shop only.
    fn test_config(shop_only: bool) -> Config {
        Config {
            stakes: vec![1],
            decks: vec!["b_red".into()],
            k: 64,
            budget: 16,
            max_steps: 1500,
            progress_reward_scale: 0.5,
            options: Options {
                free_moves: false,
                exhaustive: true,
                lookahead: 2,
                sell_what_if_shop_only: shop_only,
                ..Options::default()
            },
            practice: 0.,
            practice_min_ante: 5.,
            replay: 0.,
            replay_wins: 3,
            special_start: 0.,
            special_start_pool: vec![],
            tape: false,
            smods_s08: false,
            start_jokers: vec!["j_joker".into(), "j_cavendish".into()],
            banned_jokers: vec![],
            hidden_draws: 0,
            hidden_blind: false,
        }
    }

    fn take(slot: &mut Slot, kind: ActionType, cfg: &Config) {
        let ix = slot.frame.options.iter().position(|c| c.a.action_type == kind).unwrap();
        assert!(slot.step(ix, 0, cfg).unwrap().applied);
    }

    /// Phase by phase from the first blind selection to the shop: for each offered sale of a
    /// joker, whether its consequence columns were filled.
    fn measured_sales(cfg: &Config) -> Vec<(Phase, Vec<bool>)> {
        let mut slot = Slot::new(1, 0, cfg, Some(("SELLWHATIF", 1, "b_red")), None).unwrap();
        let mut seen = vec![];
        for next in [ActionType::SelectBlind, ActionType::PlayHand, ActionType::CashOut, ActionType::NextRound] {
            let sales = slot.frame.options.iter().filter(|c| c.a.action_type == ActionType::SellJoker);
            seen.push((slot.real.gs.phase, sales.map(|c| c.row[40] == 1.).collect()));
            if next == ActionType::PlayHand {
                slot.real.debug_set(SetField::Chips(1e9));
            }
            take(&mut slot, next, cfg);
        }
        seen
    }

    #[test]
    fn by_default_every_offered_sale_is_measured_in_every_phase() {
        let seen = measured_sales(&test_config(false));
        let phases: Vec<Phase> = seen.iter().map(|s| s.0).collect();
        assert_eq!(phases, [Phase::BlindSelect, Phase::SelectingHand, Phase::RoundEval, Phase::Shop]);
        for (phase, sales) in seen {
            assert_eq!(sales, [true, true], "{phase:?}");
        }
    }

    #[test]
    fn with_the_switch_a_sale_is_measured_only_in_the_shop() {
        for (phase, sales) in measured_sales(&test_config(true)) {
            // The two sales stay on offer everywhere; only their consequence is left out.
            assert_eq!(sales, [phase == Phase::Shop; 2], "{phase:?}");
        }
    }

    /// The joker sales offered at a hand decision of this boss blind, by the joker's key, with
    /// whether each was measured. The run holds Luchador and a plain Joker.
    fn sales_at(boss: Option<&str>, boss_only: bool) -> Vec<(&'static str, bool)> {
        let mut cfg = test_config(false);
        cfg.options.sell_what_if_boss_only = boss_only;
        cfg.start_jokers = vec!["j_luchador".into(), "j_joker".into()];
        let mut slot = Slot::new(1, 0, &cfg, Some(("SELLBOSS", 1, "b_red")), None).unwrap();
        if let Some(boss) = boss {
            slot.real.debug_force_boss(jackdaw_data::blind_by_key(boss).unwrap());
            slot.refresh(&cfg, &[], &Action::SelectBlind).unwrap();
        }
        take(&mut slot, ActionType::SelectBlind, &cfg);
        assert_eq!(slot.real.gs.phase, Phase::SelectingHand);
        assert_eq!(slot.real.gs.blind.as_ref().map(|b| b.boss), Some(boss.is_some()));
        let jokers = slot.shadow.game.gs.areas.jokers();
        slot.frame
            .options
            .iter()
            .filter(|c| c.a.action_type == ActionType::SellJoker)
            .map(|c| (jokers.get(c.a.entity_target.unwrap() as usize).unwrap().center.get().key, c.row[40] == 1.))
            .collect()
    }

    fn measured(sales: &[(&'static str, bool)], key: &str) -> bool {
        sales.iter().find(|(k, _)| *k == key).unwrap_or_else(|| panic!("the sale of {key} is not offered")).1
    }

    /// Selling Luchador ends the rule of a boss blind, and under Verdant Leaf the sale of any
    /// joker does. With the switch these are the sales that are still measured at a hand
    /// decision; an ordinary sale stays on offer without its numbers.
    #[test]
    fn with_the_boss_switch_a_sale_at_a_hand_decision_is_measured_when_it_lifts_the_boss() {
        // The Hook is an ordinary boss: only Luchador lifts it.
        let hook = sales_at(Some("bl_hook"), true);
        assert_eq!((measured(&hook, "j_luchador"), measured(&hook, "j_joker")), (true, false));
        // Verdant Leaf debuffs every card until a joker is sold: any sale lifts it.
        let leaf = sales_at(Some("bl_final_leaf"), true);
        assert_eq!((measured(&leaf, "j_luchador"), measured(&leaf, "j_joker")), (true, true));
        // No boss in play: nothing to lift.
        let small = sales_at(None, true);
        assert_eq!((measured(&small, "j_luchador"), measured(&small, "j_joker")), (false, false));
        // Without the switch every sale is measured, as before.
        let before = sales_at(Some("bl_hook"), false);
        assert_eq!((measured(&before, "j_luchador"), measured(&before, "j_joker")), (true, true));
    }

    /// The boss switch is about hand decisions only: in the shop, and wherever else a sale
    /// is offered, every sale is measured as before.
    #[test]
    fn the_boss_switch_changes_hand_decisions_only() {
        let mut cfg = test_config(false);
        cfg.options.sell_what_if_boss_only = true;
        for (phase, sales) in measured_sales(&cfg) {
            assert_eq!(sales, [phase != Phase::SelectingHand; 2], "{phase:?}");
        }
    }

    #[test]
    fn the_switch_leaves_other_consequences_alone() {
        // A blind that can be skipped keeps its measured consequence.
        let cfg = test_config(true);
        let slot = Slot::new(1, 0, &cfg, Some(("SELLWHATIF", 1, "b_red")), None).unwrap();
        let skip = slot.frame.options.iter().find(|c| c.a.action_type == ActionType::SkipBlind).unwrap();
        assert_eq!(skip.row[40], 1.);
    }
}

#[cfg(test)]
mod sales_between_rounds_tests {
    use super::*;
    use jackdaw_core::debug::SetField;
    use jackdaw_env::action::ActionType;

    fn test_config(no_sales_between_rounds: bool) -> Config {
        Config {
            stakes: vec![1],
            decks: vec!["b_red".into()],
            k: 64,
            budget: 16,
            max_steps: 1500,
            progress_reward_scale: 0.5,
            options: Options {
                free_moves: false,
                exhaustive: true,
                lookahead: 2,
                no_sales_between_rounds,
                money: false,
                special_witnesses: false,
                exact_top: 0,
                intended_discards: false,
                ..Options::default()
            },
            practice: 0.,
            practice_min_ante: 5.,
            replay: 0.,
            replay_wins: 3,
            special_start: 0.,
            special_start_pool: vec![],
            tape: false,
            smods_s08: false,
            start_jokers: vec!["j_joker".into(), "j_cavendish".into()],
            banned_jokers: vec![],
            hidden_draws: 0,
            hidden_blind: false,
        }
    }

    /// Joker sales on offer, phase by phase, from the first blind selection to the second.
    fn offered_sales(cfg: &Config) -> Vec<(Phase, usize)> {
        let mut slot = Slot::new(1, 0, cfg, Some(("SELLWHATIF", 1, "b_red")), None).unwrap();
        let mut seen = vec![];
        let route = [
            Some(ActionType::SelectBlind),
            Some(ActionType::PlayHand),
            Some(ActionType::CashOut),
            Some(ActionType::NextRound),
            None,
        ];
        for next in route {
            let sales = slot.frame.options.iter().filter(|c| c.a.action_type == ActionType::SellJoker).count();
            seen.push((slot.real.gs.phase, sales));
            let Some(next) = next else { break };
            if next == ActionType::PlayHand {
                slot.real.debug_set(SetField::Chips(1e9));
            }
            let ix = slot.frame.options.iter().position(|c| c.a.action_type == next).unwrap();
            assert!(slot.step(ix, 0, cfg).unwrap().applied);
        }
        seen
    }

    #[test]
    fn by_default_both_jokers_can_be_sold_in_every_phase() {
        let seen = offered_sales(&test_config(false));
        let expected = [Phase::BlindSelect, Phase::SelectingHand, Phase::RoundEval, Phase::Shop, Phase::BlindSelect];
        assert_eq!(seen.iter().map(|s| s.0).collect::<Vec<_>>(), expected);
        assert!(seen.iter().all(|s| s.1 == 2), "{seen:?}");
    }

    #[test]
    fn with_the_switch_no_sale_is_offered_at_round_end_or_blind_selection() {
        for (phase, sales) in offered_sales(&test_config(true)) {
            let between = matches!(phase, Phase::RoundEval | Phase::BlindSelect);
            assert_eq!(sales, if between { 0 } else { 2 }, "{phase:?}");
        }
    }

    #[test]
    fn the_switch_never_leaves_a_state_without_its_other_actions() {
        let cfg = test_config(true);
        let slot = Slot::new(1, 0, &cfg, Some(("SELLWHATIF", 1, "b_red")), None).unwrap();
        let kinds: Vec<ActionType> = slot.frame.options.iter().map(|c| c.a.action_type).collect();
        assert!(kinds.contains(&ActionType::SelectBlind) && kinds.contains(&ActionType::SkipBlind));
    }
}

/// The design's legality test (independent review of 2026-11-26, which wrote these): what a
/// player cannot see must not reach the joker order, the feeding choices or the frame.
#[cfg(test)]
mod money_tests {
    use super::*;
    use crate::features::MONEY_SCALE;
    use jackdaw_core::area::AreaId;
    use jackdaw_core::debug::SetField;
    use jackdaw_core::rng::RollBound;
    use jackdaw_env::action::ActionType;

    /// The main line's native options, with the money columns on or off.
    fn config(money: bool) -> Config {
        Config {
            stakes: vec![1],
            decks: vec!["b_red".into()],
            k: 64,
            budget: 16,
            max_steps: 1500,
            progress_reward_scale: 0.5,
            options: Options {
                free_moves: false,
                exhaustive: true,
                lookahead: 2,
                discard_samples: 0,
                must_use: false,
                auto_order: true,
                order_choices: false,
                sell_what_if_shop_only: false,
                sell_what_if_boss_only: false,
                card_order: false,
                no_sales_between_rounds: true,
                money,
                special_witnesses: false,
                exact_top: 0,
                intended_discards: false,
            },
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
        }
    }

    fn take(slot: &mut Slot, kind: ActionType, cfg: &Config) {
        let ix = slot.frame.options.iter().position(|c| c.a.action_type == kind).unwrap_or_else(|| panic!("{kind:?} is not offered"));
        let out = slot.step(ix, 0, cfg).unwrap();
        assert!(out.applied && !out.rebuild_error);
    }

    /// The first hand of a run that holds these jokers.
    fn at_hand(cfg: &Config, seed: &str, jokers: &[&str]) -> Slot {
        let mut slot = Slot::new(1, 0, cfg, Some((seed, 1, "b_red")), None).unwrap();
        take(&mut slot, ActionType::SelectBlind, cfg);
        for key in jokers {
            slot.real.debug_add(&AddSpec::new(AddKey::parse(key).unwrap())).unwrap();
        }
        slot.refresh(cfg, &[], &Action::SelectBlind).unwrap();
        slot
    }

    /// The first shop of a run, holding this much money, these jokers and consumables, and
    /// with these vouchers on offer.
    fn at_shop(cfg: &Config, seed: &str, dollars: f64, cards: &[&str]) -> Slot {
        let mut slot = Slot::new(1, 0, cfg, Some((seed, 1, "b_red")), None).unwrap();
        take(&mut slot, ActionType::SelectBlind, cfg);
        slot.real.debug_set(SetField::Chips(1e9));
        take(&mut slot, ActionType::PlayHand, cfg);
        take(&mut slot, ActionType::CashOut, cfg);
        for key in cards {
            slot.real.debug_add(&AddSpec::new(AddKey::parse(key).unwrap())).unwrap();
        }
        slot.real.debug_set(SetField::Money(dollars));
        slot.refresh(cfg, &[], &Action::CashOut).unwrap();
        assert_eq!(slot.real.gs.phase, Phase::Shop);
        slot
    }

    /// What the engine pays for this play on the public reconstruction, at a roll endpoint.
    fn paid(slot: &Slot, play: &Action, bound: RollBound) -> (f64, jackdaw_core::hand_eval::HandType) {
        let mut trial = slot.shadow.game.clone();
        trial.set_roll_bound(Some(bound));
        trial.step_in_place(play).unwrap();
        let score = trial.gs.sim.last_score.unwrap();
        (score.dollars, score.hand_type)
    }

    /// To Do List pays $4 when the played hand is the one it names: the play rows show it,
    /// and only those plays show money.
    #[test]
    fn a_play_shows_the_money_it_pays() {
        let cfg = config(true);
        let (mut paying, mut silent) = (0, 0);
        for seed in 0..12 {
            let slot = at_hand(&cfg, &format!("MONEY{seed}"), &["j_todo_list"]);
            let wanted = slot.shadow.game.gs.areas.jokers().get(0).unwrap().ability.to_do_poker_hand.unwrap();
            for c in slot.frame.options.iter().filter(|c| c.a.action_type == ActionType::PlayHand && c.row[7] != 0.) {
                let (dollars, hand) = paid(&slot, &c.engine, RollBound::Low);
                assert_eq!(dollars, if hand == wanted { 4. } else { 0. }, "seed {seed}: the engine pays {dollars} for {hand:?}, the list names {wanted:?}");
                assert_eq!(c.row[48], (dollars / MONEY_SCALE) as f32, "seed {seed}: {hand:?}");
                assert_eq!(c.row[49], c.row[48]);
                paying += usize::from(dollars > 0.);
                silent += usize::from(dollars == 0.);
            }
        }
        assert!(paying >= 10 && silent >= 100, "{paying} plays that pay, {silent} that do not");
    }

    /// Business Card pays $2 for a scored face card with one chance in two: nothing at the
    /// low endpoint, all of it at the high one. The roll itself is never shown.
    #[test]
    fn money_that_depends_on_a_roll_shows_as_two_endpoints() {
        let cfg = config(true);
        let mut rolled = 0;
        for seed in 0..12 {
            let slot = at_hand(&cfg, &format!("ROLL{seed}"), &["j_business"]);
            for c in slot.frame.options.iter().filter(|c| c.a.action_type == ActionType::PlayHand && c.row[7] != 0.) {
                let (low, _) = paid(&slot, &c.engine, RollBound::Low);
                let (high, _) = paid(&slot, &c.engine, RollBound::High);
                assert_eq!((c.row[48], c.row[49]), ((low / MONEY_SCALE) as f32, (high / MONEY_SCALE) as f32));
                assert_eq!(low, 0., "seed {seed}: a roll paid at the low endpoint");
                rolled += usize::from(high >= 2.);
            }
        }
        assert!(rolled >= 30, "only {rolled} plays score a face card");
    }

    fn income_shown(slot: &Slot, kind: ActionType, key: &str, area: AreaId) -> (f32, f32) {
        let at = slot.shadow.game.gs.areas.get(area).iter().position(|c| c.center.get().key == key).unwrap_or_else(|| panic!("{key} is not there"));
        let row = slot
            .frame
            .options
            .iter()
            .find(|c| c.a.action_type == kind && c.a.entity_target == Some(at as u32))
            .unwrap_or_else(|| panic!("{kind:?} of {key} is not offered"))
            .row;
        (row[50], row[51])
    }

    /// With $104 the interest stays at its cap whatever is bought or sold here, so the change
    /// of the next round's income is the card's own: selling a Golden Joker loses its $4,
    /// Seed Money raises the interest cap from $5 to $10.
    #[test]
    fn a_run_level_action_shows_the_change_of_the_next_rounds_income() {
        let cfg = config(true);
        let slot = at_shop(&cfg, "INCOME1", 104., &["j_golden", "v_seed_money"]);
        assert_eq!(income_shown(&slot, ActionType::SellJoker, "j_golden", AreaId::Jokers), (-0.4, 1.));
        assert_eq!(income_shown(&slot, ActionType::RedeemVoucher, "v_seed_money", AreaId::ShopVouchers), (0.5, 1.));
    }

    /// The Hermit doubles the money (up to $20): from $10 the interest of the next round goes
    /// from $2 to $4. And money spent is interest lost: nothing hides that.
    #[test]
    fn interest_gained_and_lost_shows() {
        let cfg = config(true);
        let slot = at_shop(&cfg, "INCOME2", 10., &["c_hermit", "v_seed_money"]);
        assert_eq!(income_shown(&slot, ActionType::UseConsumable, "c_hermit", AreaId::Consumables), (0.2, 1.));
        // Seed Money costs $10: the $2 of interest are gone, and its higher cap pays nothing yet.
        assert_eq!(income_shown(&slot, ActionType::RedeemVoucher, "v_seed_money", AreaId::ShopVouchers), (-0.2, 1.));
    }

    /// Without the option the four columns stay empty, in a hand and in a shop.
    #[test]
    fn without_the_option_the_money_columns_are_empty() {
        let cfg = config(false);
        let hand = at_hand(&cfg, "MONEY0", &["j_todo_list", "j_business"]);
        let shop = at_shop(&cfg, "INCOME1", 104., &["j_golden", "v_seed_money"]);
        for slot in [&hand, &shop] {
            assert!(slot.frame.options.iter().all(|c| c.row[48..52].iter().all(|x| *x == 0.)));
        }
    }
}

#[cfg(test)]
mod card_order_tests {
    use super::*;
    use jackdaw_core::area::AreaId;
    use jackdaw_env::action::ActionType;

    fn config(card_order: bool) -> Config {
        Config {
            stakes: vec![1],
            decks: vec!["b_red".into()],
            k: 64,
            budget: 16,
            max_steps: 1500,
            progress_reward_scale: 0.5,
            options: Options {
                free_moves: false,
                exhaustive: true,
                lookahead: 2,
                auto_order: true,
                no_sales_between_rounds: true,
                card_order,
                ..Options::default()
            },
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
        }
    }

    /// The first hand of a run, with a pair of fives put into it: a Glass Card (x2) and a
    /// Mult Card (+4). Returns the lane and the hand places of the two, ascending.
    fn pair_of_fives(cfg: &Config, seed: &str) -> (Slot, Vec<usize>) {
        let mut slot = Slot::new(1, 0, cfg, Some((seed, 1, "b_red")), None).unwrap();
        let ix = slot.frame.options.iter().position(|c| c.a.action_type == ActionType::SelectBlind).unwrap();
        assert!(slot.step(ix, 0, cfg).unwrap().applied);
        let mut ids = vec![];
        for (key, enhancement) in [("S_5", "m_glass"), ("H_5", "m_mult")] {
            let mut spec = AddSpec::new(AddKey::parse(key).unwrap());
            spec.enhancement = Some(jackdaw_data::center_by_key(enhancement).unwrap());
            ids.push(slot.real.debug_add(&spec).unwrap());
        }
        slot.refresh(cfg, &[], &Action::SelectBlind).unwrap();
        let hand = slot.real.gs.areas.get(AreaId::Hand);
        let mut places: Vec<usize> = ids.iter().map(|id| hand.iter().position(|c| c.sort_id == *id).unwrap()).collect();
        places.sort_unstable();
        (slot, places)
    }

    fn the_pair<'a>(slot: &'a Slot, places: &[usize]) -> (usize, &'a Choice) {
        slot.frame
            .options
            .iter()
            .enumerate()
            .find(|(_, c)| matches!(&c.engine, Action::PlayHand(cards) if cards == places))
            .expect("the pair of fives is not on offer")
    }

    /// Without the option no play carries drags, and the pair shows the score of the order
    /// its cards lie in. With it, the pair shows the better order's score and carries the
    /// drags; every other number of the row is the same.
    #[test]
    fn a_play_shows_the_score_of_its_best_order() {
        let mut seen = 0;
        for seed in 0..6 {
            let name = format!("ORDERED{seed}");
            let (off, places) = pair_of_fives(&config(false), &name);
            let (on, same_places) = pair_of_fives(&config(true), &name);
            assert_eq!(places, same_places);
            assert!(off.frame.options.iter().all(|c| c.before.is_empty()));
            let (plain, ordered) = (the_pair(&off, &places).1, the_pair(&on, &places).1);
            let glass_first = off.real.gs.areas.get(AreaId::Hand).get(places[0]).unwrap().center.get().key == "m_glass";
            if !glass_first {
                // The Mult Card already lies in front: nothing to do.
                assert!(ordered.before.is_empty() && ordered.row == plain.row, "seed {seed}");
                continue;
            }
            assert!(!ordered.before.is_empty(), "seed {seed}: the Glass Card lies in front and nothing is dragged");
            assert!(ordered.row[8] > plain.row[8] && ordered.row[9] > plain.row[9], "seed {seed}: {} against {}", ordered.row[8], plain.row[8]);
            // The same cards are named, and the same engine action plays them.
            assert_eq!(ordered.row[..7], plain.row[..7]);
            assert_eq!(ordered.engine, plain.engine);
            // A play is not a run-level action: its drags bring no what-if with them.
            assert_eq!(ordered.row[40], 0.);
            seen += 1;
        }
        assert!(seen >= 2, "the Glass Card lay in front in only {seen} of 6 hands");
    }

    /// Choosing the play drags the cards and plays them: the real run scores what the row
    /// showed, the cards that were not played keep their order, and nothing is counted as a
    /// meal of the Dagger.
    #[test]
    fn choosing_the_play_drags_the_cards_and_scores_what_was_shown() {
        let cfg = config(true);
        let mut played = 0;
        for seed in 0..6 {
            let (mut slot, places) = pair_of_fives(&cfg, &format!("ORDERED{seed}"));
            let (ix, choice) = the_pair(&slot, &places);
            if choice.before.is_empty() {
                continue;
            }
            let shown = (choice.row[8], choice.row[9]);
            let kept: Vec<u32> = slot.real.gs.areas.get(AreaId::Hand).iter().enumerate().filter(|(i, _)| !places.contains(i)).map(|(_, c)| c.sort_id).collect();
            let out = slot.step(ix, 0, &cfg).unwrap();
            assert!(out.applied && !out.rebuild_error, "seed {seed}");
            let scored = slot.real.gs.sim.last_score.expect("no hand was scored").total;
            let log = (1. + scored).ln() as f32;
            assert!((shown.0 - 1e-3..=shown.1 + 1e-3).contains(&log), "seed {seed}: scored {scored} (ln {log}), the row showed {shown:?}");
            assert_eq!(slot.fed, 0);
            // The cards that stayed in the hand are still there in the same order (new cards were drawn behind or between them by the sort).
            let now: Vec<u32> = slot.real.gs.areas.get(AreaId::Hand).iter().map(|c| c.sort_id).filter(|id| kept.contains(id)).collect();
            assert_eq!(now.len(), kept.len(), "seed {seed}: a card that was not played is gone");
            played += 1;
        }
        assert!(played >= 2, "only {played} ordered plays were chosen");
    }
}

#[cfg(test)]
mod stuck_tests {
    use super::*;
    use jackdaw_core::area::AreaId;
    use jackdaw_core::card::Facing;
    use jackdaw_core::debug::SetField;
    use jackdaw_env::action::ActionType;

    fn take(slot: &mut Slot, kind: ActionType, cfg: &Config) {
        let ix = slot.frame.options.iter().position(|c| c.a.action_type == kind).unwrap_or_else(|| panic!("{kind:?} is not offered"));
        let out = slot.step(ix, 0, cfg).unwrap();
        assert!(out.applied && !out.rebuild_error);
    }

    /// The game itself can leave a run without any move. Inside an Arcana pack, Immolate
    /// destroys the whole dealt hand; such a pack may be skipped only while the hand holds
    /// cards, and the Tarots left in it need hand cards. With nothing to sell either, the
    /// screen offers nothing. That run is over, neither won nor lost: it ends as "stuck",
    /// with no reward, and it is not a fault of the reconstruction.
    #[test]
    fn a_run_left_without_any_move_ends_neither_won_nor_lost() {
        let cfg = Config {
            stakes: vec![1],
            decks: vec!["b_red".into()],
            k: 64,
            budget: 16,
            max_steps: 1500,
            progress_reward_scale: 0.5,
            options: Options {
                free_moves: false,
                exhaustive: true,
                lookahead: 2,
                discard_samples: 0,
                must_use: false,
                auto_order: true,
                order_choices: false,
                sell_what_if_shop_only: false,
                sell_what_if_boss_only: false,
                card_order: false,
                no_sales_between_rounds: true,
                money: false,
                special_witnesses: false,
                exact_top: 0,
                intended_discards: false,
            },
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
        let needs_hand = [
            "c_magician", "c_empress", "c_heirophant", "c_lovers", "c_chariot", "c_justice", "c_strength", "c_hanged_man", "c_death",
            "c_devil", "c_tower", "c_star", "c_moon", "c_sun", "c_world",
        ];
        let mut tried = 0;
        for seed in 0..6 {
            let name = format!("STUCK{seed}");
            let mut slot = Slot::new(1, 0, &cfg, Some((name.as_str(), 1, "b_red")), None).unwrap();
            take(&mut slot, ActionType::SelectBlind, &cfg);
            slot.real.debug_set(SetField::Chips(1e9));
            take(&mut slot, ActionType::PlayHand, &cfg);
            take(&mut slot, ActionType::CashOut, &cfg);
            // The shop holds one pack, an Arcana pack, and the run holds Immolate.
            slot.real.gs.areas.clear(AreaId::ShopBooster);
            for key in ["p_arcana_normal_1", "c_immolate"] {
                slot.real.debug_add(&AddSpec::new(AddKey::parse(key).unwrap())).unwrap();
            }
            slot.refresh(&cfg, &[], &Action::CashOut).unwrap();
            take(&mut slot, ActionType::OpenBooster, &cfg);
            assert_eq!(slot.real.gs.phase, Phase::PackOpening);
            // Five cards in the dealt hand (Immolate destroys five), and in the pack only Tarots that need hand cards.
            let mut hand = slot.real.gs.areas.get(AreaId::Hand).to_vec();
            let mut deck = slot.real.gs.areas.get(AreaId::Deck).to_vec();
            assert!(hand.len() >= 5, "the pack dealt {} cards", hand.len());
            deck.extend(hand.drain(5..).map(|c| Card { facing: Facing::Back, ..c }));
            let pack: Vec<Card> = slot.real.gs.areas.get(AreaId::PackCards).iter().filter(|c| needs_hand.contains(&c.center.get().key)).copied().collect();
            if pack.is_empty() {
                continue;
            }
            for (area, cards) in [(AreaId::Hand, hand), (AreaId::Deck, deck), (AreaId::PackCards, pack)] {
                slot.real.gs.areas.clear(area);
                slot.real.gs.areas.set(area, cards);
            }
            slot.refresh(&cfg, &[], &Action::OpenBooster(0)).unwrap();
            let ix = slot.frame.options.iter().position(|c| matches!(&c.engine, Action::UseConsumable { .. })).expect("Immolate is not offered");
            let before = slot.steps;
            let out = slot.step(ix, 0, &cfg).unwrap();
            let episode = out.episode.clone().unwrap_or_else(|| panic!("seed {seed}: the run goes on after {before} decisions"));
            assert!(out.applied && out.truncated && !out.terminated && !out.rebuild_error, "seed {seed}: ended as {episode}");
            assert_eq!(episode["reason"], "stuck", "seed {seed}: {episode}");
            assert_eq!(episode["stuck"], true, "seed {seed}: {episode}");
            assert_eq!(episode["won"], false);
            assert_eq!(out.reward, 0., "seed {seed}: a stuck run pays or costs nothing at its end");
            // Nothing is left to bootstrap from: the trainer leaves the step out.
            assert!(out.final_frame.is_none());
            tried += 1;
        }
        assert!(tried >= 3, "only {tried} runs reached the state");
    }

    /// A run that ends in the ordinary way is not marked.
    #[test]
    fn a_run_lost_at_the_table_is_not_marked_stuck() {
        let mut cfg = Config {
            stakes: vec![1],
            decks: vec!["b_red".into()],
            k: 64,
            budget: 16,
            max_steps: 1500,
            progress_reward_scale: 0.5,
            options: Options {
                free_moves: false,
                exhaustive: true,
                lookahead: 2,
                discard_samples: 0,
                must_use: false,
                auto_order: true,
                order_choices: false,
                sell_what_if_shop_only: false,
                sell_what_if_boss_only: false,
                card_order: false,
                no_sales_between_rounds: true,
                money: false,
                special_witnesses: false,
                exact_top: 0,
                intended_discards: false,
            },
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
        cfg.max_steps = 200;
        let mut slot = Slot::new(1, 0, &cfg, Some(("PLAINLOSS", 1, "b_red")), None).unwrap();
        take(&mut slot, ActionType::SelectBlind, &cfg);
        // The weakest play on offer, four times: the blind is not beaten.
        let mut ended = None;
        for _ in 0..4 {
            let plays = (0..slot.frame.options.len()).filter(|&i| slot.frame.options[i].a.action_type == ActionType::PlayHand);
            let ix = plays.min_by(|&a, &b| slot.frame.options[a].row[8].total_cmp(&slot.frame.options[b].row[8])).unwrap();
            let out = slot.step(ix, 0, &cfg).unwrap();
            if let Some(episode) = out.episode {
                ended = Some(episode);
                break;
            }
        }
        let episode = ended.expect("four weakest plays beat the blind: no test");
        assert_eq!(episode["reason"], "loss");
        assert_eq!(episode["stuck"], false, "{episode}");
    }
}

#[cfg(test)]
mod legality_tests {
    use super::*;
    use jackdaw_core::area::AreaId;
    use jackdaw_core::card::Facing;
    use jackdaw_env::action::ActionType;

    fn cfg() -> Config {
        Config {
            stakes: vec![1],
            decks: vec!["b_red".into()],
            k: 64,
            budget: 16,
            max_steps: 1500,
            progress_reward_scale: 0.5,
            options: Options {
                free_moves: false,
                exhaustive: true,
                lookahead: 2,
                discard_samples: 0,
                must_use: false,
                auto_order: true,
                order_choices: true,
                sell_what_if_shop_only: false,
                sell_what_if_boss_only: false,
                card_order: true,  // reordered previews are part of the frames compared here
                no_sales_between_rounds: false,
                money: true,  // the money columns are part of every frame compared here
                special_witnesses: false,
                exact_top: 0,
                intended_discards: false,
            },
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
        }
    }

    /// Everything the lane shows, bit for bit.
    pub(super) fn bits(s: &Slot) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<Vec<u32>>) {
        let f = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        (
            f(&s.frame.b.global),
            f(&s.frame.b.entities),
            f(&s.frame.b.inventory),
            f(&s.frame.b.meta),
            s.frame.options.iter().map(|c| f(&c.row)).collect(),
        )
    }

    fn keys(g: &Game) -> Vec<&'static str> {
        g.gs.areas.jokers().iter().map(|c| c.center.get().key).collect()
    }

    fn ids(g: &Game) -> Vec<u32> {
        g.gs.areas.jokers().iter().map(|c| c.sort_id).collect()
    }

    fn add(slot: &mut Slot, jokers: &[&str]) {
        for key in jokers {
            slot.real.debug_add(&AddSpec::new(AddKey::parse(key).unwrap())).unwrap();
        }
    }

    /// The real deck order and the real rng are hidden: with them changed, the helper makes
    /// the same drags and the lane shows the same frame.
    #[test]
    fn the_hidden_deck_order_and_rng_reach_nothing() {
        let cfg = cfg();
        let make = |perturb: bool| {
            let mut slot = Slot::new(1, 0, &cfg, Some(("REVIEW1", 1, "b_red")), None).unwrap();
            let ix = slot.frame.options.iter().position(|c| c.a.action_type == ActionType::SelectBlind).unwrap();
            assert!(slot.step(ix, 0, &cfg).unwrap().applied);
            add(&mut slot, &["j_cavendish", "j_blueprint", "j_joker", "j_jolly"]);
            if perturb {
                let mut deck = slot.real.gs.areas.get(AreaId::Deck).to_vec();
                deck.reverse();
                slot.real.gs.areas.clear(AreaId::Deck);
                slot.real.gs.areas.set(AreaId::Deck, deck);
                slot.real.gs.rng = jackdaw_core::rng::Rng::new("SOMETHING_ELSE_ENTIRELY");
            }
            slot.refresh(&cfg, &[], &Action::SelectBlind).unwrap();
            slot
        };
        let (a, b) = (make(false), make(true));
        let deck = |s: &Slot| s.real.gs.areas.get(AreaId::Deck).iter().map(|c| c.sort_id).collect::<Vec<_>>();
        assert_ne!(deck(&a), deck(&b), "the hidden state was not changed: no test");
        assert_ne!(keys(&a.real), ["j_cavendish", "j_blueprint", "j_joker", "j_jolly"], "the helper moved nothing: no test");
        assert_eq!(keys(&a.real), keys(&b.real), "the drags depend on hidden state");
        assert!(bits(&a) == bits(&b), "the frame depends on hidden state");
    }

    /// The guaranteed score of the best play the lane has on offer, found the plain way.
    fn best_on_offer(g: &Game) -> f64 {
        let n = g.gs.areas.hand().len();
        crate::candidates::selections(n, 1, 5, None, 7)
            .into_iter()
            .filter_map(|sel| crate::candidates::value(g, &Action::PlayHand(sel.to_vec()), jackdaw_core::rng::RollBound::Low))
            .filter(|s| s.is_finite())
            .fold(0f64, f64::max)
    }

    /// Review of 2026-11-26, in the lane itself: at a hand decision the order the lane gives
    /// the jokers never leaves the best play on offer scoring less than in the order they
    /// were bought. (With Blueprint next to Blackboard it used to, in three hands out of four.)
    #[test]
    fn the_lane_never_arranges_the_best_play_on_offer_down() {
        let mut cfg = cfg();
        cfg.options.order_choices = false;
        let (mut moved, mut higher) = (0, 0);
        for jokers in [["j_joker", "j_blueprint", "j_blackboard"], ["j_joker", "j_blackboard", "j_blueprint"]] {
            for seed in 0..16 {
                let name = format!("LANE{seed}");
                let mut slot = Slot::new(1, 0, &cfg, Some((name.as_str(), 1, "b_red")), None).unwrap();
                let ix = slot.frame.options.iter().position(|c| c.a.action_type == ActionType::SelectBlind).unwrap();
                assert!(slot.step(ix, 0, &cfg).unwrap().applied);
                add(&mut slot, &jokers);
                let bought = ids(&slot.real);
                let before = best_on_offer(&slot.real);
                slot.refresh(&cfg, &[], &Action::SelectBlind).unwrap();
                assert_eq!(slot.real.gs.phase, Phase::SelectingHand);
                let after = best_on_offer(&slot.real);
                assert!(after >= before * (1. - 1e-9), "{jokers:?}, seed {seed}: the best play on offer fell from {before} to {after}");
                moved += usize::from(ids(&slot.real) != bought);
                higher += usize::from(after > before * (1. + 1e-9));
            }
        }
        assert!(moved >= 12 && higher >= 12, "moved {moved}, higher {higher}");
    }

    /// A lane played with scripted choices up to its decision number `steps`. Then, with
    /// `perturb`, everything random that is still hidden in the real run is replaced (the
    /// order of the deck, and the generator behind every future roll: lucky cards, random
    /// payouts, what the next shop, pack or reroll will hold), and the frame is built again.
    /// None when the game ended earlier.
    ///
    /// With `gifts`, the lane is handed the next consumable of that list whenever it holds
    /// none (a test-only present, the same in both replays), and uses what it holds half of
    /// the times it may: the frames then carry the what-ifs of using them.
    fn replayed(cfg: &Config, seed: &str, stake: u8, deck: &str, steps: usize, perturb: bool, gifts: &[&str]) -> Option<Slot> {
        let mut slot = Slot::new(1, 0, cfg, Some((seed, stake, deck)), None).ok()?;
        let salt = seed.bytes().fold(deck.len() as u64, |h, b| crate::candidates::mix(h ^ b as u64));
        let mut last = Action::SelectBlind;
        let mut given = salt as usize % 1024;
        for t in 0..steps {
            let h = crate::candidates::mix(salt ^ (t as u64).wrapping_mul(0x9e3779b97f4a7c15));
            if !gifts.is_empty() && slot.real.gs.areas.get(AreaId::Consumables).len() == 0 {
                let key = AddKey::parse(gifts[given % gifts.len()]).unwrap();
                given += 1;
                if slot.real.debug_add(&AddSpec::new(key)).is_ok() {
                    slot.refresh(cfg, &[], &last).ok()?;
                }
            }
            let options = &slot.frame.options;
            // Mostly the best previewed play, so that the run goes on; otherwise any offered
            // action, sales included only now and then (the jokers are part of the test).
            let plays: Vec<usize> =
                (0..options.len()).filter(|&i| options[i].a.action_type == ActionType::PlayHand && options[i].row[7] != 0.).collect();
            let keep: Vec<usize> = (0..options.len()).filter(|&i| !matches!(options[i].a.action_type, ActionType::SellJoker | ActionType::SellConsumable)).collect();
            let uses: Vec<usize> = (0..options.len()).filter(|&i| options[i].a.action_type == ActionType::UseConsumable).collect();
            let ix = if !gifts.is_empty() && !uses.is_empty() && h % 2 == 1 {
                uses[(h >> 8) as usize % uses.len()]
            } else if !plays.is_empty() && h % 8 != 0 {
                *plays.iter().max_by(|&&a, &&b| options[a].row[8].total_cmp(&options[b].row[8])).unwrap()
            } else if !keep.is_empty() && h % 16 != 1 {
                keep[(h >> 8) as usize % keep.len()]
            } else {
                (h >> 8) as usize % options.len()
            };
            last = options[ix].engine.clone();
            let out = slot.step(ix, 0, cfg).ok()?;
            if out.terminated || out.truncated || out.rebuild_error {
                return None;
            }
        }
        if perturb {
            let mut pile = slot.real.gs.areas.get(AreaId::Deck).to_vec();
            pile.reverse();
            slot.real.gs.areas.clear(AreaId::Deck);
            slot.real.gs.areas.set(AreaId::Deck, pile);
            slot.real.gs.rng = jackdaw_core::rng::Rng::new("SOMETHING_ELSE_ENTIRELY");
        }
        slot.refresh(cfg, &[], &last).ok()?;
        Some(slot)
    }

    /// Whatever is random and not yet on the screen must not reach the frame: neither the
    /// plays' scores, nor the what-if numbers, nor the joker order. Lanes hold jokers whose
    /// effects are rolls (Business Card and Reserved Parking pay money by chance, Bloodstone
    /// and Misprint score by chance, Space Joker levels by chance) and play on through
    /// shops, packs and consumables; at many points of each game the hidden randomness is
    /// replaced and the frame has to come out bit for bit the same.
    ///
    /// Returns the number of frames compared, by phase, and by the consumable the lane held
    /// while the frame offered to use one.
    fn compare_hidden_randomness(lanes: usize, points: &[usize], gifts: &[&str]) -> (usize, Counts, Counts) {
        let decks = ["b_red", "b_blue", "b_magic", "b_ghost", "b_nebula", "b_zodiac"];
        let mut compared = 0;
        let (mut phases, mut offered) = (Counts::new(), Counts::new());
        for lane in 0..lanes {
            let mut cfg = cfg();
            cfg.options.order_choices = false;
            cfg.options.no_sales_between_rounds = lane % 2 == 0;
            cfg.start_jokers = match lane % 3 {
                0 => vec!["j_business".into(), "j_reserved_parking".into(), "j_bloodstone".into()],
                1 => vec!["j_misprint".into(), "j_space".into(), "j_8_ball".into(), "j_blueprint".into()],
                _ => vec![],
            };
            let name = if gifts.is_empty() { "HIDDEN" } else { "GIFT" };
            let (seed, stake, deck) = (format!("{name}{lane}"), if lane % 4 == 3 { 8 } else { 1 }, decks[lane % decks.len()]);
            for &steps in points {
                let (Some(a), Some(b)) = (
                    replayed(&cfg, &seed, stake, deck, steps, false, gifts),
                    replayed(&cfg, &seed, stake, deck, steps, true, gifts),
                ) else {
                    break;
                };
                let hidden = |s: &Slot| {
                    (s.real.gs.areas.get(AreaId::Deck).iter().map(|c| c.sort_id).collect::<Vec<_>>(), format!("{:?}", s.real.gs.rng))
                };
                assert_ne!(hidden(&a).1, hidden(&b).1, "the hidden generator was not changed: no test");
                let at = format!("lane {lane} ({deck}, stake {stake}) at decision {steps}, {:?}", a.real.gs.phase);
                assert_eq!(keys(&a.real), keys(&b.real), "{at}: the joker order depends on hidden randomness");
                assert_eq!(a.frame.options.len(), b.frame.options.len(), "{at}: the offered actions depend on hidden randomness");
                assert!(bits(&a) == bits(&b), "{at}: the frame depends on hidden randomness");
                compared += 1;
                *phases.entry(format!("{:?}", a.real.gs.phase)).or_insert(0) += 1;
                if a.frame.options.iter().any(|c| c.a.action_type == ActionType::UseConsumable) {
                    for card in a.real.gs.areas.get(AreaId::Consumables).iter() {
                        *offered.entry(card.center.get().key.to_owned()).or_insert(0) += 1;
                    }
                }
            }
        }
        (compared, phases, offered)
    }

    type Counts = std::collections::BTreeMap<String, usize>;

    #[test]
    fn hidden_randomness_reaches_no_frame() {
        let (compared, phases, _) = compare_hidden_randomness(6, &[2, 5, 9, 14, 20, 27, 35, 44], &[]);
        assert!(compared >= 30 && phases.len() >= 3, "compared {compared} frames in {phases:?}");
    }

    /// Consumables whose effect draws from the hidden generator: which joker and which
    /// edition (Wheel of Fortune, Ectoplasm, Hex, Ankh, Aura), which joker or card is made
    /// (Judgement, Wraith, The Soul, High Priestess, Emperor, Familiar, Grim, Incantation),
    /// which suit or rank the hand becomes (Sigil, Ouija), which cards are destroyed (Immolate
    /// and the three before it).
    const RANDOM_CONSUMABLES: [&str; 16] = [
        "c_wheel_of_fortune", "c_judgement", "c_high_priestess", "c_emperor", "c_familiar", "c_grim", "c_incantation", "c_aura",
        "c_wraith", "c_sigil", "c_ouija", "c_ectoplasm", "c_immolate", "c_ankh", "c_hex", "c_soul",
    ];

    /// The same with those consumables in hand: a frame that offers to use one carries the
    /// what-if of using it, and what the consumable will really do is not on the screen yet.
    #[test]
    fn hidden_randomness_reaches_no_frame_that_offers_a_random_consumable() {
        let points: Vec<usize> = (1..=14).map(|k| k * 3 - 1).collect();
        let (compared, phases, offered) = compare_hidden_randomness(8, &points, &RANDOM_CONSUMABLES);
        println!("compared {compared} frames; by phase {phases:?}; offering to use {offered:?}");
        assert!(compared >= 60 && offered.len() >= 8, "compared {compared} frames in {phases:?}; offering to use {offered:?}");
    }

    /// The same over many more games and deeper into them (about a minute; run with --ignored).
    #[test]
    #[ignore]
    fn hidden_randomness_reaches_no_frame_long() {
        let points: Vec<usize> = (1..=40).map(|k| k * 5 - 3).collect();
        let (compared, phases, _) = compare_hidden_randomness(96, &points, &[]);
        println!("compared {compared} frames; by phase {phases:?}");
        assert!(compared >= 500 && phases.len() >= 5, "compared {compared} frames in {phases:?}");
    }

    /// The consumables over many more games (about a minute; run with --ignored): every one
    /// of the sixteen is held in frames that offer to use it.
    #[test]
    #[ignore]
    fn hidden_randomness_reaches_no_frame_that_offers_a_random_consumable_long() {
        let points: Vec<usize> = (1..=40).map(|k| k * 5 - 3).collect();
        let (compared, phases, offered) = compare_hidden_randomness(96, &points, &RANDOM_CONSUMABLES);
        println!("compared {compared} frames; by phase {phases:?}; offering to use {offered:?}");
        let thin: Vec<&str> = RANDOM_CONSUMABLES.iter().copied().filter(|&key| offered.get(key).copied().unwrap_or(0) < 3).collect();
        assert!(compared >= 500 && thin.is_empty(), "compared {compared} frames; held in fewer than three of them: {thin:?}");
    }

    /// In the real run, a card of the draw pile with another face takes the place of every
    /// face-down hand card. What a player can follow stays where it was: the place in the hand
    /// and the card's id. Returns how many were exchanged.
    fn exchange_face_down_hand_cards(slot: &mut Slot) -> usize {
        let mut hand = slot.real.gs.areas.get(AreaId::Hand).to_vec();
        let mut deck = slot.real.gs.areas.get(AreaId::Deck).to_vec();
        let face = |c: &Card| format!("{:?}", (c.base, c.center, c.edition, c.seal));
        let mut taken = vec![false; deck.len()];
        let mut exchanged = 0;
        for h in hand.iter_mut().filter(|c| c.facing == Facing::Back) {
            // Under The Mark a face-down card is a face card; the other world keeps that.
            let found = (0..deck.len()).find(|&j| !taken[j] && face(&deck[j]) != face(h) && deck[j].is_face(true, false) == h.is_face(true, false));
            let Some(j) = found else { continue };
            taken[j] = true;
            let (mut to_hand, mut to_deck) = (deck[j], *h);
            (to_hand.sort_id, to_hand.facing, to_hand.wheel_flipped, to_hand.view_epoch) = (h.sort_id, h.facing, h.wheel_flipped, h.view_epoch);
            (to_deck.sort_id, to_deck.facing, to_deck.wheel_flipped, to_deck.view_epoch) =
                (deck[j].sort_id, deck[j].facing, deck[j].wheel_flipped, deck[j].view_epoch);
            (*h, deck[j]) = (to_hand, to_deck);
            exchanged += 1;
        }
        for (area, cards) in [(AreaId::Hand, hand), (AreaId::Deck, deck)] {
            slot.real.gs.areas.clear(area);
            slot.real.gs.areas.set(area, cards);
        }
        exchanged
    }

    /// The House, The Mark, The Wheel and The Fish deal hand cards face down. Which card lies
    /// there is hidden (its place in the sorted hand is not). With every face-down hand card
    /// exchanged for another card of the draw pile in the real run, the screen is the same,
    /// so the frame has to be: the previews of plays that hold such cards, the what-ifs and
    /// the joker order. The jokers read the cards held in hand, so every card matters.
    #[test]
    fn the_identity_of_a_face_down_hand_card_reaches_nothing() {
        let mut cfg = cfg();
        cfg.options.order_choices = false;
        let mut seen = std::collections::BTreeMap::new();
        for boss in ["bl_house", "bl_mark", "bl_wheel", "bl_fish"] {
            for seed in 0..8 {
                let name = format!("DOWN{seed}");
                let make = |exchange: bool| -> Option<(Slot, usize, usize)> {
                    let mut slot = Slot::new(1, 0, &cfg, Some((name.as_str(), 1, "b_red")), None).unwrap();
                    add(&mut slot, &["j_blackboard", "j_baron", "j_shoot_the_moon", "j_raised_fist", "j_blueprint"]);
                    slot.real.debug_force_boss(jackdaw_data::blind_by_key(boss).unwrap());
                    slot.refresh(&cfg, &[], &Action::SelectBlind).unwrap();
                    let mut last = Action::SelectBlind;
                    let ix = slot.frame.options.iter().position(|c| c.a.action_type == ActionType::SelectBlind).unwrap();
                    assert!(slot.step(ix, 0, &cfg).unwrap().applied);
                    if boss == "bl_fish" {
                        // The Fish deals face down only after a hand was played: the weakest play on offer.
                        let plays = (0..slot.frame.options.len()).filter(|&i| slot.frame.options[i].a.action_type == ActionType::PlayHand);
                        let ix = plays.min_by(|&a, &b| slot.frame.options[a].row[8].total_cmp(&slot.frame.options[b].row[8])).unwrap();
                        last = slot.frame.options[ix].engine.clone();
                        assert!(slot.step(ix, 0, &cfg).unwrap().applied);
                    }
                    if slot.real.gs.phase != Phase::SelectingHand {
                        return None;
                    }
                    let down = slot.real.gs.areas.hand().iter().filter(|c| c.facing == Facing::Back).count();
                    let exchanged = if exchange { exchange_face_down_hand_cards(&mut slot) } else { 0 };
                    slot.refresh(&cfg, &[], &last).unwrap();
                    Some((slot, down, exchanged))
                };
                let (Some((a, down, _)), Some((b, _, exchanged))) = (make(false), make(true)) else { continue };
                if down == 0 {
                    continue; // The Wheel turned no card this time
                }
                let at = format!("{boss}, seed {seed}");
                assert_eq!(exchanged, down, "{at}: not every face-down card found another card");
                let faces = |s: &Slot| s.real.gs.areas.hand().iter().map(|c| format!("{:?}", (c.base, c.center))).collect::<Vec<_>>();
                assert_ne!(faces(&a), faces(&b), "{at}: the hidden cards were not changed: no test");
                let screen = |s: &Slot| public_view(s.real.player_view(s.key));
                assert!(screen(&a) == screen(&b), "{at}: the exchange shows on the screen: no test");
                assert_eq!(keys(&a.real), keys(&b.real), "{at}: the joker order depends on a face-down hand card");
                assert_eq!(a.frame.options.len(), b.frame.options.len(), "{at}: the offered actions depend on a face-down hand card");
                assert!(bits(&a) == bits(&b), "{at}: the frame depends on a face-down hand card");
                *seen.entry(boss).or_insert(0usize) += down;
            }
        }
        println!("face-down hand cards compared, by boss: {seen:?}");
        assert!(seen.len() == 4 && seen.values().all(|&n| n >= 3), "face-down hand cards compared, by boss: {seen:?}");
    }

    /// Amber Acorn: which joker lies at which face-down place is hidden. With two pairs of
    /// them exchanged in the real run, nothing moves and the frame is the same.
    #[test]
    fn face_down_jokers_never_move_and_their_identity_reaches_nothing() {
        let cfg = cfg();
        let make = |swap: bool| {
            let mut slot = Slot::new(1, 0, &cfg, Some(("REVIEW2", 1, "b_red")), None).unwrap();
            add(&mut slot, &["j_cavendish", "j_joker", "j_gros_michel", "j_ceremonial", "j_blueprint"]);
            slot.real.debug_force_boss(jackdaw_data::blind_by_key("bl_final_acorn").unwrap());
            slot.refresh(&cfg, &[], &Action::SelectBlind).unwrap();
            assert_eq!(slot.real.gs.phase, Phase::BlindSelect);
            // The blind selection by hand, so that the hidden order can be changed before anything public is read.
            slot.real.step(&Action::SelectBlind).unwrap();
            let _ = slot.shadow.game.step(&Action::SelectBlind);
            assert_eq!(slot.real.gs.phase, Phase::SelectingHand);
            assert!(slot.real.gs.areas.jokers().iter().all(|c| c.facing == Facing::Back), "not Amber Acorn: no test");
            assert_eq!(slot.real.gs.areas.jokers().len(), 5, "a joker was destroyed");
            if swap {
                slot.real.gs.areas.swap(AreaId::Jokers, 0, 1);
                slot.real.gs.areas.swap(AreaId::Jokers, 2, 4);
            }
            let before = ids(&slot.real);
            slot.refresh(&cfg, &[], &Action::SelectBlind).unwrap();
            assert_eq!(ids(&slot.real), before, "a face-down joker was moved");
            assert!(slot.shadow.game.gs.areas.jokers().iter().all(|c| c.facing == Facing::Back));
            slot
        };
        let (a, b) = (make(false), make(true));
        assert_ne!(keys(&a.real), keys(&b.real), "the hidden order was not changed: no test");
        assert!(bits(&a) == bits(&b), "the frame depends on which face-down joker lies where");
        // Play on: a discard, then the next decision. Still nothing moves while they are face down.
        let mut a = a;
        let before = ids(&a.real);
        let ix = a.frame.options.iter().position(|c| c.a.action_type == ActionType::Discard).unwrap();
        assert!(a.step(ix, 0, &cfg).unwrap().applied);
        assert_eq!(ids(&a.real), before, "a face-down joker was moved after a discard");
        assert!(a.frame.options.iter().all(|c| c.before.is_empty()));
    }
}

/// The hidden draws a training-only critic reads (`hidden_rows`, `next_draws`): they must be
/// the cards the real run draws next, in that order, both during a round and across the
/// shuffle the next blind's selection makes; and turning them on changes nothing else.
#[cfg(test)]
mod hidden_tests {
    use super::*;
    use jackdaw_core::area::AreaId;
    use jackdaw_core::debug::SetField;
    use jackdaw_env::action::ActionType;

    fn config(hidden_draws: usize) -> Config {
        Config {
            stakes: vec![1],
            decks: vec!["b_red".into()],
            k: 64,
            budget: 16,
            max_steps: 1500,
            progress_reward_scale: 0.5,
            options: Options {
                free_moves: false,
                exhaustive: true,
                lookahead: 2,
                discard_samples: 0,
                must_use: false,
                auto_order: true,
                order_choices: false,
                sell_what_if_shop_only: false,
                sell_what_if_boss_only: false,
                card_order: false,
                no_sales_between_rounds: true,
                money: true,
                special_witnesses: true,
                exact_top: 0,
                intended_discards: false,
            },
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
            hidden_draws,
            hidden_blind: false,
        }
    }

    fn take(slot: &mut Slot, kind: ActionType, cfg: &Config) {
        let ix = slot.frame.options.iter().position(|c| c.a.action_type == kind).unwrap_or_else(|| panic!("{kind:?} is not offered"));
        assert!(slot.step(ix, 0, cfg).unwrap().applied);
    }

    fn ids(cards: &[&Card]) -> Vec<u32> {
        cards.iter().map(|c| c.sort_id).collect()
    }

    fn sorted(mut v: Vec<u32>) -> Vec<u32> {
        v.sort_unstable();
        v
    }

    fn hand(g: &Game) -> Vec<u32> {
        sorted(g.gs.areas.get(AreaId::Hand).into_iter().map(|c| c.sort_id).collect())
    }

    #[test]
    fn a_selected_blind_draws_the_cards_predicted_before_it_and_then_the_rest_in_order() {
        for seed in ["HIDDEN1", "HIDDEN2", "HIDDEN3", "HIDDEN4"] {
            let cfg = config(32);
            let mut slot = Slot::new(1, 0, &cfg, Some((seed, 1, "b_red")), None).unwrap();
            assert_eq!(slot.real.gs.phase, Phase::BlindSelect);
            let predicted = ids(&next_draws(&slot.real));
            assert_eq!(predicted.len(), 52);
            take(&mut slot, ActionType::SelectBlind, &cfg);
            assert_eq!(slot.real.gs.phase, Phase::SelectingHand);
            let held = hand(&slot.real);
            assert_eq!(sorted(predicted[..held.len()].to_vec()), held, "{seed}: the hand drawn");
            assert_eq!(ids(&next_draws(&slot.real)), predicted[held.len()..].to_vec(), "{seed}: the pile after it");
        }
    }

    #[test]
    fn a_discard_draws_the_next_predicted_cards() {
        let cfg = config(32);
        let mut slot = Slot::new(1, 0, &cfg, Some(("HIDDEN5", 1, "b_red")), None).unwrap();
        take(&mut slot, ActionType::SelectBlind, &cfg);
        let next = ids(&next_draws(&slot.real));
        let before = hand(&slot.real);
        take(&mut slot, ActionType::Discard, &cfg);
        let new: Vec<u32> = hand(&slot.real).into_iter().filter(|c| !before.contains(c)).collect();
        assert!(!new.is_empty());
        assert_eq!(new, sorted(next[..new.len()].to_vec()));
    }

    #[test]
    fn the_shop_sees_the_draws_of_the_round_after_it() {
        for seed in ["HIDDEN6", "HIDDEN7"] {
            let cfg = config(64);
            let mut slot = Slot::new(1, 0, &cfg, Some((seed, 1, "b_red")), None).unwrap();
            take(&mut slot, ActionType::SelectBlind, &cfg);
            slot.real.debug_set(SetField::Chips(1e9));
            take(&mut slot, ActionType::PlayHand, &cfg);
            take(&mut slot, ActionType::CashOut, &cfg);
            assert_eq!(slot.real.gs.phase, Phase::Shop);
            let predicted = ids(&next_draws(&slot.real));
            assert_eq!(predicted.len(), 52, "{seed}: every card is back in the pile");
            take(&mut slot, ActionType::NextRound, &cfg);
            assert_eq!(slot.real.gs.phase, Phase::BlindSelect);
            assert_eq!(ids(&next_draws(&slot.real)), predicted, "{seed}: leaving the shop changes nothing");
            take(&mut slot, ActionType::SelectBlind, &cfg);
            let held = hand(&slot.real);
            assert_eq!(sorted(predicted[..held.len()].to_vec()), held, "{seed}: the next round's hand");
            assert_eq!(ids(&next_draws(&slot.real)), predicted[held.len()..].to_vec(), "{seed}");
        }
    }

    #[test]
    fn the_frame_rows_describe_the_next_draws_and_nothing_else_changes() {
        let off = Slot::new(1, 0, &config(0), Some(("HIDDEN8", 1, "b_red")), None).unwrap();
        let on = Slot::new(1, 0, &config(8), Some(("HIDDEN8", 1, "b_red")), None).unwrap();
        assert!(off.frame.hidden.is_empty());
        assert_eq!(on.frame.hidden.len(), 8 * HIDDEN_COLS);
        let next = next_draws(&on.real);
        for (i, card) in next.iter().take(8).enumerate() {
            let r = &on.frame.hidden[i * HIDDEN_COLS..(i + 1) * HIDDEN_COLS];
            assert_eq!(r[0], 1.);
            assert_eq!(r[1], i as f32 / 8.);
            assert_eq!(r[2], f32::from(card.center.0) + 1.);
            assert_eq!(r[3], f32::from(card.get_id().unwrap_or(0)));
            assert!((1. ..=4.).contains(&r[4]));
        }
        assert!(off.frame.b.global[..] == on.frame.b.global[..]);
        assert!(off.frame.b.entities[..] == on.frame.b.entities[..]);
        assert_eq!(off.frame.options.len(), on.frame.options.len());
        assert!(off.frame.options.iter().zip(&on.frame.options).all(|(a, b)| a.row[..] == b.row[..]));
    }

    /// Drive the lane through its next blind with the plays `hidden_blind` assumes, as offered
    /// candidates: (hands left at the start, hands played, cleared).
    fn play_greedy(slot: &mut Slot, cfg: &Config, seed: &str) -> (f64, f64, bool) {
        let hands = slot.real.gs.current_round.hands_left.max(1.);
        let mut played = 0.;
        let mut memo = crate::lookahead::Memo::default();
        while slot.real.gs.phase == Phase::SelectingHand {
            let (sel, _) = crate::lookahead::best_selection(&slot.real, 0x5eed, &mut memo).unwrap();
            let play = Action::PlayHand(sel.to_vec());
            let ix = slot.frame.options.iter().position(|c| c.engine == play)
                .unwrap_or_else(|| panic!("{seed}: the greedy play is not offered"));
            assert!(slot.step(ix, 0, cfg).unwrap().applied);
            played += 1.;
        }
        (hands, played, matches!(slot.real.gs.phase, Phase::RoundEval | Phase::Shop))
    }

    fn blind_config() -> Config {
        let mut cfg = config(0);
        cfg.hidden_blind = true;
        cfg
    }

    #[test]
    fn the_next_blind_summary_is_what_the_real_run_does_with_the_same_plays() {
        for seed in ["BLIND1", "BLIND2", "BLIND3", "BLIND4", "BLIND5"] {
            let cfg = blind_config();
            let mut slot = Slot::new(1, 0, &cfg, Some((seed, 1, "b_red")), None).unwrap();
            let row = slot.frame.hidden_blind.clone();
            assert_eq!(row.len(), HIDDEN_BLIND_COLS);
            assert_eq!(row[0], 1., "{seed}: measured");
            assert_eq!(row[5], 0., "{seed}: the small blind is no boss");
            take(&mut slot, ActionType::SelectBlind, &cfg);
            let (hands, played, cleared) = play_greedy(&mut slot, &cfg, seed);
            assert_eq!(row[1], f32::from(cleared), "{seed}: cleared");
            assert_eq!(row[3], (played / hands) as f32, "{seed}: hands played");
        }
    }

    #[test]
    fn a_shop_summary_is_the_blind_after_it_and_a_hand_summary_the_blind_it_is_in() {
        for seed in ["BLIND6", "BLIND7"] {
            let cfg = blind_config();
            let mut slot = Slot::new(1, 0, &cfg, Some((seed, 1, "b_red")), None).unwrap();
            take(&mut slot, ActionType::SelectBlind, &cfg);
            slot.real.debug_set(SetField::Chips(1e9));
            take(&mut slot, ActionType::PlayHand, &cfg);
            take(&mut slot, ActionType::CashOut, &cfg);
            assert_eq!(slot.real.gs.phase, Phase::Shop);
            let row = slot.frame.hidden_blind.clone();
            assert_eq!(row[0], 1.);
            take(&mut slot, ActionType::NextRound, &cfg);
            take(&mut slot, ActionType::SelectBlind, &cfg);
            let at_hand = slot.frame.hidden_blind.clone();
            assert_eq!(at_hand, row, "{seed}: the summary at the blind's first hand is the shop's");
            let (hands, played, cleared) = play_greedy(&mut slot, &cfg, seed);
            assert_eq!(row[1], f32::from(cleared), "{seed}: cleared");
            assert_eq!(row[3], (played / hands) as f32, "{seed}: hands played");
        }
    }

    #[test]
    fn without_the_option_frames_carry_no_summary_and_nothing_else_changes() {
        let off = Slot::new(1, 0, &config(0), Some(("BLIND8", 1, "b_red")), None).unwrap();
        let on = Slot::new(1, 0, &blind_config(), Some(("BLIND8", 1, "b_red")), None).unwrap();
        assert!(off.frame.hidden_blind.is_empty());
        assert_eq!(on.frame.hidden_blind.len(), HIDDEN_BLIND_COLS);
        assert!(off.frame.b.global[..] == on.frame.b.global[..]);
        assert!(off.frame.options.iter().zip(&on.frame.options).all(|(a, b)| a.row[..] == b.row[..]));
    }
}

#[cfg(test)]
mod replay_tests {
    use super::*;

    fn lost(seed: &str) -> Lost {
        Lost { seed: seed.into(), stake: 8, deck: "b_red".into(), wins: 0 }
    }

    pub(super) fn config(replay: f32) -> Config {
        Config {
            stakes: vec![8],
            decks: vec!["b_red".into()],
            k: 64,
            budget: 16,
            max_steps: 1500,
            progress_reward_scale: 0.5,
            options: Options {
                free_moves: false,
                exhaustive: true,
                lookahead: 2,
                discard_samples: 0,
                must_use: false,
                auto_order: true,
                order_choices: false,
                sell_what_if_shop_only: false,
                sell_what_if_boss_only: false,
                card_order: false,
                no_sales_between_rounds: true,
                money: true,
                special_witnesses: true,
                exact_top: 0,
                intended_discards: false,
            },
            practice: 0.,
            practice_min_ante: 5.,
            start_jokers: vec![],
            banned_jokers: vec![],
            hidden_draws: 0,
            hidden_blind: false,
            replay,
            replay_wins: 3,
            special_start: 0.,
            special_start_pool: vec![],
            tape: false,
            smods_s08: false,
        }
    }

    #[test]
    fn losses_join_the_list_oldest_first_out() {
        let mut list = Vec::new();
        for i in 0..LOST_PER_LANE + 2 {
            let run = (format!("S{i}"), 8, "b_red".to_string());
            note_outcome(&mut list, None, false, true, Some(&run), 3);
        }
        assert_eq!(list.len(), LOST_PER_LANE);
        assert_eq!(list[0].seed, "S2");
        assert_eq!(list.last().unwrap().seed, format!("S{}", LOST_PER_LANE + 1));
        // Not admitted (a practice restart, a win, a loss at ante 8), or no run: nothing joins.
        let before = list.clone();
        note_outcome(&mut list, None, false, false, Some(&("X".into(), 8, "b_red".into())), 3);
        note_outcome(&mut list, None, false, true, None, 3);
        assert_eq!(list, before);
    }

    #[test]
    fn a_replayed_seed_leaves_after_its_third_win_and_stays_after_a_loss() {
        let mut list = vec![lost("A"), lost("B")];
        let run = ("B".to_string(), 8, "b_red".to_string());
        note_outcome(&mut list, Some(1), false, true, Some(&run), 3);
        assert_eq!(list.len(), 2);
        assert_eq!(list[1].wins, 0);
        for expected in [1, 2] {
            note_outcome(&mut list, Some(1), true, false, Some(&run), 3);
            assert_eq!(list[1].wins, expected);
        }
        note_outcome(&mut list, Some(1), true, false, Some(&run), 3);
        assert_eq!(list, vec![lost("A")]);
    }

    #[test]
    fn the_replay_share_is_the_configured_one() {
        let list = vec![lost("A"), lost("B"), lost("C")];
        assert_eq!(replay_pick(&list, 7, 1, 0.), None);
        assert_eq!(replay_pick(&[], 7, 1, 0.9), None);
        let picks: Vec<_> = (0..2000).map(|seq| replay_pick(&list, 7, seq, 0.3)).collect();
        let share = picks.iter().filter(|p| p.is_some()).count() as f64 / 2000.;
        assert!((0.26..0.34).contains(&share), "{share}");
        for i in 0..3 {
            assert!(picks.iter().filter(|p| **p == Some(i)).count() > 100);
        }
    }

    #[test]
    fn a_replay_starts_the_lost_run_again_from_its_first_blind() {
        let cfg = config(0.95);
        let fresh = Slot::new(3, 0, &cfg, Some(("REPLAYSEED", 8, "b_red")), None).unwrap();
        let order: Vec<u32> = next_draws(&fresh.real).iter().map(|c| c.sort_id).collect();
        let mut lane = Slot::new(3, 0, &cfg, None, None).unwrap();
        let mut replays = 0;
        for seq in 1..60 {
            lane.lost = vec![lost("OTHER"), lost("REPLAYSEED")];
            let next = lane.restart(seq, &cfg).unwrap();
            assert_eq!(next.lost.len(), 2, "the list moves to the next episode");
            match next.replayed {
                Some(i) => {
                    replays += 1;
                    let entry = &next.lost[i];
                    assert_eq!(next.run.as_ref().unwrap().0, entry.seed);
                    assert_eq!(next.real.gs.stake, 8.);
                    assert_eq!((next.rounds, next.furthest_cleared, next.steps), (0, 0, 0));
                    if entry.seed == "REPLAYSEED" {
                        let again: Vec<u32> = next_draws(&next.real).iter().map(|c| c.sort_id).collect();
                        assert_eq!(again, order, "the same real run as the lost one");
                    }
                }
                None => assert_ne!(next.run.as_ref().unwrap().0, "REPLAYSEED"),
            }
        }
        assert!(replays > 45, "{replays}");
        // Off: the list is kept but never replayed.
        let off = config(0.);
        for seq in 1..30 {
            lane.lost = vec![lost("REPLAYSEED")];
            let next = lane.restart(seq, &off).unwrap();
            assert!(next.replayed.is_none());
            assert_eq!(next.lost.len(), 1);
        }
    }
}

#[cfg(test)]
mod reseed_tests {
    use super::*;
    use super::legality_tests::bits;
    use super::replay_tests::config;
    use jackdaw_core::area::AreaId;
    use jackdaw_env::action::ActionType;

    fn lane(salt: Option<u64>) -> Slot {
        let mut slot = Slot::new(3, 0, &config(0.), Some(("TWIN1", 8, "b_red")), Some(11)).unwrap();
        if let Some(salt) = salt {
            slot.reseed(salt);
        }
        slot
    }

    fn select_blind(slot: &mut Slot) {
        let ix = slot.frame.options.iter().position(|c| c.a.action_type == ActionType::SelectBlind).unwrap();
        assert!(slot.step(ix, 0, &config(0.)).unwrap().applied);
    }

    fn hand(slot: &Slot) -> Vec<String> {
        slot.real.gs.areas.get(AreaId::Hand).iter().map(|c| format!("{:?}", c.sort_id)).collect()
    }

    /// Fresh luck changes nothing the player sees now and changes what comes next (the hand
    /// dealt at the blind); the same salt from the same state gives the same luck.
    #[test]
    fn a_reseeded_lane_shows_the_same_frame_and_draws_differently() {
        let (mut plain, mut one, mut twin, mut two) = (lane(None), lane(Some(1)), lane(Some(1)), lane(Some(2)));
        assert!(bits(&plain) == bits(&one) && bits(&one) == bits(&two), "the frame read the RNG");
        for slot in [&mut plain, &mut one, &mut twin, &mut two] {
            select_blind(slot);
        }
        assert!(!hand(&plain).is_empty());
        assert_eq!(hand(&one), hand(&twin), "the same salt gave different luck");
        assert!(bits(&one) == bits(&twin));
        assert_ne!(hand(&plain), hand(&one), "reseeding changed nothing");
        assert_ne!(hand(&one), hand(&two), "two salts gave the same luck");
        // Without reseeding, two lanes on the same seed stay twins too.
        let mut again = lane(None);
        select_blind(&mut again);
        assert!(bits(&plain) == bits(&again));
    }

    /// Scouts of a lane show one frame. The scout that keeps the real luck draws what the lane
    /// itself draws; the others draw again from what the player knows, alike for the same salt.
    #[test]
    fn scouts_of_a_lane_differ_only_in_luck() {
        let cfg = config(0.);
        let mut source = lane(None);
        select_blind(&mut source); // in a round now: the order of the draw pile is hidden
        let scouts: Vec<Slot> = [None, Some(1), Some(1), Some(2)].iter().map(|&s| source.scout(&cfg, s).unwrap()).collect();
        assert!(scouts.iter().all(|s| bits(s) == bits(&scouts[0])), "a scout's frame read its hidden state");
        let pick = |s: &Slot| {
            s.frame.options.iter().position(|c| c.a.action_type == ActionType::Discard)
                .or_else(|| s.frame.options.iter().position(|c| c.a.action_type == ActionType::PlayHand)).unwrap()
        };
        let chosen = scouts[0].frame.options[pick(&scouts[0])].a;
        let mut scouts = scouts;
        for s in scouts.iter_mut() {
            let ix = pick(s);
            assert!(s.frame.options[ix].a == chosen);
            assert!(s.step(ix, 0, &cfg).unwrap().applied);
        }
        let ix = source.frame.options.iter().position(|c| c.a == chosen).expect("the lane offers the scouts' move");
        assert!(source.step(ix, 0, &cfg).unwrap().applied);
        assert_eq!(hand(&scouts[0]), hand(&source), "the scout with the real luck drew something else");
        assert_eq!(hand(&scouts[1]), hand(&scouts[2]), "the same salt gave different draws");
        assert_ne!(hand(&scouts[1]), hand(&scouts[3]), "two salts gave the same draws");
        assert_ne!(hand(&scouts[1]), hand(&source), "drawing again changed nothing");
    }
}

#[cfg(test)]
mod tape_tests {
    use super::*;

    /// The main line's native options (automatic joker order on), the tape on or off.
    pub(super) fn config(tape: bool) -> Config {
        Config {
            stakes: vec![8],
            decks: vec!["b_red".into()],
            k: 64,
            budget: 16,
            max_steps: 1500,
            progress_reward_scale: 0.5,
            options: Options {
                free_moves: false,
                exhaustive: true,
                lookahead: 2,
                discard_samples: 0,
                must_use: false,
                auto_order: true,
                order_choices: false,
                sell_what_if_shop_only: false,
                sell_what_if_boss_only: false,
                card_order: false,
                no_sales_between_rounds: true,
                money: true,
                special_witnesses: true,
                exact_top: 0,
                intended_discards: false,
            },
            practice: 0.,
            practice_min_ante: 5.,
            replay: 0.,
            replay_wins: 3,
            special_start: 0.,
            special_start_pool: vec![],
            tape,
            smods_s08: false,
            start_jokers: vec![],
            banned_jokers: vec![],
            hidden_draws: 0,
            hidden_blind: false,
        }
    }

    /// A fixed choice rule that buys whatever it can (so jokers arrive and get ordered), and
    /// otherwise takes an option picked by the step number.
    pub(super) fn choose(slot: &Slot, step: usize) -> usize {
        let opts = &slot.frame.options;
        opts.iter()
            .position(|c| matches!(c.engine, Action::BuyCard(_)))
            .unwrap_or((step * 5) % opts.len())
    }

    fn fresh(seed: &str, stake: u8, deck: &str) -> Game {
        Game::new_run(&RunSpec {
            back: jackdaw_data::center_by_key(deck).unwrap(),
            stake,
            seed: seed.into(),
            challenge: None,
        })
        .unwrap()
    }

    #[test]
    fn the_tape_replays_the_real_run_on_a_fresh_game() {
        let cfg = config(true);
        for seed in ["TAPE0001", "TAPE0002", "TAPE0003", "TAPE0004"] {
            let mut slot = Slot::new(1, 0, &cfg, Some((seed, 8, "b_red")), None).unwrap();
            let mut steps = 0;
            for s in 0..160 {
                let out = slot.step(choose(&slot, s), 0, &cfg).unwrap();
                if out.episode.is_some() {
                    break;
                }
                steps += 1;
            }
            if slot.tape.is_empty() {
                continue; // the run ended: its tape went into the report (the next test)
            }
            let (seed, stake, deck) = slot.run.clone().unwrap();
            let mut game = fresh(&seed, stake, &deck);
            for a in &slot.tape {
                game.step(&Action::from_json(a).unwrap()).unwrap();
            }
            assert_eq!(game.player_view(7), slot.real.player_view(7), "{seed} after {steps} steps");
            assert!(slot.tape.len() >= steps);
        }
    }

    /// Two jokers whose scoring order matters (the Joker's +4 must come before Cavendish's x3),
    /// dealt in both orders: the automatic order drags them before the first hand in one of them
    /// at least, and those drags are on the tape. A run that ends early (this choice rule loses
    /// fast) carries its tape in the report; it must replay to the same ending.
    #[test]
    fn the_automatic_joker_drags_are_on_the_tape() {
        let mut drags = 0;
        for (seed, jokers) in [("TAPE0005", ["j_cavendish", "j_joker"]), ("TAPE0006", ["j_joker", "j_cavendish"])] {
            let mut cfg = config(true);
            cfg.start_jokers = jokers.iter().map(|j| j.to_string()).collect();
            let mut slot = Slot::new(1, 0, &cfg, Some((seed, 8, "b_red")), None).unwrap();
            let mut report = None;
            for s in 0..40 {
                if let Some(r) = slot.step(choose(&slot, s), 0, &cfg).unwrap().episode {
                    report = Some(r);
                    break;
                }
            }
            let tape: Vec<Value> = match &report {
                Some(r) => r["tape"].as_array().unwrap().clone(),
                None => slot.tape.clone(),
            };
            let mut game = fresh(seed, 8, "b_red");
            for key in &cfg.start_jokers {
                game.debug_add(&AddSpec::new(AddKey::parse(key).unwrap())).unwrap();
            }
            for a in &tape {
                game.step(&Action::from_json(a).unwrap()).unwrap();
            }
            match &report {
                Some(r) => {
                    let end = StateSummary::of(&game);
                    assert!(end.won || end.done, "{seed}: the replayed run is over too");
                    assert_eq!(end.won, r["won"].as_bool().unwrap());
                }
                None => assert_eq!(game.player_view(7), slot.real.player_view(7), "{seed}"),
            }
            drags += tape.iter().filter(|a| a.to_string().contains("SwapJokers")).count();
        }
        assert!(drags > 0, "no joker drag was recorded");
    }

    #[test]
    fn a_finished_episode_reports_its_tape_and_seed() {
        let cfg = config(true);
        let mut slot = Slot::new(1, 0, &cfg, Some(("TAPE0009", 8, "b_red")), None).unwrap();
        for s in 0..1500 {
            let out = slot.step(choose(&slot, s), 0, &cfg).unwrap();
            if let Some(report) = out.episode {
                let tape = report["tape"].as_array().unwrap();
                assert!(!tape.is_empty());
                assert_eq!(report["seed"], json!("TAPE0009"));
                let mut game = fresh("TAPE0009", 8, "b_red");
                for a in tape {
                    game.step(&Action::from_json(a).unwrap()).unwrap();
                }
                let end = StateSummary::of(&game);
                assert_eq!(end.won, report["won"].as_bool().unwrap());
                assert!(end.won || end.done, "the replayed run is over too");
                assert_eq!(end.ante as u64, report["ante"].as_u64().unwrap());
                assert!(slot.tape.is_empty(), "the next episode starts a new tape");
                return;
            }
        }
        panic!("the run did not end");
    }

    #[test]
    fn with_the_tape_off_nothing_is_recorded() {
        let cfg = config(false);
        let mut slot = Slot::new(1, 0, &cfg, Some(("TAPE0009", 8, "b_red")), None).unwrap();
        for s in 0..1500 {
            let out = slot.step(choose(&slot, s), 0, &cfg).unwrap();
            assert!(slot.tape.is_empty());
            if let Some(report) = out.episode {
                assert!(report.get("tape").is_none() && report.get("seed").is_none());
                return;
            }
        }
        panic!("the run did not end");
    }
}

#[cfg(test)]
mod imagine_tests {
    use super::legality_tests::bits;
    use super::tape_tests::{choose, config};
    use super::*;
    use jackdaw_core::area::AreaId;
    use jackdaw_core::rebuild::same_view;
    use jackdaw_env::action::ActionType;

    /// A lane on the main line's options, played on with the fixed choice rule until it is at a
    /// hand decision at least `least` steps in (the order of the draw pile is hidden there).
    fn lane_at_a_hand(seed: &str, least: usize) -> Slot {
        let cfg = config(false);
        let mut slot = Slot::new(5, 0, &cfg, Some((seed, 8, "b_red")), Some(17)).unwrap();
        for s in 0..400 {
            if s >= least && slot.real.gs.phase == Phase::SelectingHand {
                return slot;
            }
            // (A run this choice rule loses goes on as the lane's next run.)
            slot.step(choose(&slot, s), 0, &cfg).unwrap();
        }
        panic!("{seed}: no hand decision found");
    }

    fn card(c: &Card) -> String {
        format!("{:?}", (c.base.map(|b| b.front), c.center, c.edition, c.seal))
    }

    /// Every playing card of a game by what it is, in a fixed order.
    fn faces(g: &Game) -> Vec<String> {
        let mut all: Vec<String> = g.playing_cards().map(card).collect();
        all.sort();
        all
    }

    /// The draw pile, in its order.
    fn pile(g: &Game) -> Vec<String> {
        g.gs.areas.get(AreaId::Deck).iter().map(card).collect()
    }

    fn moves(slot: &Slot) -> Vec<String> {
        slot.frame.options.iter().map(|c| format!("{} {:?}", c.engine.to_json(), c.before.iter().map(Action::to_json).collect::<Vec<_>>())).collect()
    }

    /// The imagined lane starts on the lane's own frame: the same numbers and, index for index,
    /// the same moves (a search steps an imagined lane with the lane's own option index). Checked
    /// at hand decisions and at the decisions that follow (cashing out, shops, blind choices).
    #[test]
    fn an_imagined_lane_shows_the_lanes_own_frame() {
        let cfg = config(false);
        let mut checked = 0;
        for (seed, least) in [("IMAGINE1", 0), ("IMAGINE1", 9), ("IMAGINE2", 3), ("IMAGINE3", 14), ("IMAGINE4", 25),
                              ("IMAGINE5", 2), ("IMAGINE6", 4), ("IMAGINE7", 0), ("IMAGINE8", 7)] {
            let mut slot = lane_at_a_hand(seed, least);
            for s in 0..12 {
                let imagined = slot.imagine(&cfg, 7 + s as u64).unwrap();
                assert!(bits(&imagined) == bits(&slot), "{seed} +{s}: another frame");
                assert_eq!(moves(&imagined), moves(&slot), "{seed} +{s}: other moves");
                checked += 1;
                if slot.step(choose(&slot, 100 + s), 0, &cfg).unwrap().episode.is_some() {
                    break;
                }
            }
        }
        assert!(checked >= 30, "{checked} states checked");
    }

    /// Two lanes that show the same screen and hide different things (another order of the draw
    /// pile, another RNG) imagine the same worlds: nothing the real run hides enters one.
    #[test]
    fn an_imagined_world_owes_nothing_to_what_the_real_run_hides() {
        let cfg = config(false);
        for seed in ["IMAGINE1", "IMAGINE2", "IMAGINE5"] {
            let lane = lane_at_a_hand(seed, 6);
            let mut other = lane_at_a_hand(seed, 6);
            let mut hidden = other.real.gs.areas.get(AreaId::Deck).to_vec();
            assert!(hidden.len() > 5, "{seed}: no draw pile to hide");
            hidden.reverse();
            other.real.gs.areas.clear(AreaId::Deck);
            other.real.gs.areas.set(AreaId::Deck, hidden);
            other.reseed(99);
            assert_ne!(pile(&lane.real), pile(&other.real));
            assert!(bits(&lane) == bits(&other), "{seed}: the two lanes show different screens");
            for salt in [1, 2] {
                let (a, b) = (lane.imagine(&cfg, salt).unwrap(), other.imagine(&cfg, salt).unwrap());
                assert_eq!(a.real.snapshot(), b.real.snapshot(), "{seed}, salt {salt}: the imagined world read the real run");
            }
        }
    }

    /// Imagined worlds show the lane's screen and hold the run's cards; they differ from one
    /// another in what is hidden (the order of the draw pile), alike for the same salt.
    #[test]
    fn imagined_worlds_agree_on_what_shows_and_differ_in_what_is_hidden() {
        let cfg = config(false);
        let lane = lane_at_a_hand("IMAGINE2", 6);
        let worlds: Vec<Slot> = [1, 1, 2, 3].iter().map(|&salt| lane.imagine(&cfg, salt).unwrap()).collect();
        for w in &worlds {
            assert!(same_view(&public_view(w.real.player_view(w.key)), &lane.frame.view), "an imagined world shows another screen");
            assert_eq!(faces(&w.real), faces(&lane.real), "an imagined world holds other cards");
        }
        assert_eq!(worlds[0].real.snapshot(), worlds[1].real.snapshot(), "the same salt, another world");
        assert_ne!(pile(&worlds[0].real), pile(&worlds[2].real), "two salts, one order of the draw pile");
        assert_ne!(pile(&worlds[2].real), pile(&worlds[3].real));
    }

    /// An imagined lane plays on like any lane, follows its cards from one screen to the next (a
    /// kept hand card keeps its id in the lane's reconstruction), and leaves its source alone.
    #[test]
    fn an_imagined_lane_plays_on_and_leaves_its_source_alone() {
        let cfg = config(false);
        let lane = lane_at_a_hand("IMAGINE3", 6);
        let (frame, real) = (bits(&lane), lane.real.snapshot());
        let mut imagined = lane.imagine(&cfg, 4).unwrap();
        let ix = imagined.frame.options.iter().position(|c| c.a.action_type == ActionType::Discard).expect("no discard offered");
        let Action::Discard(gone) = imagined.frame.options[ix].engine.clone() else { unreachable!() };
        let hand: Vec<u32> = imagined.shadow.game.gs.areas.get(AreaId::Hand).iter().map(|c| c.sort_id).collect();
        let kept: Vec<u32> = hand.iter().enumerate().filter(|(i, _)| !gone.contains(i)).map(|(_, id)| *id).collect();
        assert!(imagined.step(ix, 0, &cfg).unwrap().applied);
        let after: Vec<u32> = imagined.shadow.game.gs.areas.get(AreaId::Hand).iter().map(|c| c.sort_id).collect();
        assert!(!kept.is_empty() && kept.iter().all(|id| after.contains(id)), "a kept card was not followed: {kept:?} then {after:?}");
        let mut steps = 0;
        for s in 0..60 {
            let out = imagined.step(choose(&imagined, s), 0, &cfg).unwrap();
            assert!(out.applied && !out.rebuild_error, "step {s} of the imagined lane");
            steps += 1;
            if out.episode.is_some() {
                break;
            }
        }
        assert!(steps >= 1);
        assert!(bits(&lane) == frame && lane.real.snapshot() == real, "imagining changed the source lane");
    }
}

#[cfg(test)]
mod preview_audit_driver {
    use jackdaw_env::action::ActionType;
    use super::*;

    /// A simple player that reaches later antes with jokers: buy whatever it can, else play the
    /// best previewed hand, else select the blind, cash out, skip the pack or leave the shop.
    pub(super) fn drive(slot: &Slot) -> usize {
        let opts = &slot.frame.options;
        let find = |t: ActionType| opts.iter().position(|c| c.a.action_type == t);
        if let Some(i) = find(ActionType::BuyCard) {
            return i;
        }
        let best = opts
            .iter()
            .enumerate()
            .filter(|(_, c)| c.a.action_type == ActionType::PlayHand && c.row[7] > 0.)
            .max_by(|a, b| a.1.row[8].total_cmp(&b.1.row[8]))
            .map(|(i, _)| i);
        if let Some(i) = best {
            return i;
        }
        for t in [ActionType::SelectBlind, ActionType::CashOut, ActionType::SkipPack, ActionType::NextRound] {
            if let Some(i) = find(t) {
                return i;
            }
        }
        0
    }

}

#[cfg(test)]
mod preview_audit {
    use super::preview_audit_driver::drive;
    use super::tape_tests::config;
    use jackdaw_env::action::ActionType;
    use super::*;

    /// The offered plays of a candidate table: (selection, low-endpoint score).
    fn offered(choices: &[crate::candidates::Choice]) -> Vec<(Vec<usize>, f64)> {
        choices
            .iter()
            .filter(|c| c.a.action_type == ActionType::PlayHand && c.row[7] > 0.)
            .filter_map(|c| match &c.engine {
                Action::PlayHand(cards) => Some((cards.clone(), f64::from(c.row[8]).exp_m1())),
                _ => None,
            })
            .collect()
    }

    /// How often scoring only a pre-selection of plays exactly (`exact_top`) loses the best play
    /// the full scoring offers, on hand decisions with jokers (12-01: the author wants the previews
    /// to look at the jokers first). Run with `scripts/cargo_test.sh preview_audit -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn how_often_the_preselection_loses_the_best_play() {
        let full_cfg = config(false);
        let tops = [24usize, 48, 64, 96];
        let mut stats = vec![(0usize, 0usize, 0f64, 0usize, 0usize, 0usize); tops.len()];
        let (mut states, mut full_calls) = (0usize, 0usize);
        let decks = ["b_red", "b_blue", "b_yellow", "b_plasma", "b_checkered", "b_black"];
        for seed in 0..180u32 {
            let name = format!("PRVW{seed:04}");
            let deck = decks[seed as usize % decks.len()];
            let Ok(mut slot) = Slot::new(1, 0, &full_cfg, Some((&name, 8, deck)), None) else { continue };
            for s in 0..500 {
                let g = &slot.shadow.game;
                if g.gs.phase == Phase::SelectingHand && !g.gs.areas.jokers().is_empty() {
                    let b = Board::new(&slot.frame.view, g, &mut Encoder::new(), slot.rounds);
                    let salt = rng(slot.key ^ slot.steps as u64);
                    let (full, calls, _, _) = crate::candidates::build(g, &b, 64, 16, 0, salt, full_cfg.options).unwrap();
                    let full_plays = offered(&full);
                    let best = full_plays.iter().map(|p| p.1).fold(0f64, f64::max);
                    let mut top12: Vec<_> = full_plays.clone();
                    top12.sort_by(|a, b| b.1.total_cmp(&a.1));
                    top12.truncate(12);
                    states += 1;
                    full_calls += calls;
                    for (k, &top) in tops.iter().enumerate() {
                        let mut opts = full_cfg.options;
                        opts.exact_top = top;
                        let (part, calls, _, _) = crate::candidates::build(g, &b, 64, 16, 0, salt, opts).unwrap();
                        let plays = offered(&part);
                        let got = plays.iter().map(|p| p.1).fold(0f64, f64::max);
                        let st = &mut stats[k];
                        if got < best * (1. - 1e-9) {
                            st.0 += 1;
                            st.2 += got / best.max(1e-9);
                        }
                        st.1 += 1;
                        st.3 += top12.iter().filter(|t| plays.iter().any(|p| p.0 == t.0)).count();
                        st.4 += top12.len();
                        st.5 += calls;
                    }
                }
                let _ = s;
                let out = slot.step(drive(&slot), 0, &full_cfg).unwrap();
                if out.episode.is_some() {
                    break;
                }
            }
        }
        eprintln!("{states} hand decisions with jokers; full scoring: {:.0} engine calls each", full_calls as f64 / states.max(1) as f64);
        for (k, top) in tops.iter().enumerate() {
            let (lost, n, ratio, kept, total, calls) = stats[k];
            eprintln!(
                "exact_top {top:3}: best play lost in {lost} of {n} ({:.2}%), keeping {:.1}% of its score then; true top 12 offered {:.1}%; {:.0} engine calls each",
                100. * lost as f64 / n.max(1) as f64,
                100. * ratio / lost.max(1) as f64,
                100. * kept as f64 / total.max(1) as f64,
                calls as f64 / n.max(1) as f64
            );
        }
        assert!(states > 300, "only {states} hand decisions with jokers");
    }
}

#[cfg(test)]
mod ranking_audit {
    use super::preview_audit_driver::drive;
    use super::tape_tests::config;
    use super::*;

    /// Joker-blind against joker-aware ranking of the plays, on the same states: whether the
    /// true best play (every play scored exactly) is among the plays scored exactly. Run with
    /// `scripts/cargo_test.sh ranking_audit -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn joker_aware_ranking_keeps_the_best_play() {
        let cfg = config(false);
        let tops = [24usize, 48, 64];
        let decks = ["b_red", "b_blue", "b_yellow", "b_plasma", "b_checkered", "b_black"];
        let mut n = 0usize;
        let mut sums = vec![(0usize, 0usize, 0f64, 0f64, 0usize, 0usize, 0usize); tops.len()];
        let mut misses: Vec<String> = Vec::new();
        for seed in 0..180u32 {
            let name = format!("PRVW{seed:04}");
            let deck = decks[seed as usize % decks.len()];
            let Ok(mut slot) = Slot::new(1, 0, &cfg, Some((&name, 8, deck)), None) else { continue };
            for _ in 0..500 {
                let g = &slot.shadow.game;
                if g.gs.phase == Phase::SelectingHand && !g.gs.areas.jokers().is_empty() {
                    let b = Board::new(&slot.frame.view, g, &mut Encoder::new(), slot.rounds);
                    let salt = rng(slot.key ^ slot.steps as u64);
                    if let Some(a) = crate::candidates::ranking_audit(g, &b, &tops, salt) {
                        n += 1;
                        for (k, row) in a.rows.iter().enumerate() {
                            let s = &mut sums[k];
                            s.0 += usize::from(row.1);
                            s.1 += usize::from(row.2);
                            s.2 += row.3;
                            s.3 += row.4;
                            s.4 += row.5;
                            s.5 += row.6;
                            s.6 += row.7;
                            if row.0 == 48 && !row.2 && misses.len() < 25 {
                                let jokers: Vec<&str> = g.gs.areas.jokers().iter().map(|c| c.center.key()).collect();
                                misses.push(format!(
                                    "{deck} hand {} size {} best {:.0} kept {:.0}% jokers {:?}",
                                    a.best_hand, a.best_size, a.best_score, 100. * row.4, jokers
                                ));
                            }
                        }
                    }
                }
                let out = slot.step(drive(&slot), 0, &cfg).unwrap();
                if out.episode.is_some() {
                    break;
                }
            }
        }
        eprintln!("{n} hand decisions with jokers");
        for (k, top) in tops.iter().enumerate() {
            let s = sums[k];
            let f = |x: usize| 100. * x as f64 / n.max(1) as f64;
            eprintln!(
                "top {top}: best play scored exactly: blind {:.2}%, joker-aware {:.2}% | best scored / true best: blind {:.2}%, aware {:.2}% | true top 12 scored: blind {:.1}%, aware {:.1}% | aware scores {:.0} plays",
                f(s.0), f(s.1), 100. * s.2 / n.max(1) as f64, 100. * s.3 / n.max(1) as f64,
                100. * s.4 as f64 / (12 * n).max(1) as f64, 100. * s.5 as f64 / (12 * n).max(1) as f64, s.6 as f64 / n.max(1) as f64
            );
        }
        for m in &misses {
            eprintln!("  missed: {m}");
        }
        assert!(n > 300);
    }
}

#[cfg(test)]
mod special_start_tests {
    use super::*;

    fn cfg(share: f32, pool: &[&str]) -> Config {
        Config {
            stakes: vec![8],
            decks: vec!["b_red".into()],
            k: 64,
            budget: 16,
            max_steps: 1500,
            progress_reward_scale: 0.,
            options: Options {
                free_moves: false,
                exhaustive: true,
                lookahead: 2,
                discard_samples: 0,
                must_use: false,
                auto_order: true,
                order_choices: false,
                sell_what_if_shop_only: false,
                sell_what_if_boss_only: false,
                card_order: false,
                no_sales_between_rounds: true,
                money: true,
                special_witnesses: true,
                exact_top: 0,
                intended_discards: false,
            },
            practice: 0.,
            practice_min_ante: 5.,
            replay: 0.,
            replay_wins: 3,
            special_start: share,
            special_start_pool: pool.iter().map(|k| k.to_string()).collect(),
            tape: false,
            smods_s08: false,
            start_jokers: vec![],
            banned_jokers: vec![],
            hidden_draws: 0,
            hidden_blind: false,
        }
    }

    fn joker_keys(g: &Game) -> Vec<&'static str> {
        g.gs.areas.jokers().iter().map(|c| c.center.get().key).collect()
    }

    #[test]
    fn a_special_start_adds_one_joker_of_the_pool() {
        let cfg = cfg(1.0, &["j_mail", "j_castle"]);
        let mut seen = HashSet::new();
        for seq in 0..16 {
            let slot = Slot::new(7, seq, &cfg, None, None).unwrap();
            let keys = joker_keys(&slot.real);
            assert_eq!(keys.len(), 1, "run {seq} holds {keys:?}");
            assert!(["j_mail", "j_castle"].contains(&keys[0]));
            seen.insert(keys[0]);
        }
        assert_eq!(seen.len(), 2, "both jokers of the pool come up in 16 runs");
    }

    #[test]
    fn special_starts_come_at_their_share() {
        let cfg = cfg(0.3, &["j_mail"]);
        let with = (0..400).filter(|&seq| !joker_keys(&Slot::new(11, seq, &cfg, None, None).unwrap().real).is_empty()).count();
        let share = with as f64 / 400.;
        assert!((0.22..=0.38).contains(&share), "share {share}");
    }

    #[test]
    fn a_fixed_run_never_gets_a_special_start() {
        let cfg = cfg(1.0, &["j_mail"]);
        let slot = Slot::new(7, 0, &cfg, Some(("SPECIAL1", 8, "b_red")), None).unwrap();
        assert!(joker_keys(&slot.real).is_empty());
    }

    #[test]
    fn a_zero_share_adds_nothing() {
        let cfg = cfg(0., &["j_mail"]);
        assert!((0..64).all(|seq| joker_keys(&Slot::new(7, seq, &cfg, None, None).unwrap().real).is_empty()));
    }

    #[test]
    fn the_pool_is_checked_before_any_run() {
        assert!(validate_special_start(0., &[]).is_ok());
        assert!(validate_special_start(0.1, &["j_mail".into()]).is_ok());
        assert!(validate_special_start(0.1, &[]).unwrap_err().contains("special_start_pool"));
        assert!(validate_special_start(0.1, &["c_fool".into()]).unwrap_err().contains("must name jokers"));
        assert!(validate_special_start(1.5, &["j_mail".into()]).is_err());
        assert!(validate_special_start(f32::NAN, &["j_mail".into()]).is_err());
    }
}

#[cfg(test)]
mod s08_lane_tests {
    use super::*;
    use jackdaw_core::area::AreaId;
    use jackdaw_core::card::Suit;
    use jackdaw_env::action::ActionType;

    fn take(slot: &mut Slot, kind: ActionType, cfg: &Config) {
        let ix = slot.frame.options.iter().position(|c| c.a.action_type == kind).unwrap_or_else(|| panic!("{kind:?} is not offered"));
        let out = slot.step(ix, 0, cfg).unwrap();
        assert!(out.applied && !out.rebuild_error);
    }

    /// The mode switches the real run only: the shadow the policy reads stays vanilla.
    #[test]
    fn a_lane_with_the_mode_switches_only_the_real_run() {
        let mut cfg = tape_tests::config(true);
        for on in [false, true] {
            cfg.smods_s08 = on;
            let slot = Slot::new(1, 0, &cfg, Some(("S08LANE1", 8, "b_red")), None).unwrap();
            assert_eq!(slot.real.gs.smods_s08, on);
            assert!(!slot.shadow.game.gs.smods_s08);
        }
    }

    /// A lane given a Grim uses it: with the mode its Aces have Diamonds and Clubs swapped, and the
    /// tape replays on a fresh game with the mode to the same state (what real_replay does).
    #[test]
    fn a_grim_in_a_switched_lane_replays_on_a_switched_game() {
        let suits = |g: &Game, old: &[u32]| -> Vec<(u32, Suit)> {
            g.gs.areas.get(AreaId::Hand).iter().filter(|c| !old.contains(&c.sort_id)).map(|c| (c.sort_id, c.base.unwrap().suit)).collect()
        };
        let mut made = Vec::new();
        for on in [false, true] {
            let mut cfg = tape_tests::config(true);
            cfg.smods_s08 = on;
            let mut slot = Slot::new(1, 0, &cfg, Some(("S08LANE2", 8, "b_red")), None).unwrap();
            take(&mut slot, ActionType::SelectBlind, &cfg);
            let before_add = slot.tape.len();
            slot.real.debug_add(&AddSpec::new(AddKey::parse("c_grim").unwrap())).unwrap();
            slot.refresh(&cfg, &[], &Action::SelectBlind).unwrap();
            let old: Vec<u32> = slot.real.gs.areas.get(AreaId::Hand).iter().map(|c| c.sort_id).collect();
            take(&mut slot, ActionType::UseConsumable, &cfg);
            let mut new = suits(&slot.real, &old);
            new.sort();
            assert_eq!(new.len(), 2, "Grim makes two Aces");
            made.push(new);
            let (seed, stake, deck) = slot.run.clone().unwrap();
            let mut game = Game::new_run(&RunSpec {
                back: jackdaw_data::center_by_key(&deck).unwrap(),
                stake,
                seed,
                challenge: None,
            })
            .unwrap();
            game.gs.smods_s08 = on;
            for (i, a) in slot.tape.iter().enumerate() {
                if i == before_add {
                    game.debug_add(&AddSpec::new(AddKey::parse("c_grim").unwrap())).unwrap();
                }
                game.step(&Action::from_json(a).unwrap()).unwrap();
            }
            assert_eq!(game.player_view(7), slot.real.player_view(7), "mode {on}");
        }
        let swap = |s: Suit| match s {
            Suit::Diamonds => Suit::Clubs,
            Suit::Clubs => Suit::Diamonds,
            other => other,
        };
        let expected: Vec<(u32, Suit)> = made[0].iter().map(|&(id, s)| (id, swap(s))).collect();
        assert_eq!(made[1], expected);
    }
}

#[cfg(test)]
mod ban_tests {
    use super::*;

    /// The joker keys the shop offers over these seeds' runs: the first blind won by a direct write
    /// of the chips, then the shop restocked 40 times (the engine's `set {shop: true}`).
    fn shop_jokers_seen(cfg: &Config, seeds: &[&str]) -> std::collections::BTreeSet<String> {
        use jackdaw_core::debug::SetField;
        let mut seen = std::collections::BTreeSet::new();
        for seed in seeds {
            let slot = Slot::new(1, 0, cfg, Some((seed, 8, "b_red")), None).unwrap();
            let mut g = slot.real.clone();
            g.step(&Action::SelectBlind).unwrap();
            g.debug_set(SetField::Chips(1e12));
            g.step(&Action::PlayHand(vec![0])).unwrap();
            g.step(&Action::CashOut).unwrap();
            for _ in 0..40 {
                for c in g.gs.areas.shop_jokers().iter() {
                    let k = c.center().key;
                    if k.starts_with("j_") {
                        seen.insert(k.to_owned());
                    }
                }
                g.debug_restock_shop().unwrap();
            }
        }
        seen
    }

    /// Diagnostic (author 12-11): jokers named in `banned_jokers` never reach the shop, the way a
    /// challenge's banned cards never do; the same seeds without the list do offer them.
    #[test]
    fn banned_jokers_never_reach_the_shop() {
        let seeds = ["BAN00001", "BAN00002", "BAN00003", "BAN00004", "BAN00005", "BAN00006"];
        let open = shop_jokers_seen(&tape_tests::config(false), &seeds);
        let banned: Vec<String> = open.iter().take(6).cloned().collect();
        assert!(banned.len() >= 3, "the open runs offer too few jokers: {open:?}");
        let mut cfg = tape_tests::config(false);
        cfg.banned_jokers = banned.clone();
        let closed = shop_jokers_seen(&cfg, &seeds);
        assert!(!closed.is_empty(), "the banned runs offer no jokers at all");
        for k in &banned {
            assert!(!closed.contains(k), "{k} reached the shop");
        }
    }

    #[test]
    fn a_banned_name_that_is_not_a_joker_is_refused() {
        let mut cfg = tape_tests::config(false);
        cfg.banned_jokers = vec!["c_fool".into()];
        assert!(Slot::new(1, 0, &cfg, Some(("BAN00001", 8, "b_red")), None).is_err());
    }
}
