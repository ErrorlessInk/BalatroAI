//! A joker-aware estimate of every enumerated play, for choosing which plays are scored exactly
//! (`Options::exact_top`). The author (12-01): "我希望预览能考虑到小丑再给48个选项".
//!
//! A few plays are scored exactly by the engine with the scoring trace on (`trace.rs`): every
//! single card, and one play of each hand type and size that occurs (the best by the joker-blind
//! estimate). Each event of a trace says which card it belongs to and which card it acts on, so
//! what a card adds when it scores (its chips, an enhancement, an edition, every joker effect
//! that lands on it, retriggers included), what a card adds while it is held (Steel, Baron,
//! Raised Fist), and what the jokers add by themselves for that hand type and size can be read
//! off. A play's estimate puts them together the way the game scores:
//!
//!     chips = base + jokers' chips + chips of its scoring cards (+ of its held cards)
//!     mult  = ((base + adds of its scoring and held cards) * their multipliers + jokers' adds) * jokers' multipliers
//!
//! and is scaled so that the play of the same hand type and size that was scored exactly comes
//! out at its exact score (what the parts leave out, like the order inside a hand, is then
//! carried by the calibration). A card whose own effect the boss hides from a single play (The
//! Psychic) takes it from any probe it scored in, and a card no probe shows falls back to its
//! rank's chips. Plasma Deck balances chips and mult at the end. Two jokers act on which cards
//! stay in hand, so a probe cannot show what they do for another play: Raised Fist (twice the
//! rank of the lowest held card as Mult) and Blackboard (x Mult when every held card is a Spade
//! or a Club) are worked out for each play by the engine's own rules (`joker/batch_c.rs`,
//! `batch_b.rs`). All on clones of the public reconstruction: nothing hidden is read.
use super::*;
use jackdaw_core::trace::{PlayTrace, ScoreKind};
use std::collections::HashMap;

/// What a card adds when it scores, or while it is held.
#[derive(Clone, Copy, Debug)]
struct Part {
    chips: f64,
    mult: f64,
    x: f64,
}
impl Default for Part {
    fn default() -> Self {
        Part { chips: 0., mult: 0., x: 1. }
    }
}

/// One play of a hand type and size, scored exactly: its base (after the boss), what the
/// jokers add by themselves, its exact total and the model's value for it (the calibration).
#[derive(Clone, Copy, Debug)]
struct Representative {
    base_chips: f64,
    base_mult: f64,
    joker: Part,
    scale: f64,
}

/// What the two held-card jokers need to know about a hand card.
#[derive(Clone, Copy, Debug)]
struct Held {
    id: Option<u8>,
    nominal: f64,
    stone: bool,
    debuff: bool,
    black: bool,
}

pub(crate) struct ScoreModel {
    cards: Vec<Held>,
    fist: f64,
    board: usize,
    board_x: f64,
    scoring: Vec<Option<Part>>,
    held: Vec<Option<Part>>,
    fallback_chips: Vec<f64>,
    reps: HashMap<(u8, usize), Representative>,
    plasma: bool,
    /// The low-endpoint outcomes of the probes, by selection (they are exact scores).
    pub(crate) probed: HashMap<Selection, (f64, f64)>,
}

/// An exactly scored play with its trace, at the low roll endpoint (the previews' bound).
fn probe(g: &Game, sel: &Selection) -> Option<((f64, f64), PlayTrace)> {
    let mut trial = g.clone();
    trial.set_roll_bound(Some(RollBound::Low));
    trial.set_record_scoring(true);
    let score = trial.score_play_in_place(&Action::PlayHand(sel.to_vec())).ok()??;
    let trace = trial.last_play()?.clone();
    Some(((score.total, score.dollars), trace))
}

impl ScoreModel {
    pub(crate) fn build(g: &Game, common: &[(Selection, Summary)], fallback_chips: &[f32]) -> ScoreModel {
        let hand = g.gs.areas.hand();
        let n = hand.len();
        let ids: Vec<u32> = hand.iter().map(|c| c.sort_id).collect();
        let index = |id: Option<u32>| id.and_then(|id| ids.iter().position(|&x| x == id));
        let smeared = g.has_joker_center(jackdaw_data::centers::J_SMEARED);
        let cards: Vec<Held> = hand
            .iter()
            .map(|c| Held {
                id: c.base.as_ref().map(|b| b.id()),
                nominal: c.base.as_ref().map_or(0., |b| b.nominal()),
                stone: c.is_stone(),
                debuff: c.debuff,
                black: c.is_suit(jackdaw_core::card::Suit::Clubs, false, true, smeared) == Some(true)
                    || c.is_suit(jackdaw_core::card::Suit::Spades, false, true, smeared) == Some(true),
            })
            .collect();
        let live = |center| g.gs.areas.jokers().iter().filter(|c| c.center == center && !c.debuff).map(|c| c.sort_id).collect::<Vec<u32>>();
        let fists = live(jackdaw_data::centers::J_RAISED_FIST);
        let boards = live(jackdaw_data::centers::J_BLACKBOARD);
        let special: Vec<u32> = fists.iter().chain(&boards).copied().collect();
        let mut model = ScoreModel {
            cards,
            fist: fists.len() as f64,
            board: boards.len(),
            board_x: 3.,
            scoring: vec![None; n],
            held: vec![None; n],
            fallback_chips: (0..n).map(|i| f64::from(fallback_chips.get(i).copied().unwrap_or(0.))).collect(),
            reps: HashMap::new(),
            plasma: g.gs.back == jackdaw_data::centers::B_PLASMA,
            probed: HashMap::new(),
        };
        // Which plays to probe: every single card, and per (hand type, size) the best one by
        // the joker-blind estimate.
        let mut singles: Vec<usize> = Vec::new();
        let mut best: HashMap<(u8, usize), usize> = HashMap::new();
        for (j, (sel, s)) in common.iter().enumerate() {
            if sel.len() == 0 || s.scoring_bits == 0 {
                continue;
            }
            if sel.len() == 1 {
                singles.push(j);
            }
            let key = (s.hand, sel.len());
            if best.get(&key).is_none_or(|&b| s.estimate > common[b].1.estimate) {
                best.insert(key, j);
            }
        }
        let mut traces: Vec<(usize, (f64, f64), PlayTrace)> = Vec::new();
        let mut todo: Vec<usize> = singles.clone();
        todo.extend(best.values().copied().filter(|j| !singles.contains(j)));
        for &j in &todo {
            let sel = &common[j].0;
            if let Some((outcome, trace)) = probe(g, sel) {
                model.probed.insert(*sel, outcome);
                traces.push((j, outcome, trace));
            }
        }
        // What every card adds, from the probes: as a scoring card (a single card's own probe
        // first), and as a held card.
        let read = |trace: &PlayTrace, sel: &Selection, s: &Summary| -> (HashMap<usize, Part>, HashMap<usize, Part>, Part, f64, f64, bool) {
            let ix = sel.as_slice();
            let scoring: Vec<usize> = ix.iter().enumerate().filter(|(k, _)| s.scoring_bits & (1 << k) != 0).map(|(_, &i)| i as usize).collect();
            let played: Vec<usize> = ix.iter().map(|&i| i as usize).collect();
            let mut cards: HashMap<usize, Part> = HashMap::new();
            let mut held: HashMap<usize, Part> = HashMap::new();
            let mut joker = Part::default();
            let (mut base_chips, mut base_mult, mut based, mut allowed) = (0., 0., false, true);
            for e in &trace.events {
                if e.kind == ScoreKind::NotAllowed {
                    allowed = false;
                }
                if e.kind.sets_score() {
                    if !based && e.kind != ScoreKind::Plasma {
                        base_chips = e.hand_chips;
                        base_mult = e.hand_mult;
                    }
                    continue;
                }
                based = true;
                if matches!(e.kind, ScoreKind::Retrigger | ScoreKind::Debuffed | ScoreKind::Destroyed) {
                    continue;
                }
                if e.card.is_some_and(|id| special.contains(&id)) {
                    continue;
                }
                let subject = index(e.target).or_else(|| index(e.card));
                let part = match subject {
                    Some(i) if scoring.contains(&i) => cards.entry(i).or_default(),
                    Some(i) if !played.contains(&i) => held.entry(i).or_default(),
                    Some(_) => continue,
                    None => &mut joker,
                };
                part.chips += e.chips.unwrap_or(0.);
                part.mult += e.mult.unwrap_or(0.);
                part.x *= e.x_mult.unwrap_or(1.);
            }
            (cards, held, joker, base_chips, base_mult, allowed)
        };
        for (_, _, trace) in &traces {
            if let Some(x) = trace.events.iter().find(|e| e.card.is_some_and(|id| boards.contains(&id))).and_then(|e| e.x_mult) {
                model.board_x = x;
            }
        }
        let mut from_any: Vec<Option<Part>> = vec![None; n];
        for (j, _, trace) in &traces {
            let (sel, s) = &common[*j];
            let (cards, held, _, _, _, allowed) = read(trace, sel, s);
            if !allowed {
                continue;
            }
            for (i, part) in cards {
                if sel.len() == 1 {
                    model.scoring[i] = Some(part);
                } else if from_any[i].is_none() {
                    from_any[i] = Some(part);
                }
            }
            for (i, part) in held {
                if model.held[i].is_none() {
                    model.held[i] = Some(part);
                }
            }
        }
        for i in 0..n {
            if model.scoring[i].is_none() {
                model.scoring[i] = from_any[i];
            }
        }
        // Each representative: its base and the jokers' own part, and the calibration.
        for (&key, &j) in &best {
            let Some((_, outcome, trace)) = traces.iter().find(|(k, _, _)| *k == j) else { continue };
            let (sel, s) = &common[j];
            let (_, _, joker, base_chips, base_mult, allowed) = read(trace, sel, s);
            let mut rep = Representative { base_chips, base_mult, joker, scale: 1. };
            if allowed {
                let raw = model.raw(&rep, sel, s);
                if raw > 0. && outcome.0 > 0. {
                    rep.scale = outcome.0 / raw;
                }
            } else {
                rep.scale = 0.;
            }
            model.reps.insert(key, rep);
        }
        model
    }

    /// The parts put together, before the calibration.
    fn raw(&self, rep: &Representative, sel: &Selection, s: &Summary) -> f64 {
        let ix = sel.as_slice();
        let mut chips = rep.base_chips + rep.joker.chips;
        let mut add = rep.base_mult;
        let mut x = 1.;
        for (k, &i) in ix.iter().enumerate() {
            if s.scoring_bits & (1 << k) == 0 {
                continue;
            }
            let i = i as usize;
            match self.scoring.get(i).copied().flatten() {
                Some(p) => {
                    chips += p.chips;
                    add += p.mult;
                    x *= p.x;
                }
                None => chips += self.fallback_chips.get(i).copied().unwrap_or(0.),
            }
        }
        for (i, held) in self.held.iter().enumerate() {
            if ix.contains(&(i as u8)) {
                continue;
            }
            if let Some(p) = held {
                chips += p.chips;
                add += p.mult;
                x *= p.x;
            }
        }
        let held: Vec<usize> = (0..self.cards.len()).filter(|&i| !ix.contains(&(i as u8))).collect();
        if self.fist > 0. {
            // The lowest held rank (the last of equal ones), Stone Cards left out.
            let mut low: Option<usize> = None;
            for &i in &held {
                let c = &self.cards[i];
                if let Some(id) = c.id.filter(|_| !c.stone) {
                    if low.is_none_or(|l| self.cards[l].id.unwrap_or(15) >= id) {
                        low = Some(i);
                    }
                }
            }
            if let Some(l) = low.filter(|&l| !self.cards[l].debuff) {
                add += self.fist * 2. * self.cards[l].nominal;
            }
        }
        let mut joker_x = rep.joker.x;
        if self.board > 0 && held.iter().all(|&i| self.cards[i].black) {
            joker_x *= self.board_x.powi(self.board as i32);
        }
        let mult = (add * x + rep.joker.mult) * joker_x;
        let total = if self.plasma {
            let m = (chips + mult) / 2.;
            m * m
        } else {
            chips * mult
        };
        total.max(0.)
    }

    /// The joker-aware estimate of a play's low-endpoint score (None: no play of its hand type
    /// and size was probed).
    pub(crate) fn estimate(&self, sel: &Selection, s: &Summary) -> Option<f64> {
        if let Some(&(total, _)) = self.probed.get(sel) {
            return Some(total);
        }
        let rep = self.reps.get(&(s.hand, sel.len()))?;
        Some(rep.scale * self.raw(rep, sel, s))
    }
}
