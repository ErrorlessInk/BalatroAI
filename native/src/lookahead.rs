//! Public "what would this do to my build" arithmetic for run-level decisions.
//!
//! Everything here runs on clones of the independent public reconstruction (the shadow
//! game). The shadow's hidden order, shop and RNG are guesses that never see the real
//! run, so a consequence computed here is the same kind of public preview as the play
//! score: exact engine rules applied to public state plus independently sampled hands.
//!
//! Strength of a build = the best single-hand score it reaches on hands sampled uniformly
//! from the public remaining cards, measured against the next blind it has to beat. A
//! what-if applies one offered action to a clone, walks the clone to its next hand
//! decision with fixed default actions (leave the shop, select the blind, cash out, skip
//! a pack) and measures strength there with the same sampled card slots, so differences
//! between candidates are paired. It is a one-blind, best-hand estimate: it does not
//! model discards, money, future shops or later blinds, and is not a win probability.

use crate::candidates::{mix, selections, value};
use jackdaw_core::{
    action::Action,
    game::Game,
    hand_eval::{get_poker_hand_info, EvalCard, EvalFlags},
    rng::RollBound,
    state::Phase,
};
use jackdaw_env::action::Selection;

#[derive(Clone, Copy, Default, Debug)]
pub struct Strength {
    /// Mean over samples of ln(1 + best hand score).
    pub log_score: f32,
    /// Mean of ln((best + 1) / remaining requirement), one hand, clamped to [-6, 3].
    pub cover_one: f32,
    /// The same with every remaining hand scoring the best hand, clamped to [-6, 3].
    pub cover_all: f32,
    /// Share of samples whose best hand times the hands left reaches the requirement.
    pub clear: f32,
}

impl Strength {
    /// Five global features: valid flag, scaled score, both coverages, clear share.
    pub fn features(self) -> [f32; 5] {
        [
            1.,
            self.log_score / 12.,
            self.cover_one / 4.,
            self.cover_all / 4.,
            self.clear,
        ]
    }
}

/// Walk a clone to its next hand decision. False when the run ends or cannot continue.
/// With `shelter` (the automatic joker order is on) a Ceremonial Dagger is first put where
/// it destroys nothing, as the real run does unless the policy chose otherwise.
pub fn advance(g: &mut Game, shelter: bool) -> bool {
    let _timer = crate::prof::scope(crate::prof::ADVANCE);
    for _ in 0..8 {
        let action = match g.gs.phase {
            Phase::SelectingHand => return true,
            Phase::Shop => Action::NextRound,
            Phase::BlindSelect => {
                if shelter {
                    for drag in crate::order::shelter(g) {
                        if g.step_in_place(&drag).is_err() {
                            break;
                        }
                    }
                }
                Action::SelectBlind
            }
            Phase::RoundEval => Action::CashOut,
            Phase::PackOpening => Action::SkipPack,
            Phase::GameOver => return false,
        };
        if g.step_in_place(&action).is_err() {
            return false;
        }
    }
    g.gs.phase == Phase::SelectingHand
}

/// Everything the play shortlist of one hand depends on. No joker effect enters it: only
/// the cards' evaluation views, the two hand-forming flags, the hand levels, a forced
/// card and the enumeration salt. Two equal keys therefore have the same shortlist.
#[derive(Clone, PartialEq)]
struct ShortlistKey {
    cards: Vec<EvalCard>,
    flags: EvalFlags,
    levels: Vec<(f64, f64)>,
    forced: Option<usize>,
    salt: u64,
}

/// Shortlists already computed while building one frame. The baseline and most what-if
/// rows of a frame look at the same sampled hands with the same levels (selling or buying
/// a joker changes neither), so they share the classification pass. Reuse requires an
/// equal key, so results are identical to recomputing.
#[derive(Default)]
pub struct Memo {
    /// The key, its shortlist, and how many of its first plays are the best of a hand type.
    entries: Vec<(ShortlistKey, Vec<Selection>, usize)>,
}

/// The plays worth scoring exactly: the best of each hand type, each size and the overall
/// top few by base chips x mult, in a fixed order without repeats. The best of each hand
/// type come first; their number is returned with the list.
fn shortlist(key: &ShortlistKey) -> (Vec<Selection>, usize) {
    let eval = &key.cards;
    let mut by_class: [Option<(f32, Selection)>; 12] = [None; 12];
    let mut by_size: [Option<(f32, Selection)>; 6] = [None; 6];
    let mut top: [Option<(f32, Selection)>; 3] = [None; 3];
    for sel in selections(eval.len(), 1, 5, key.forced, key.salt) {
        let ix = sel.as_slice();
        if ix.is_empty() {
            continue;
        }
        let mut cards = [eval[ix[0] as usize]; 5];
        for (out, &i) in cards.iter_mut().zip(ix) {
            *out = eval[i as usize];
        }
        let info = get_poker_hand_info(&cards[..ix.len()], key.flags);
        let Some(kind) = info.hand else {
            continue;
        };
        let (level_chips, level_mult) = key.levels[kind.index()];
        let mut chips = level_chips;
        for &pos in info.scoring.as_slice() {
            chips += cards[pos as usize].nominal;
        }
        // Fewer cards win ties, which keeps held-in-hand effects and small-hand jokers.
        let estimate = (chips.max(0.) * level_mult.max(0.)) as f32 - 0.01 * ix.len() as f32;
        let better = |slot: &Option<(f32, Selection)>| slot.is_none_or(|(e, _)| estimate > e);
        if better(&by_class[kind.index()]) {
            by_class[kind.index()] = Some((estimate, sel));
        }
        if better(&by_size[ix.len()]) {
            by_size[ix.len()] = Some((estimate, sel));
        }
        if let Some(worst) = (0..top.len()).min_by(|&a, &b| {
            let key = |i: usize| top[i].map_or(f32::NEG_INFINITY, |(e, _)| e);
            key(a).total_cmp(&key(b))
        }) {
            if better(&top[worst]) {
                top[worst] = Some((estimate, sel));
            }
        }
    }
    let classes = by_class.iter().flatten().count();
    let mut seen: Vec<Selection> = Vec::with_capacity(21);
    for (_, sel) in by_class.into_iter().chain(by_size).chain(top).flatten() {
        if !seen.contains(&sel) {
            seen.push(sel);
        }
    }
    (seen, classes)
}

/// Best low-endpoint score of the current hand. Every selection is classified with the
/// engine's poker evaluation; the best of each hand type, each size and the overall top
/// few by base chips x mult are then scored exactly by the engine on clones.
pub fn best_play(g: &Game, salt: u64, memo: &mut Memo) -> f64 {
    best_selection(g, salt, memo).map_or(0., |(_, score)| score.max(0.))
}

/// The place in `memo` of the shortlist of the hand `g` holds; None when no hand can be played.
fn listed(g: &Game, salt: u64, memo: &mut Memo) -> Option<usize> {
    let hand = g.gs.areas.hand();
    let n = hand.len();
    if n == 0 || g.gs.current_round.hands_left <= 0. {
        return None;
    }
    let key = ShortlistKey {
        // One card at a time: the batch evaluator holds at most sixteen cards, a hand can hold more.
        cards: hand
            .iter()
            .map(|c| g.eval_cards(std::iter::once(c))[0])
            .collect(),
        flags: g.eval_flags(),
        levels: g.gs.hands.iter().map(|level| (level.chips, level.mult)).collect(),
        forced: hand.iter().position(|c| c.ability.forced_selection),
        salt,
    };
    let found = memo.entries.iter().position(|(known, ..)| *known == key);
    Some(found.unwrap_or_else(|| {
        let (plays, classes) = shortlist(&key);
        memo.entries.push((key, plays, classes));
        memo.entries.len() - 1
    }))
}

/// The best play of each hand type the hand of `g` can form (by base chips x mult), in
/// hand-type order: the plays on which a joker that waits for a hand type shows what it does.
pub fn by_hand_type(g: &Game, salt: u64, memo: &mut Memo) -> Vec<Selection> {
    listed(g, salt, memo).map_or_else(Vec::new, |index| {
        let (_, plays, classes) = &memo.entries[index];
        plays[..*classes].to_vec()
    })
}

/// The play behind [`best_play`] together with its score (the first one on a tie).
pub fn best_selection(g: &Game, salt: u64, memo: &mut Memo) -> Option<(Selection, f64)> {
    let _timer = crate::prof::scope(crate::prof::BEST_PLAY);
    let index = listed(g, salt, memo)?;
    let _exact_timer = crate::prof::scope(crate::prof::EXACT);
    let mut best: Option<(Selection, f64)> = None;
    for sel in &memo.entries[index].1 {
        if let Some(score) = value(g, &Action::PlayHand(sel.to_vec()), RollBound::Low) {
            if score.is_finite() && best.is_none_or(|(_, top)| score > top) {
                best = Some((*sel, score));
            }
        }
    }
    best
}

fn summarize(scores: &[f64], need: f64, hands: f64) -> Option<Strength> {
    if scores.is_empty() {
        return None;
    }
    let n = scores.len() as f32;
    let mut out = Strength::default();
    for &score in scores {
        out.log_score += (score.ln_1p() as f32).min(80.) / n;
        out.cover_one += (((score + 1.) / need).ln() as f32).clamp(-6., 3.) / n;
        out.cover_all += (((score * hands + 1.) / need).ln() as f32).clamp(-6., 3.) / n;
        out.clear += f32::from(score * hands >= need) / n;
    }
    Some(out)
}

fn requirement(g: &Game) -> (f64, f64) {
    let need = g
        .gs
        .blind
        .as_ref()
        .map_or(1., |b| (b.chips - g.gs.chips).max(1.));
    (need, g.gs.current_round.hands_left.max(1.))
}

/// Strength at a hand decision over hands resampled from the public remaining cards.
/// Sample `s` always takes the same slots of the id-sorted pool, pairing candidates.
pub fn strength(g: &Game, samples: usize, salt: u64, memo: &mut Memo) -> Option<Strength> {
    if g.gs.phase != Phase::SelectingHand || samples == 0 {
        return None;
    }
    let _timer = crate::prof::scope(crate::prof::STRENGTH);
    let size = g.gs.areas.hand().len();
    let mut pool: Vec<u32> = g
        .gs
        .areas
        .hand()
        .iter()
        .chain(g.gs.areas.deck().iter())
        .map(|c| c.sort_id)
        .collect();
    if size == 0 || pool.len() < size {
        return None;
    }
    pool.sort_unstable();
    let (need, hands) = requirement(g);
    let mut scores = Vec::with_capacity(samples);
    let mut order: Vec<usize> = Vec::with_capacity(pool.len());
    for s in 0..samples {
        order.clear();
        order.extend(0..pool.len());
        let mut x = mix(salt ^ (s as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
        for j in 0..size {
            x = mix(x.wrapping_add(17));
            let pick = j + x as usize % (pool.len() - j);
            order.swap(j, pick);
        }
        let ids: Vec<u32> = order[..size].iter().map(|&i| pool[i]).collect();
        let mut trial = { let _c = crate::prof::scope(crate::prof::CLONE); g.clone() };
        if trial.debug_set_hand(&ids).is_err() {
            continue;
        }
        scores.push(best_play(&trial, salt, memo));
    }
    summarize(&scores, need, hands)
}

/// Strength on the current hand only (a hand-phase decision keeps its actual cards).
pub fn strength_now(g: &Game, salt: u64, memo: &mut Memo) -> Option<Strength> {
    if g.gs.phase != Phase::SelectingHand {
        return None;
    }
    let (need, hands) = requirement(g);
    summarize(&[best_play(g, salt, memo)], need, hands)
}

/// A lookahead works on throwaway clones. If the engine panics on a reconstruction it was
/// never meant to reach, the consequence is unknown: report no estimate, keep the batch.
fn guarded(f: impl FnOnce() -> Option<Strength>) -> Option<Strength> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .ok()
        .flatten()
        .filter(|s| {
            s.log_score.is_finite()
                && s.cover_one.is_finite()
                && s.cover_all.is_finite()
                && s.clear.is_finite()
        })
}

/// What the round the run is in pays from this hand decision to the next shop, counted from
/// the money held now: the cash-out (blind reward, hands left, interest, the jokers that pay
/// at the end of a round) less what the end of the round takes (rent). Measured by ending
/// the round at once on a clone: the score is set past any requirement, one card is played
/// and the cash-out is read, all at the low roll endpoint. The one card is the same before
/// and after a run-level action, so what it pays by itself cancels in a difference.
/// None outside a hand decision, or when the engine refuses a step.
/// The first discard of a round for the jokers that pay for discards (12-01, the author: what the
/// special jokers are worth has to show when they are bought; option `intended_discards`):
/// Hit the Road's Jacks, Mail-In Rebate's rank and Castle's suit of the round, Faceless Joker's
/// face cards (three or more), at most five; with none of these, Trading Card's single card if
/// no card was discarded yet this round. Done on a clone at a hand decision, before the round's
/// income and the build's strength are measured, so what these jokers pay shows in the money
/// and consequence columns. A build without them, a face-down card, or no discard left: nothing.
pub fn intended_discard(g: &mut Game) {
    use jackdaw_core::card::Facing;
    use jackdaw_data::centers;
    if g.gs.phase != Phase::SelectingHand || g.gs.current_round.discards_left < 1. {
        return;
    }
    let road = g.has_joker_center(centers::J_HIT_THE_ROAD);
    let mail = g.has_joker_center(centers::J_MAIL);
    let castle = g.has_joker_center(centers::J_CASTLE);
    let faceless = g.has_joker_center(centers::J_FACELESS);
    let trading = g.has_joker_center(centers::J_TRADING);
    if !(road || mail || castle || faceless || trading) {
        return;
    }
    let pareidolia = g.has_joker_center(centers::J_PAREIDOLIA);
    let cr = &g.gs.current_round;
    let mut pick: Vec<usize> = Vec::new();
    let mut faces: Vec<usize> = Vec::new();
    let mut lowest: Option<(u8, usize)> = None;
    for (i, c) in g.gs.areas.hand().iter().enumerate() {
        if c.facing == Facing::Back || c.ability.forced_selection {
            continue;
        }
        let Some(b) = c.base.as_ref().filter(|_| !c.is_stone()) else { continue };
        let id = b.value.id();
        if lowest.is_none_or(|(r, _)| id < r) {
            lowest = Some((id, i));
        }
        if pareidolia || (11..=13).contains(&id) {
            faces.push(i);
        }
        if (road && id == 11) || (mail && b.value == cr.mail_card) || (castle && b.suit == cr.castle_card) {
            pick.push(i);
        }
    }
    if faceless && faces.len() >= 3 {
        for i in faces {
            if !pick.contains(&i) {
                pick.push(i);
            }
        }
    }
    pick.sort_unstable();
    pick.truncate(5);
    if pick.is_empty() && trading && cr.discards_used == 0. {
        if let Some((_, i)) = lowest {
            pick.push(i);
        }
    }
    if pick.is_empty() {
        return;
    }
    let mut t = { let _c = crate::prof::scope(crate::prof::CLONE); g.clone() };
    if t.step_in_place(&Action::Discard(pick)).is_ok() && t.gs.phase == Phase::SelectingHand {
        *g = t;
    }
}

fn round_income(at_hand: &Game, intended: bool) -> Option<f64> {
    if at_hand.gs.phase != Phase::SelectingHand {
        return None;
    }
    let mut g = { let _c = crate::prof::scope(crate::prof::CLONE); at_hand.clone() };
    g.set_roll_bound(Some(RollBound::Low));
    let held = g.gs.dollars;
    if intended {
        intended_discard(&mut g);
    }
    let hand = g.gs.areas.hand();
    if hand.len() == 0 {
        return None;
    }
    // Cerulean Bell forces one card into every play.
    let card = hand.iter().position(|c| c.ability.forced_selection).unwrap_or(0);
    g.debug_set(jackdaw_core::debug::SetField::Chips(1e30));
    g.step_in_place(&Action::PlayHand(vec![card])).ok()?;
    if g.gs.phase != Phase::RoundEval {
        return None;
    }
    // What the Cash Out button will pay is on the screen now. Taking it would only add it
    // to the money (shop.rs:30), and would roll the next shop for nothing.
    Some(g.gs.dollars + g.gs.sim.pending_cashout - held).filter(|x| x.is_finite())
}

/// [`round_income`] of the build as it stands, after the same walk to the next hand decision
/// as [`baseline`] (`on_current_hand`: the hand the run is in). Never panics.
pub fn income_now(g: &Game, on_current_hand: bool, shelter: bool, intended: bool) -> Option<f64> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut trial = { let _c = crate::prof::scope(crate::prof::CLONE); g.clone() };
        trial.set_roll_bound(Some(RollBound::Low));
        if !on_current_hand && !advance(&mut trial, shelter) {
            return None;
        }
        round_income(&trial, intended && !on_current_hand)
    }))
    .ok()
    .flatten()
}

/// [`strength_now`], never panicking.
pub fn current(g: &Game, salt: u64, memo: &mut Memo) -> Option<Strength> {
    guarded(|| strength_now(g, salt, memo))
}

/// Whether the jokers of `trial`, which were those of `g` before something was done, have to
/// be arranged again before the build is measured: one was gained, or one moved. When jokers
/// only went (a sale) and the rest stand as they stood, a sorted row is still sorted, and
/// arranging again matters only to a copying joker, whose target may be the one that went.
/// (Most what-if rows of a shop are sales: arranging after every one cost a fifth more
/// environment time for nothing.)
pub(crate) fn needs_arranging(g: &Game, trial: &Game) -> bool {
    let ids = |game: &Game| -> Vec<u32> { game.gs.areas.jokers().iter().map(|c| c.sort_id).collect() };
    let (before, after) = (ids(g), ids(trial));
    if before == after {
        return false;
    }
    let mut rest = before.iter();
    let only_gone = after.iter().all(|id| rest.any(|kept| kept == id));
    !only_gone || crate::order::holds_a_copier(trial)
}

/// Strength of the present build at its next hand decision, taking no optional action.
/// With `arrange` (the automatic joker order is on) it is measured as the run will play it:
/// when the walk to the hand moved a joker (a Dagger put where it eats nothing), the lane
/// arranges again at the hand, and so does this.
pub fn baseline(
    g: &Game,
    samples: usize,
    salt: u64,
    arrange: bool,
    memo: &mut Memo,
    intended: bool,
) -> Option<Strength> {
    guarded(|| {
        let mut trial = { let _c = crate::prof::scope(crate::prof::CLONE); g.clone() };
        trial.set_roll_bound(Some(RollBound::Low));
        if !advance(&mut trial, arrange) {
            return None;
        }
        if arrange && needs_arranging(g, &trial) {
            crate::order::arrange(&mut trial, salt);
        }
        if intended {
            intended_discard(&mut trial);
        }
        strength(&trial, samples, salt, memo)
    })
}

/// Strength of the next hand after a discard, by sampling the refill.
///
/// The discard itself is executed by the engine on a clone, so discard-triggered effects
/// apply. The cards that clone happened to draw are one guess of the shadow; every sample
/// replaces them with a uniform draw from the cards the public deck view still holds
/// (the drawn cards plus the remaining pile), keeping the kept cards fixed. This is a
/// one-step sampled expectation over public information, not a search over later hands.
pub fn after_discard(
    g: &Game,
    action: &Action,
    samples: usize,
    salt: u64,
    memo: &mut Memo,
) -> Option<Strength> {
    guarded(|| {
        if g.gs.phase != Phase::SelectingHand || samples == 0 {
            return None;
        }
        let Action::Discard(selected) = action else {
            return None;
        };
        let before: Vec<u32> = g.gs.areas.hand().iter().map(|c| c.sort_id).collect();
        let kept: Vec<u32> = before
            .iter()
            .enumerate()
            .filter(|(i, _)| !selected.contains(i))
            .map(|(_, id)| *id)
            .collect();
        let mut trial = { let _c = crate::prof::scope(crate::prof::CLONE); g.clone() };
        trial.set_roll_bound(Some(RollBound::Low));
        trial.step_in_place(action).ok()?;
        if trial.gs.phase != Phase::SelectingHand {
            return None;
        }
        let hand: Vec<u32> = trial.gs.areas.hand().iter().map(|c| c.sort_id).collect();
        // Kept cards that are still held (a discard effect may have destroyed one).
        let fixed: Vec<u32> = hand.iter().copied().filter(|id| kept.contains(id)).collect();
        let drawn = hand.len() - fixed.len();
        let mut pool: Vec<u32> = hand
            .iter()
            .copied()
            .filter(|id| !kept.contains(id))
            .chain(trial.gs.areas.deck().iter().map(|c| c.sort_id))
            .collect();
        pool.sort_unstable();
        let (need, hands) = requirement(&trial);
        let mut scores = Vec::with_capacity(samples);
        let mut order: Vec<usize> = Vec::with_capacity(pool.len());
        for s in 0..samples {
            let mut ids = fixed.clone();
            if drawn > 0 {
                order.clear();
                order.extend(0..pool.len());
                let mut x = mix(salt ^ (s as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
                for j in 0..drawn {
                    x = mix(x.wrapping_add(17));
                    let pick = j + x as usize % (pool.len() - j);
                    order.swap(j, pick);
                }
                ids.extend(order[..drawn].iter().map(|&i| pool[i]));
            }
            let mut sample = { let _c = crate::prof::scope(crate::prof::CLONE); trial.clone() };
            if sample.debug_set_hand(&ids).is_err() {
                continue;
            }
            scores.push(best_play(&sample, salt, memo));
        }
        summarize(&scores, need, hands)
    })
}

/// Strength after taking `action` first, with the free joker drags `before` it when the
/// candidate carries any. `on_current_hand` keeps a hand decision's cards.
/// With `arrange` (the automatic joker order is on) a build whose jokers changed (one
/// gained, sold, fed to the Dagger, or moved on the way to the hand) is measured in the order
/// the real run would then give it, not as the action happened to leave them.
pub fn what_if(
    g: &Game,
    before: &[Action],
    action: &Action,
    samples: usize,
    salt: u64,
    on_current_hand: bool,
    arrange: bool,
    memo: &mut Memo,
) -> Option<Strength> {
    what_if_paid(g, before, action, samples, salt, on_current_hand, arrange, false, memo, false).0
}

/// [`what_if`], and with `money` the income of the round the build then plays
/// ([`round_income`]), measured on the same clone at its hand decision.
#[allow(clippy::too_many_arguments)]
pub fn what_if_paid(
    g: &Game,
    before: &[Action],
    action: &Action,
    samples: usize,
    salt: u64,
    on_current_hand: bool,
    arrange: bool,
    money: bool,
    memo: &mut Memo,
    intended: bool,
) -> (Option<Strength>, Option<f64>) {
    let mut income = None;
    let strength = guarded(|| {
        let mut trial = { let _c = crate::prof::scope(crate::prof::CLONE); g.clone() };
        trial.set_roll_bound(Some(RollBound::Low));
        for drag in before {
            trial.step_in_place(drag).ok()?;
        }
        trial.step_in_place(action).ok()?;
        if on_current_hand {
            if arrange && needs_arranging(g, &trial) {
                crate::order::arrange(&mut trial, salt);
            }
            if money {
                income = round_income(&trial, false);
            }
            return strength_now(&trial, salt, memo);
        }
        if !advance(&mut trial, arrange) {
            return None;
        }
        if arrange && needs_arranging(g, &trial) {
            crate::order::arrange(&mut trial, salt);
        }
        if money {
            income = round_income(&trial, intended);
        }
        if intended {
            intended_discard(&mut trial);
        }
        strength(&trial, samples, salt, memo)
    });
    (strength, income)
}

#[cfg(test)]
mod intended_tests {
    use super::*;
    use jackdaw_core::{
        debug::{AddKey, AddSpec},
        run::RunSpec,
    };

    /// The first hand of a run with this seed (white stake), holding these jokers.
    fn dealt(seed: &str, jokers: &[&str]) -> Game {
        let mut g = Game::new_run(&RunSpec {
            back: jackdaw_data::center_by_key("b_red").unwrap(),
            stake: 1,
            seed: seed.into(),
            challenge: None,
        })
        .unwrap();
        g.step(&Action::SelectBlind).unwrap();
        for key in jokers {
            g.debug_add(&AddSpec::new(AddKey::parse(key).unwrap())).unwrap();
        }
        assert_eq!(g.gs.phase, Phase::SelectingHand);
        g
    }

    fn of_rank(g: &Game, rank: jackdaw_core::card::Rank) -> usize {
        g.gs.areas.hand().iter().filter(|c| !c.is_stone() && c.base.as_ref().is_some_and(|b| b.value == rank)).count()
    }

    /// Mail-In Rebate pays $5 for every discarded card of the round's rank: the round's income
    /// with the intended discard is that much more than without (and the interest it adds).
    #[test]
    fn mail_in_rebate_shows_what_its_rank_pays() {
        let mut seen = 0;
        for s in 0..80 {
            let g = dealt(&format!("INTD{s:04}"), &["j_mail"]);
            let k = of_rank(&g, g.gs.current_round.mail_card).min(5);
            let (with, without) = (round_income(&g, true).unwrap(), round_income(&g, false).unwrap());
            // The payout, and the interest it adds at the cash-out ($1 for every $5 held).
            let pay = 5. * k as f64;
            assert!(with - without >= pay && with - without <= pay + (pay / 5.).ceil(), "seed {s}: {k} cards, {with} against {without}");
            seen += usize::from(k > 0);
        }
        assert!(seen >= 10, "only {seen} hands held the rank");
    }

    /// Trading Card pays $3 when the round's first discard is a single card.
    #[test]
    fn trading_card_discards_one_card_first() {
        for s in 0..20 {
            let g = dealt(&format!("TRAD{s:04}"), &["j_trading"]);
            let (with, without) = (round_income(&g, true).unwrap(), round_income(&g, false).unwrap());
            assert!(with - without >= 3. && with - without <= 4., "seed {s}: {with} against {without}");
        }
    }

    /// Hit the Road's Jacks are discarded (one discard used); without Jacks nothing happens.
    #[test]
    fn hit_the_road_discards_the_jacks() {
        let (mut with_jacks, mut without) = (0, 0);
        for s in 0..60 {
            let mut g = dealt(&format!("ROAD{s:04}"), &["j_hit_the_road"]);
            let jacks = of_rank(&g, jackdaw_core::card::Rank::Jack);
            let left = g.gs.current_round.discards_left;
            intended_discard(&mut g);
            if jacks > 0 {
                assert_eq!(g.gs.current_round.discards_left, left - 1., "seed {s}");
                with_jacks += 1;
            } else {
                assert_eq!(g.gs.current_round.discards_left, left, "seed {s}");
                without += 1;
            }
        }
        assert!(with_jacks >= 5 && without >= 5, "{with_jacks} hands with Jacks, {without} without");
    }

    /// A build without these jokers, or with no discard left, is left exactly as it was.
    #[test]
    fn other_builds_and_no_discards_left_change_nothing() {
        for s in 0..20 {
            let g = dealt(&format!("NONE{s:04}"), &["j_joker", "j_greedy_joker"]);
            let mut h = g.clone();
            intended_discard(&mut h);
            assert_eq!(g.player_view(7), h.player_view(7));
            assert_eq!(round_income(&g, true), round_income(&g, false));
            let mut m = dealt(&format!("NONE{s:04}"), &["j_mail"]);
            m.gs.current_round.discards_left = 0.;
            let before = m.player_view(7);
            intended_discard(&mut m);
            assert_eq!(before, m.player_view(7));
        }
    }
}
