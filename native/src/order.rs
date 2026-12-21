//! Automatic joker order: arithmetic done for the policy, not learned by it.
//!
//! Jokers score from left to right, so the same jokers in another order give another total
//! (mult that is added should come before mult that multiplies; a copying joker should sit
//! next to its best target). Dragging jokers is free and allowed at every decision, and
//! which order scores more is arithmetic on public things only: the jokers, the cards in
//! hand and the hand levels. The policy has no reorder actions (they swallowed 43% of its
//! decisions when it had them), so without this the jokers stay in the order they were
//! bought.
//!
//! Everything runs on clones of the public reconstruction. For the best play of the hand
//! under the present order, one recorded engine scoring tells what every joker adds to and
//! multiplies the mult by where it stands. Each joker's step is "add, then multiply", and
//! for such steps the best chain is a sort: by add * mul / (mul - 1), largest first. A
//! joker that leaves the mult alone keeps its place, as does a pinned one. The two copying
//! jokers have no value of their own (it depends on a neighbour), so a few placements of
//! them are scored by the engine instead. The order found is used only when the engine
//! scores the play at least as high as before (see [`exceeds`]: better at both roll endpoints, or by
//! the expected score where they disagree, every chance at its true frequency). Outside a
//! hand decision the clone is first walked to its next hand with the usual default actions.
//! The result is a list of adjacent drags, which the caller applies to the real run.
//!
//! Which play the order is judged by matters once a copying joker is held: its best target
//! can depend on the cards played and the cards kept (Blackboard needs every held card to be
//! black). Without a copying joker the reference is the best play of the joker-blind
//! shortlist, which is cheap and was never seen to cost score. With one, the reference is
//! the best play on offer (every selection, scored by the engine), and an order is taken
//! only if the best play on offer scores at least as much under it as before.
//!
//! A joker that waits for something the reference play lacks (The Tribe for a Flush, Droll
//! Joker likewise, The Duo for a Pair) does nothing on it, yet it must not keep whatever place
//! it was bought into: it is placed by what it does on the best play of each other hand type
//! the hand can form (see [`roles`]). And the order kept between plays serves the reference
//! play; right before the policy's own play is played, the jokers are put in the best order
//! for that play (see [`for_play`]).
//!
//! Nothing moves while a joker is face down (Amber Acorn): what stands where is not public
//! then. Only the score of a hand is considered; what else a place can mean is handled
//! separately (see [`shelter`] for Ceremonial Dagger).

use crate::candidates::{selections, value};
use crate::lookahead::{advance, best_selection, by_hand_type, Memo};
use jackdaw_core::{
    action::Action, card::Facing, game::Game, rng::RollBound, state::Phase, trace::ScoreKind,
};
use jackdaw_env::{
    action::{ActionType, Selection},
    mask::{ActionMask, Legality},
};

/// The copying jokers: Blueprint repeats its right neighbour, Brainstorm the leftmost joker.
const BLUEPRINT: &str = "j_blueprint";
const BRAINSTORM: &str = "j_brainstorm";
/// Destroys the joker to its right when a blind is selected.
const DAGGER: &str = "j_ceremonial";
/// At most this many jokers are offered as food for the Dagger at one blind selection.
const MAX_VICTIMS: usize = 5;
/// How many targets are tried for each copying joker, the strongest first.
const TARGETS: usize = 3;

/// Whether a Blueprint or Brainstorm is held.
pub fn holds_a_copier(g: &Game) -> bool {
    g.gs.areas.jokers().iter().any(|c| matches!(c.center.get().key, BLUEPRINT | BRAINSTORM))
}

/// What one joker does to the mult where it stands: `add` is added, then `mul` multiplies.
/// A joker that leaves the mult alone has `add == 0` and `mul == 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Effect {
    pub add: f64,
    pub mul: f64,
}

/// The effect of every joker of `hand`, left to right, when `play` is scored at `bound`.
///
/// One recorded engine scoring. A joker's own effect and its edition count at its place;
/// an effect another joker gives it (Baseball Card's x1.5 on an Uncommon joker) counts at
/// the place of the joker it lands on, which is where the engine applies it. Several
/// triggers of one joker are summed and multiplied together.
fn effects(hand: &Game, play: &Action, bound: RollBound) -> Option<Vec<Effect>> {
    let jokers: Vec<u32> = identities(hand);
    let mut trial = hand.clone();
    trial.set_roll_bound(Some(bound));
    trial.set_record_scoring(true);
    // Scored only: the trace is complete once the hand is scored.
    trial.score_play_in_place(play).ok()?;
    let mut out = vec![Effect { add: 0., mul: 1. }; jokers.len()];
    for event in &trial.last_play()?.events {
        if !matches!(event.kind, ScoreKind::Joker | ScoreKind::Edition) {
            continue;
        }
        let place = |id: Option<u32>| id.and_then(|id| jokers.iter().position(|j| *j == id));
        let Some(i) = place(event.target).or_else(|| place(event.card)) else {
            continue;
        };
        out[i].add += event.mult.unwrap_or(0.);
        out[i].mul *= event.x_mult.unwrap_or(1.);
    }
    Some(out)
}

/// Where a joker belongs among the others: a larger value stands further left. Adding
/// jokers come first (infinite), multiplying ones last (zero), and one that does both sits
/// by add * mul / (mul - 1), the order that maximises any chain of add-then-multiply steps.
/// None for a joker that does not touch the mult: its place does not matter.
pub(crate) fn sort_value(effect: &Effect) -> Option<f64> {
    if effect.add == 0. && effect.mul == 1. {
        None
    } else if effect.mul <= 1. {
        Some(f64::INFINITY)
    } else {
        Some(effect.add * effect.mul / (effect.mul - 1.))
    }
}

/// Where each joker belongs in the sort ([`sort_value`]), given its `effect` on the play the
/// order is built for. A joker that acts there is placed by what it does there. One idle there
/// is placed by the smallest value it has on any of the `others` plays (the best play of each
/// hand type), so that a joker that multiplies on any of them stands right of the adding ones
/// and one that only adds stands left of the multiplying ones. None: idle on all of them, or
/// `skip` (copying and pinned jokers, which the sort does not move).
fn roles(hand: &Game, effect: &[Effect], play: &Action, others: &[Action], skip: impl Fn(usize) -> bool) -> Vec<Option<f64>> {
    let mut out: Vec<Option<f64>> = effect.iter().map(sort_value).collect();
    let idle: Vec<usize> = (0..out.len()).filter(|&i| out[i].is_none() && !skip(i)).collect();
    for other in others {
        // A value of zero (a pure multiplier) cannot fall further.
        if idle.iter().all(|&i| out[i] == Some(0.)) {
            break;
        }
        if other == play {
            continue;
        }
        let Some(seen) = effects(hand, other, RollBound::High) else {
            continue;
        };
        for &i in &idle {
            if let Some(v) = sort_value(&seen[i]) {
                out[i] = Some(out[i].map_or(v, |w| w.min(v)));
            }
        }
    }
    out
}

/// The best play of each hand type the hand can form, as plays.
fn by_type(hand: &Game, salt: u64, memo: &mut Memo) -> Vec<Action> {
    by_hand_type(hand, salt, memo).iter().map(|sel| Action::PlayHand(sel.to_vec())).collect()
}

fn identities(g: &Game) -> Vec<u32> {
    g.gs.areas.jokers().iter().map(|c| c.sort_id).collect()
}

/// How many strata the expected score of a play that rolls is taken over ([`RollBound::Stratum`]):
/// with twenty the game's chances come out exact (1 in 2, 4, 5 or 10; 2 in 5 with Oops! All 6s).
const STRATA: u16 = 20;

/// What a play scores at the two roll endpoints: every chance failing, every chance succeeding.
/// Equal when nothing in the play rolls.
#[derive(Clone, Copy, Debug)]
struct Bounds {
    low: f64,
    high: f64,
}

fn bounds(g: &Game, play: &Action) -> Option<Bounds> {
    let low = value(g, play, RollBound::Low).filter(|s| s.is_finite())?;
    let high = value(g, play, RollBound::High).filter(|s| s.is_finite())?;
    Some(Bounds { low, high })
}

/// `x` above `y` by more than rounding.
fn above(x: f64, y: f64) -> bool {
    x > y * (1. + 1e-9) + 1e-9
}

/// The expected score of `play`: its score when nothing rolls, else the mean over the strata,
/// every chance at its true frequency (12-02: worst plus best roll had counted a Lucky Card's
/// one-in-five +20 mult as if it came every other time, and orders were taken that score more
/// only when it comes).
fn expected(g: &Game, play: &Action) -> Option<f64> {
    let b = bounds(g, play)?;
    if !above(b.high, b.low) && !above(b.low, b.high) {
        return Some(b.low);
    }
    let mut total = 0.;
    for k in 0..STRATA {
        let mut trial = g.clone();
        trial.set_roll_bound(Some(RollBound::Stratum { k, of: STRATA }));
        total += trial.score_play_in_place(play).ok()??.total;
    }
    Some(total / f64::from(STRATA)).filter(|s| s.is_finite())
}

/// The score that orders are judged by in the tests and measurements: the expected one.
#[cfg(test)]
fn score(g: &Game, play: &Action) -> f64 {
    expected(g, play).unwrap_or(0.)
}

/// [`expected`] with the jokers of `hand` standing in `order`.
fn expected_in(hand: &Game, order: &[usize], play: &Action) -> Option<f64> {
    let mut trial = hand.clone();
    for drag in drags(order) {
        trial.step_in_place(&drag).ok()?;
    }
    expected(&trial, play)
}

/// Whether the jokers standing in order `a` (scoring `play` within bounds `a.1`) serve it
/// strictly better than standing in order `b`. One order at least as good at both roll
/// endpoints and better at one is better whatever the chances; where the endpoints disagree,
/// the expected scores decide. Nothing extra is scored for a play that does not roll.
fn exceeds(hand: &Game, play: &Action, a: (&[usize], Bounds), b: (&[usize], Bounds)) -> bool {
    let (x, y) = (a.1, b.1);
    if !above(y.low, x.low) && !above(y.high, x.high) {
        return above(x.low, y.low) || above(x.high, y.high);
    }
    if !above(x.low, y.low) && !above(x.high, y.high) {
        return false;
    }
    match (expected_in(hand, a.0, play), expected_in(hand, b.0, play)) {
        (Some(ex), Some(ey)) => above(ex, ey),
        _ => false,
    }
}

/// The adjacent drags that turn the present order into `order`, whose entry `k` is the
/// present position of the joker that should stand at position `k`.
fn drags(order: &[usize]) -> Vec<Action> {
    let mut at: Vec<usize> = (0..order.len()).collect();
    let mut out = vec![];
    for (k, wanted) in order.iter().enumerate() {
        let p = at.iter().position(|x| x == wanted).unwrap_or(k);
        for q in (k + 1..=p).rev() {
            out.push(Action::SwapJokersLeft(q));
            at.swap(q, q - 1);
        }
    }
    out
}

/// [`Bounds`] of `play` with the jokers of `hand` standing in `order`; None when the engine
/// refuses a drag.
fn score_in(hand: &Game, order: &[usize], play: &Action) -> Option<Bounds> {
    let mut trial = hand.clone();
    for drag in drags(order) {
        trial.step_in_place(&drag).ok()?;
    }
    bounds(&trial, play)
}

/// `order` with joker `moved` taken out and put back just before joker `anchor`
/// (`None`: at the right end). Both are present positions, as the entries of `order` are.
fn put(order: &[usize], moved: usize, anchor: Option<usize>) -> Vec<usize> {
    let mut out: Vec<usize> = order.iter().copied().filter(|&j| j != moved).collect();
    let at = anchor.and_then(|a| out.iter().position(|&j| j == a)).unwrap_or(out.len());
    out.insert(at, moved);
    out
}

/// The best play on offer at the hand decision `hand` is in, with the jokers standing in
/// `order` (`None`: as they stand), and its guaranteed score: every selection the candidate
/// table enumerates, scored by the engine at the low roll endpoint. The first one on a tie.
fn best_offered(hand: &Game, order: Option<&[usize]>, salt: u64) -> Option<(Selection, f64)> {
    let mut trial;
    let g = match order {
        Some(order) => {
            trial = hand.clone();
            for drag in drags(order) {
                trial.step_in_place(&drag).ok()?;
            }
            &trial
        }
        None => hand,
    };
    let mask = ActionMask::of(g, Legality::Vanilla);
    if !mask.allows(ActionType::PlayHand) {
        return None;
    }
    let n = mask.card_mask.len().min(256);
    let mut best: Option<(Selection, f64)> = None;
    for sel in selections(n, mask.min_card_select, mask.max_card_select, mask.forced_card, salt) {
        if sel.len() == 0 {
            continue;
        }
        if let Some(score) = value(g, &Action::PlayHand(sel.to_vec()), RollBound::Low) {
            if score.is_finite() && best.is_none_or(|(_, top)| score > top) {
                best = Some((sel, score));
            }
        }
    }
    best
}

/// The order chosen at the hand decision `hand` is in, as present positions left to right.
/// None when the present order stays. `thorough` is for the order the real run is given at
/// a hand decision: with a copying joker it is judged by the best play on offer, which costs
/// a few hundred engine scorings. Estimates (what-if rows, the order kept between hands) use
/// the cheap reference: with the thorough one in every what-if row, lanes holding a
/// Blueprint ran three to four times slower.
fn choose(hand: &Game, salt: u64, thorough: bool) -> Option<Vec<usize>> {
    let jokers = hand.gs.areas.jokers();
    let n = jokers.len();
    if n < 2 || jokers.iter().any(|c| c.facing == Facing::Back) {
        return None;
    }
    let mut memo = Memo::default();
    if !thorough || !holds_a_copier(hand) {
        let (selection, _) = best_selection(hand, salt, &mut memo)?;
        let others = by_type(hand, salt, &mut memo);
        return arrangement(hand, &Action::PlayHand(selection.to_vec()), &others).map(|found| found.order);
    }
    let others = by_type(hand, salt, &mut memo);
    // A copying joker: judge by the best play on offer, and look once more from the play
    // that is best under the order found, since the order and the best play shape each other.
    let (mut reference, present) = best_offered(hand, None, salt)?;
    let mut chosen: Option<(Vec<usize>, f64, bool)> = None;
    for _ in 0..2 {
        let Some(found) = arrangement(hand, &Action::PlayHand(reference.to_vec()), &others) else {
            break;
        };
        let Some((next, top)) = best_offered(hand, Some(&found.order), salt) else {
            break;
        };
        if chosen.as_ref().is_none_or(|(_, best, _)| top > *best) {
            chosen = Some((found.order, top, found.gain));
        }
        if next == reference {
            break;
        }
        reference = next;
    }
    // Taken when the best play on offer does not lose, and something is gained: on it, or
    // (see [`exceeds`]) on the play the order was built for.
    let (order, top, gain) = chosen?;
    let rises = top > present * (1. + 1e-9) + 1e-9;
    let holds = top >= present * (1. - 1e-9);
    (rises || (holds && gain)).then_some(order)
}

/// An order built for one play, with whether that play strictly gains under it.
struct Arrangement {
    order: Vec<usize>,
    gain: bool,
}

/// The order that serves `play` at the hand decision `hand` is in: the sort, then the
/// copying jokers' placements, each kept only if the engine scores `play` higher. Jokers idle
/// on `play` are sorted by what they do on the `others` plays ([`roles`]). None when nothing
/// moves or `play` would score less than it does now.
fn arrangement(hand: &Game, play: &Action, others: &[Action]) -> Option<Arrangement> {
    let jokers = hand.gs.areas.jokers();
    let n = jokers.len();
    // The high endpoint shows a joker whose multiplier is a roll (Bloodstone, Misprint).
    let effect = effects(hand, play, RollBound::High)?;
    let copies = |i: usize| matches!(jokers[i].center.get().key, BLUEPRINT | BRAINSTORM);
    let pinned = jokers.iter().any(|c| c.pinned);
    let value = roles(hand, &effect, play, others, |i| copies(i) || jokers[i].pinned);
    // The sort: jokers with a value, among the places they hold now.
    let places: Vec<usize> = (0..n)
        .filter(|&i| !copies(i) && !jokers[i].pinned && value[i].is_some())
        .collect();
    let value_of = |i: usize| value[i].unwrap_or(0.);
    let mut sorted = places.clone();
    sorted.sort_by(|&a, &b| value_of(b).total_cmp(&value_of(a)));
    let mut order: Vec<usize> = (0..n).collect();
    for (place, joker) in places.iter().zip(&sorted) {
        order[*place] = *joker;
    }
    let present: Vec<usize> = (0..n).collect();
    let before = bounds(hand, play)?;
    let mut best = score_in(hand, &order, play)?;
    // The copying jokers, one after the other: each tries its strongest targets. Those are
    // the jokers with the largest effect on the mult, and every joker a copy can repeat that
    // leaves the mult alone: what a second Stuntman (chips) or Hanging Chad (retriggers) is
    // worth does not show in `effect`, only in the score of the trial.
    let touches = |i: usize| sort_value(&effect[i]).is_some();
    let mut targets: Vec<usize> = (0..n).filter(|&i| !copies(i) && touches(i)).collect();
    targets.sort_by(|&a, &b| {
        (effect[b].mul, effect[b].add)
            .partial_cmp(&(effect[a].mul, effect[a].add))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    targets.truncate(TARGETS);
    targets.extend((0..n).filter(|&i| !copies(i) && !touches(i) && jokers[i].center.get().blueprint_compat));
    for copier in (0..n).filter(|&i| copies(i) && !jokers[i].pinned) {
        let mut trials: Vec<Vec<usize>> = Vec::new();
        for &target in &targets {
            if jokers[copier].center.get().key == BLUEPRINT {
                trials.push(put(&order, copier, Some(target)));
            } else if !pinned {
                // Brainstorm repeats the leftmost joker where Brainstorm itself stands: right
                // behind the leader when that adds, at the right end when it multiplies.
                let rest: Vec<usize> =
                    order.iter().copied().filter(|&j| j != target && j != copier).collect();
                let mut behind = vec![target, copier];
                behind.extend(&rest);
                let mut last = vec![target];
                last.extend(&rest);
                last.push(copier);
                trials.push(behind);
                trials.push(last);
            }
        }
        for trial in trials {
            if let Some(total) = score_in(hand, &trial, play) {
                if exceeds(hand, play, (&trial, total), (&order, best)) {
                    best = total;
                    order = trial;
                }
            }
        }
    }
    let moved = order.iter().enumerate().any(|(k, &j)| k != j);
    if !moved || exceeds(hand, play, (&present, before), (&order, best)) {
        return None;
    }
    let gain = exceeds(hand, play, (&order, best), (&present, before));
    Some(Arrangement { order, gain })
}

/// The adjacent drags that bring the jokers of `g` into the chosen order; empty when the
/// present order stays, a joker is face down, or no hand can be reached. The cheap plan,
/// for estimates and for the order kept between hands.
pub fn plan(g: &Game, salt: u64) -> Vec<Action> {
    planned(g, salt, false)
}

/// [`plan`] for the real run at a hand decision: never leaves the best play on offer
/// scoring less than it does now (see [`choose`]).
pub fn plan_at_hand(g: &Game, salt: u64) -> Vec<Action> {
    planned(g, salt, true)
}

fn planned(g: &Game, salt: u64, thorough: bool) -> Vec<Action> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if g.gs.areas.jokers().len() < 2 {
            return None;
        }
        let mut hand = g.clone();
        hand.set_roll_bound(Some(RollBound::Low));
        // Walking to the next hand may itself change the jokers (a blind's effect); then
        // positions no longer correspond and nothing is moved.
        if hand.gs.phase != Phase::SelectingHand
            && (!advance(&mut hand, true) || identities(&hand) != identities(g))
        {
            return None;
        }
        choose(&hand, salt, thorough)
    }))
    .ok()
    .flatten()
    .map_or_else(Vec::new, |order| drags(&order))
}

/// Whether the joker at `i` is a Ceremonial Dagger the helper may move.
fn dagger(g: &Game, i: usize) -> bool {
    let card = &g.gs.areas.jokers()[i];
    card.center.get().key == DAGGER && !card.pinned
}

/// The drags that put every Ceremonial Dagger at the right end, where the last one destroys
/// nothing when a blind is selected (of two Daggers the left one can only eat the other; an
/// Eternal one goes last of all, since it cannot be eaten and then nothing is lost).
/// Feeding a Dagger changes the run for good, so that is the policy's choice to make and
/// never a side effect of an order chosen for score. Empty when there is no movable Dagger,
/// they already stand last, or a joker is face down.
pub fn shelter(g: &Game) -> Vec<Action> {
    let jokers = g.gs.areas.jokers();
    if jokers.iter().any(|c| c.facing == Facing::Back) {
        return vec![];
    }
    let n = jokers.len();
    let mut order: Vec<usize> = (0..n).filter(|&i| !dagger(g, i)).collect();
    order.extend((0..n).filter(|&i| dagger(g, i) && !jokers[i].ability.eternal));
    order.extend((0..n).filter(|&i| dagger(g, i) && jokers[i].ability.eternal));
    drags(&order)
}

/// The Dagger a joker can be fed to: the leftmost movable one that is not debuffed (a
/// perished Dagger does nothing when a blind is selected).
fn eater(g: &Game) -> Option<usize> {
    let jokers = g.gs.areas.jokers();
    (0..jokers.len()).find(|&i| dagger(g, i) && !jokers[i].debuff)
}

/// The jokers the Dagger of [`eater`] may be fed, as present positions from left to
/// right, five at most. Not itself, not an Eternal joker (it cannot be destroyed); none
/// while a joker is face down.
pub fn victims(g: &Game) -> Vec<usize> {
    let jokers = g.gs.areas.jokers();
    if jokers.iter().any(|c| c.facing == Facing::Back) {
        return vec![];
    }
    let Some(eater) = eater(g) else {
        return vec![];
    };
    (0..jokers.len())
        .filter(|&i| i != eater && !jokers[i].ability.eternal)
        .take(MAX_VICTIMS)
        .collect()
}

/// The drags that put the leftmost movable Dagger directly left of the joker at `victim`,
/// and any other Dagger at the right end, so that selecting a blind destroys that joker
/// and no other. Empty when `victim` is not one of [`victims`].
pub fn feed(g: &Game, victim: usize) -> Vec<Action> {
    if !victims(g).contains(&victim) {
        return vec![];
    }
    let n = g.gs.areas.jokers().len();
    let Some(eater) = eater(g) else {
        return vec![];
    };
    let others = |i: &usize| *i != eater && *i != victim && dagger(g, *i);
    let mut order: Vec<usize> = (0..n).filter(|i| *i != eater && !others(i)).collect();
    order.extend((0..n).filter(others));
    drags(&put(&order, eater, Some(victim)))
}

/// The adjacent drags that put the jokers of `g`, at a hand decision, in the best order for
/// `play` itself, for the real run right before it is played. The order kept until then
/// serves the best play of the hand, and the policy may choose another. Empty unless the
/// engine scores `play` strictly better so ([`exceeds`]), and while a joker
/// is face down.
pub fn for_play(g: &Game, play: &Action) -> Vec<Action> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let jokers = g.gs.areas.jokers();
        if jokers.len() < 2 || g.gs.phase != Phase::SelectingHand || jokers.iter().any(|c| c.facing == Facing::Back) {
            return None;
        }
        let found = arrangement(g, play, &[])?;
        found.gain.then_some(found.order)
    }))
    .ok()
    .flatten()
    .map_or_else(Vec::new, |order| drags(&order))
}

/// Apply [`plan`] to a throwaway clone, for what-if arithmetic on a build that gained a joker.
pub fn arrange(g: &mut Game, salt: u64) {
    for drag in plan(g, salt) {
        if g.step_in_place(&drag).is_err() {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_core::{
        card::EditionKind,
        debug::{AddKey, AddSpec},
        run::RunSpec,
    };

    /// A fresh run at its first hand, holding these jokers from left to right.
    fn at_hand(jokers: &[&str]) -> Game {
        let plain: Vec<(&str, Option<EditionKind>)> = jokers.iter().map(|key| (*key, None)).collect();
        at_hand_with(&plain)
    }

    /// The same with an edition on some of the jokers.
    fn at_hand_with(jokers: &[(&str, Option<EditionKind>)]) -> Game {
        dealt("ORDER1", jokers)
    }

    /// The first hand of the run with this seed, holding these jokers.
    fn dealt(seed: &str, jokers: &[(&str, Option<EditionKind>)]) -> Game {
        let mut g = Game::new_run(&RunSpec {
            back: jackdaw_data::center_by_key("b_red").unwrap(),
            stake: 1,
            seed: seed.into(),
            challenge: None,
        })
        .unwrap();
        g.step(&Action::SelectBlind).unwrap();
        for (key, edition) in jokers {
            let mut spec = AddSpec::new(AddKey::parse(key).unwrap());
            spec.edition = *edition;
            g.debug_add(&spec).unwrap();
        }
        assert_eq!(g.gs.phase, Phase::SelectingHand);
        g
    }

    /// The play every arrangement is judged by: the best one under the present order.
    fn reference_play(g: &Game) -> Action {
        Action::PlayHand(best_selection(g, 7, &mut Memo::default()).unwrap().0.to_vec())
    }

    #[test]
    fn effects_read_add_and_multiply_per_joker() {
        let g = at_hand(&["j_cavendish", "j_joker", "j_blue_joker"]);
        let play = reference_play(&g);
        let e = effects(&g, &play, RollBound::High).unwrap();
        assert_eq!((e[0].add, e[0].mul), (0.0, 3.0)); // Cavendish x3
        assert_eq!((e[1].add, e[1].mul), (4.0, 1.0)); // Joker +4
        assert_eq!((e[2].add, e[2].mul), (0.0, 1.0)); // Blue Joker: chips only
        assert_eq!(sort_value(&e[0]), Some(0.0));
        assert_eq!(sort_value(&e[1]), Some(f64::INFINITY));
        assert_eq!(sort_value(&e[2]), None);
    }

    #[test]
    fn editions_and_baseball_count_at_the_joker_they_act_on() {
        // A polychrome adding joker: +4, then x1.5, so 4 * 1.5 / 0.5 = 12.
        let poly = at_hand_with(&[("j_joker", Some(EditionKind::Polychrome))]);
        let e = effects(&poly, &reference_play(&poly), RollBound::High).unwrap();
        assert_eq!((e[0].add, e[0].mul), (4.0, 1.5));
        assert_eq!(sort_value(&e[0]), Some(12.0));
        // Baseball Card's x1.5 belongs to the Uncommon joker it boosts, not to its own place.
        let ball = at_hand(&["j_baseball", "j_card_sharp"]);
        let e = effects(&ball, &reference_play(&ball), RollBound::High).unwrap();
        assert_eq!(e[0].mul, 1.0);
        assert!(e[1].mul >= 1.5);
    }

    /// Bloodstone multiplies by 1.5 with one chance in two for each scored Heart: nothing
    /// at the low roll endpoint, the full effect at the high one. Hands whose reference
    /// play scores no Heart say nothing and are not counted.
    #[test]
    fn a_random_multiplier_shows_only_at_the_high_bound() {
        let mut with_a_heart = 0;
        for seed in 0..24 {
            let g = dealt(&format!("ROLL{seed}"), &[("j_bloodstone", None), ("j_joker", None)]);
            let play = reference_play(&g);
            let low = effects(&g, &play, RollBound::Low).unwrap();
            let high = effects(&g, &play, RollBound::High).unwrap();
            assert_eq!(low[0].mul, 1.0, "seed {seed}: a roll counted at the low endpoint");
            assert_eq!((low[1].add, high[1].add), (4.0, 4.0), "seed {seed}: the plain Joker");
            if high[0].mul > 1.0 {
                assert!(high[0].mul >= 1.5, "seed {seed}: {}", high[0].mul);
                assert_eq!(sort_value(&low[0]), None);
                assert_eq!(sort_value(&high[0]), Some(0.0));
                with_a_heart += 1;
            }
        }
        assert!(with_a_heart >= 6, "only {with_a_heart} of 24 reference plays scored a Heart");
    }

    fn keys(g: &Game) -> Vec<&'static str> {
        g.gs.areas.jokers().iter().map(|c| c.center.get().key).collect()
    }

    /// Score of the play the search optimises, under the order `g` has now.
    fn reference(g: &Game, like: &Game) -> f64 {
        let (selection, _) = best_selection(like, 7, &mut Memo::default()).unwrap();
        score(g, &Action::PlayHand(selection.to_vec()))
    }

    /// Every order of the jokers, reached with adjacent drags, and the best reference score.
    fn best_of_all_orders(start: &Game) -> f64 {
        let n = start.gs.areas.jokers().len();
        let mut best = 0f64;
        let mut stack = vec![(start.clone(), 0usize)];
        while let Some((g, fixed)) = stack.pop() {
            if fixed == n {
                best = best.max(reference(&g, start));
                continue;
            }
            for from in fixed..n {
                let mut next = g.clone();
                if (fixed + 1..=from).rev().all(|q| next.step_in_place(&Action::SwapJokersLeft(q)).is_ok()) {
                    stack.push((next, fixed + 1));
                }
            }
        }
        best
    }

    #[test]
    fn added_mult_moves_in_front_of_multiplied_mult() {
        let mut g = at_hand(&["j_cavendish", "j_joker"]);
        let before = reference(&g, &g);
        let drags = plan(&g, 7);
        assert_eq!(drags, vec![Action::SwapJokersLeft(1)]);
        let start = g.clone();
        for drag in &drags {
            g.step(drag).unwrap();
        }
        assert_eq!(keys(&g), ["j_joker", "j_cavendish"]);
        assert!(reference(&g, &start) > before * 1.2);
        assert!(plan(&g, 7).is_empty(), "the best order is left alone");
    }

    #[test]
    fn the_copying_joker_ends_next_to_its_best_target() {
        let start = at_hand(&["j_blueprint", "j_joker", "j_cavendish"]);
        let mut g = start.clone();
        arrange(&mut g, 7);
        let reached = reference(&g, &start);
        assert!(reached > reference(&start, &start));
        assert!((reached - best_of_all_orders(&start)).abs() < 1e-6, "{:?}", keys(&g));
    }

    /// A copying joker's best target need not touch the mult (review of 2026-11-26):
    /// Stuntman's +250 chips beat a copy of +15 mult. Hanging Chad's retriggers are tried
    /// too, though at the first blind a copy of +15 mult is worth more. Over dealt hands the
    /// order found is as good as the best of all orders.
    #[test]
    fn a_copying_joker_may_copy_a_joker_that_leaves_the_mult_alone() {
        let sets: [(&[&str], Option<&str>); 2] = [
            (&["j_blueprint", "j_gros_michel", "j_abstract", "j_joker", "j_stuntman"], Some("j_stuntman")),
            (&["j_hanging_chad", "j_joker", "j_gros_michel", "j_abstract", "j_blueprint"], None),
        ];
        for (set, target) in sets {
            let jokers: Vec<(&str, Option<EditionKind>)> = set.iter().map(|key| (*key, None)).collect();
            let mut beside = 0;
            for seed in 0..10 {
                let start = dealt(&format!("TARGET{seed}"), &jokers);
                let mut g = start.clone();
                arrange(&mut g, 7);
                let (reached, best) = (reference(&g, &start), best_of_all_orders(&start));
                assert!(reached >= best * (1. - 1e-9), "{set:?}, seed {seed}: {:?} scores {reached}, the best order {best}", keys(&g));
                let now = keys(&g);
                let copier = now.iter().position(|key| *key == "j_blueprint").unwrap();
                beside += usize::from(target.is_some() && now.get(copier + 1) == target.as_ref());
            }
            assert!(target.is_none() || beside >= 7, "{set:?}: Blueprint stands in front of {target:?} in {beside} of 10 hands");
        }
    }

    /// The retired method, kept to measure it against the sort: exchange every pair of
    /// jokers and keep an exchange the engine scores strictly higher.
    fn pairwise(hand: &Game, salt: u64) -> Game {
        let n = hand.gs.areas.jokers().len();
        let mut work = hand.clone();
        let Some((selection, _)) = best_selection(hand, salt, &mut Memo::default()) else {
            return work;
        };
        let play = Action::PlayHand(selection.to_vec());
        let mut best = score(&work, &play);
        for _ in 0..4 {
            let mut improved = false;
            for i in 0..n {
                for j in i + 1..n {
                    let mut trial = work.clone();
                    let ok = (i..j).all(|p| trial.step_in_place(&Action::SwapJokersRight(p)).is_ok())
                        && (i + 1..j).rev().all(|p| trial.step_in_place(&Action::SwapJokersLeft(p)).is_ok());
                    if !ok {
                        continue;
                    }
                    let total = score(&trial, &play);
                    if total > best * (1. + 1e-9) + 1e-9 {
                        best = total;
                        work = trial;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
        work
    }

    /// Turn the leftmost joker face down, as Amber Acorn does.
    fn flip_first_joker(g: &mut Game) {
        let id = g.gs.areas.jokers()[0].sort_id;
        g.gs.areas.card_mut(id).unwrap().facing = jackdaw_core::card::Facing::Back;
    }

    #[test]
    fn sorting_matches_the_best_of_all_orders() {
        for jokers in [
            vec!["j_cavendish", "j_joker", "j_jolly", "j_card_sharp"],
            vec!["j_ramen", "j_supernova", "j_blue_joker", "j_cavendish", "j_abstract"],
            vec!["j_blueprint", "j_joker", "j_cavendish"],
            vec!["j_cavendish", "j_joker", "j_brainstorm"],
            vec!["j_blueprint", "j_brainstorm", "j_joker", "j_cavendish"],
        ] {
            let start = at_hand(&jokers);
            let mut g = start.clone();
            arrange(&mut g, 7);
            assert!(
                (reference(&g, &start) - best_of_all_orders(&start)).abs() < 1e-6,
                "{jokers:?} -> {:?}",
                keys(&g)
            );
        }
    }

    #[test]
    fn brainstorm_stands_right_behind_an_adding_leader() {
        // Copying +15 in front of the x3 beats every order that copies the x3 at low mult.
        let start = at_hand(&["j_gros_michel", "j_cavendish", "j_brainstorm"]);
        let mut g = start.clone();
        arrange(&mut g, 7);
        assert!(
            (reference(&g, &start) - best_of_all_orders(&start)).abs() < 1e-6,
            "{:?}",
            keys(&g)
        );
    }

    #[test]
    fn jokers_without_a_mult_effect_keep_their_place() {
        let mut g = at_hand(&["j_blue_joker", "j_cavendish", "j_golden", "j_joker"]);
        arrange(&mut g, 7);
        assert_eq!(keys(&g), ["j_blue_joker", "j_joker", "j_golden", "j_cavendish"]);
    }

    /// Make the hand these playing cards (`H_K`), in this order, taken from the hand or deck.
    fn holding(g: &mut Game, cards: &[&str]) {
        let mut ids: Vec<u32> = vec![];
        for key in cards {
            let front = jackdaw_data::card_by_key(key).unwrap();
            let card = g
                .gs
                .areas
                .hand()
                .iter()
                .chain(g.gs.areas.deck())
                .find(|c| c.base.as_ref().is_some_and(|b| b.front == front) && !ids.contains(&c.sort_id))
                .unwrap();
            ids.push(card.sort_id);
        }
        g.debug_set_hand(&ids).unwrap();
    }

    /// Four Kings, and a Flush of Hearts through the King of Hearts (positions 1, 4 to 7).
    const KINGS_AND_HEARTS: [&str; 8] = ["S_K", "H_K", "D_K", "C_K", "H_2", "H_3", "H_5", "H_7"];

    fn the_flush() -> Action {
        Action::PlayHand(vec![1, 4, 5, 6, 7])
    }

    /// Four Kings score most here, and The Tribe (x2 on a Flush) does nothing on them. On the
    /// Flush in hand it multiplies, so it belongs right of the adding Joker, wherever the
    /// reference play leaves it idle.
    #[test]
    fn a_multiplier_idle_on_the_reference_play_stands_right_of_the_adders() {
        let mut g = at_hand(&["j_tribe", "j_joker"]);
        holding(&mut g, &KINGS_AND_HEARTS);
        let effect = effects(&g, &reference_play(&g), RollBound::High).unwrap();
        assert_eq!(sort_value(&effect[0]), None, "The Tribe must be idle on the reference play");
        arrange(&mut g, 7);
        assert_eq!(keys(&g), ["j_joker", "j_tribe"]);
    }

    /// The same for a joker that adds only on a Flush (Droll Joker, +10): left of a multiplier.
    #[test]
    fn an_adder_idle_on_the_reference_play_stands_left_of_the_multipliers() {
        let mut g = at_hand(&["j_cavendish", "j_droll"]);
        holding(&mut g, &KINGS_AND_HEARTS);
        let effect = effects(&g, &reference_play(&g), RollBound::High).unwrap();
        assert_eq!(sort_value(&effect[1]), None, "Droll Joker must be idle on the reference play");
        arrange(&mut g, 7);
        assert_eq!(keys(&g), ["j_droll", "j_cavendish"]);
    }

    /// The order for the play the policy chose: on the Flush The Tribe multiplies, so the
    /// Joker goes in front of it; the play scores more, and once arranged nothing moves.
    #[test]
    fn the_jokers_are_arranged_for_the_chosen_play() {
        let mut g = at_hand(&["j_tribe", "j_joker"]);
        holding(&mut g, &KINGS_AND_HEARTS);
        let before = score(&g, &the_flush());
        let drags = for_play(&g, &the_flush());
        assert!(!drags.is_empty());
        for drag in &drags {
            g.step(drag).unwrap();
        }
        assert_eq!(keys(&g), ["j_joker", "j_tribe"]);
        assert!(score(&g, &the_flush()) > before);
        assert!(for_play(&g, &the_flush()).is_empty());
    }

    /// Gros Michel (+15), Cavendish (x3), Brainstorm (repeats the leftmost joker), and a pair of
    /// Kings whose King of Hearts is a Lucky Card (+20 mult one time in five), at positions 0 and 1.
    fn lucky_pair() -> Game {
        let mut g = at_hand(&["j_gros_michel", "j_cavendish", "j_brainstorm"]);
        let mut spec = AddSpec::new(AddKey::parse("H_K").unwrap());
        spec.enhancement = Some(jackdaw_data::center_by_key("m_lucky").unwrap());
        let lucky = g.debug_add(&spec).unwrap();
        let mut ids = vec![lucky];
        for key in ["S_K", "H_2", "D_3", "C_5", "S_7", "D_8", "C_9"] {
            let front = jackdaw_data::card_by_key(key).unwrap();
            let card = g
                .gs
                .areas
                .hand()
                .iter()
                .chain(g.gs.areas.deck())
                .find(|c| c.base.as_ref().is_some_and(|b| b.front == front) && !ids.contains(&c.sort_id))
                .unwrap();
            ids.push(card.sort_id);
        }
        g.debug_set_hand(&ids).unwrap();
        g
    }

    /// The strata give a one-in-five chance in exactly four of twenty: the Lucky pair scores its
    /// +20 mult in four strata, and its expected score lies a fifth of the way from the low
    /// endpoint to the high one.
    #[test]
    fn a_one_in_five_chance_comes_in_four_strata_of_twenty() {
        let g = lucky_pair();
        let pair = Action::PlayHand(vec![0, 1]);
        let (low, high) = (value(&g, &pair, RollBound::Low).unwrap(), value(&g, &pair, RollBound::High).unwrap());
        assert!(high > low);
        let lucky = (0..STRATA)
            .filter(|&k| {
                let mut trial = g.clone();
                trial.set_roll_bound(Some(RollBound::Stratum { k, of: STRATA }));
                trial.score_play_in_place(&pair).unwrap().unwrap().total > low
            })
            .count();
        assert_eq!(lucky, 4);
        assert!((expected(&g, &pair).unwrap() - (0.8 * low + 0.2 * high)).abs() < 1e-6);
        // Nothing rolls without the Lucky Card: the expected score is the score.
        let plain = Action::PlayHand(vec![1]);
        assert_eq!(expected(&g, &plain), value(&g, &plain, RollBound::Low));
    }

    /// For the Lucky pair, Brainstorm copying Gros Michel right behind it (+30, then x3) scores
    /// 2,880 without the Lucky roll and 4,680 with it; copying Cavendish from the right end
    /// (x3 twice) 1,890 and 7,290. Worst plus best roll prefers the second; the expected score,
    /// with the roll failing four times in five, is 3,240 against 2,970: the first.
    #[test]
    fn a_rare_lucky_roll_does_not_decide_the_order() {
        let mut g = lucky_pair();
        let pair = Action::PlayHand(vec![0, 1]);
        for drag in for_play(&g, &pair) {
            g.step(&drag).unwrap();
        }
        assert_eq!(keys(&g), ["j_gros_michel", "j_brainstorm", "j_cavendish"]);
    }

    /// Nothing moves for a play the order cannot help, nor with a joker face down.
    #[test]
    fn a_play_the_order_cannot_help_moves_nothing() {
        let mut g = at_hand(&["j_tribe", "j_joker"]);
        holding(&mut g, &KINGS_AND_HEARTS);
        assert!(for_play(&g, &Action::PlayHand(vec![0, 1, 2, 3])).is_empty());
        let mut hidden = at_hand(&["j_cavendish", "j_joker"]);
        flip_first_joker(&mut hidden);
        assert!(for_play(&hidden, &reference_play(&hidden)).is_empty());
    }

    #[test]
    fn nothing_moves_when_a_joker_is_face_down_or_no_play_exists() {
        let mut hidden = at_hand(&["j_cavendish", "j_joker"]);
        flip_first_joker(&mut hidden);
        assert!(plan(&hidden, 7).is_empty());
        let mut spent = at_hand(&["j_cavendish", "j_joker"]);
        spent.debug_set(jackdaw_core::debug::SetField::Hands(0.0));
        assert!(plan(&spent, 7).is_empty());
    }

    /// A holographic Triboulet multiplies per scored King or Queen and adds 10 in the joker
    /// phase: the two phases want it at opposite ends. Whatever is dealt, the reference play
    /// never scores less after arranging; the hands in which Triboulet multiplies are counted.
    #[test]
    fn the_score_never_goes_down() {
        // Bought in a poor order: the multiplier first, the two adding jokers behind it.
        let jokers = [("j_cavendish", None), ("j_joker", None), ("j_triboulet", Some(EditionKind::Holo))];
        let (mut multiplying, mut higher) = (0, 0);
        for seed in 0..24 {
            let start = dealt(&format!("NEVER{seed}"), &jokers);
            let effect = effects(&start, &reference_play(&start), RollBound::High).unwrap();
            multiplying += usize::from(effect[2].mul > 1.0);
            let mut g = start.clone();
            arrange(&mut g, 7);
            let (before, after) = (reference(&start, &start), reference(&g, &start));
            assert!(after >= before, "seed {seed}: the reference play fell from {before} to {after}");
            higher += usize::from(after > before);
        }
        assert!(multiplying >= 4 && higher >= 20, "Triboulet multiplied in {multiplying} of 24 hands, the score rose in {higher}");
    }

    /// A fresh run still choosing its first blind, holding these jokers from left to right.
    fn at_blind_select(jokers: &[&str]) -> Game {
        let mut g = Game::new_run(&RunSpec {
            back: jackdaw_data::center_by_key("b_red").unwrap(),
            stake: 1,
            seed: "ORDER1".into(),
            challenge: None,
        })
        .unwrap();
        for key in jokers {
            g.debug_add(&AddSpec::new(AddKey::parse(key).unwrap())).unwrap();
        }
        assert_eq!(g.gs.phase, Phase::BlindSelect);
        g
    }

    #[test]
    fn the_dagger_goes_rightmost_and_then_destroys_nothing() {
        let mut g = at_blind_select(&["j_ceremonial", "j_joker", "j_cavendish"]);
        let drags = shelter(&g);
        assert_eq!(drags.len(), 2);
        for drag in &drags {
            g.step(drag).unwrap();
        }
        assert_eq!(keys(&g), ["j_joker", "j_cavendish", "j_ceremonial"]);
        g.step(&Action::SelectBlind).unwrap();
        assert_eq!(g.gs.areas.jokers().len(), 3);
        assert!(shelter(&g).is_empty());
    }

    #[test]
    fn a_lookahead_walk_does_not_feed_the_dagger() {
        let start = at_blind_select(&["j_ceremonial", "j_joker"]);
        let mut fed = start.clone();
        assert!(advance(&mut fed, false));
        assert_eq!(fed.gs.areas.jokers().len(), 1); // as the game plays it: the neighbour is eaten
        let mut kept = start.clone();
        assert!(advance(&mut kept, true));
        assert_eq!(kept.gs.areas.jokers().len(), 2);
    }

    /// Give the joker at this place the Eternal sticker.
    fn make_eternal(g: &mut Game, at: usize) {
        let id = g.gs.areas.jokers()[at].sort_id;
        g.gs.areas.card_mut(id).unwrap().ability.eternal = true;
    }

    #[test]
    fn feeding_destroys_exactly_the_chosen_joker() {
        let start = at_blind_select(&["j_joker", "j_ceremonial", "j_cavendish", "j_jolly"]);
        assert_eq!(victims(&start), vec![0, 2, 3]);
        let mut g = start.clone();
        for drag in feed(&g, 3) {
            g.step(&drag).unwrap();
        }
        g.step(&Action::SelectBlind).unwrap();
        assert_eq!(keys(&g).iter().filter(|k| **k == "j_jolly").count(), 0);
        assert_eq!(g.gs.areas.jokers().len(), 3);
        assert!(feed(&start, 1).is_empty()); // the Dagger itself
        assert!(feed(&start, 9).is_empty());
    }

    /// Review of 2026-11-26. Of two Daggers the left one eats the right one when a blind is
    /// selected. An Eternal one cannot be eaten, so with it at the very end nothing is lost,
    /// whichever of the two was bought first.
    #[test]
    fn an_eternal_dagger_goes_last_so_that_two_daggers_lose_nothing() {
        for eternal in [0usize, 2] {
            let mut g = at_blind_select(&["j_ceremonial", "j_joker", "j_ceremonial", "j_cavendish"]);
            make_eternal(&mut g, eternal);
            assert!(advance(&mut g, true));
            assert_eq!(g.gs.areas.jokers().len(), 4, "with the Eternal Dagger bought at place {eternal}");
        }
    }

    /// Review of 2026-11-26. A debuffed Dagger (perished) does nothing when a blind is
    /// selected, so no joker can be fed to it.
    #[test]
    fn a_debuffed_dagger_is_offered_no_joker() {
        let mut g = at_blind_select(&["j_ceremonial", "j_joker"]);
        assert_eq!(victims(&g), vec![1]);
        let id = g.gs.areas.jokers()[0].sort_id;
        g.gs.areas.card_mut(id).unwrap().debuff = true;
        assert!(victims(&g).is_empty());
        assert!(feed(&g, 1).is_empty());
    }

    #[test]
    fn eternal_and_face_down_jokers_are_not_offered() {
        let mut g = at_blind_select(&["j_ceremonial", "j_joker", "j_cavendish"]);
        make_eternal(&mut g, 1);
        assert_eq!(victims(&g), vec![2]);
        assert!(feed(&g, 1).is_empty());
        flip_first_joker(&mut g); // the Dagger is hidden
        assert!(victims(&g).is_empty());
    }

    #[test]
    fn a_copying_joker_next_to_the_sheltered_dagger_destroys_nothing() {
        for jokers in [
            vec!["j_blueprint", "j_ceremonial"],
            vec!["j_joker", "j_blueprint", "j_ceremonial"],
            vec!["j_ceremonial", "j_brainstorm", "j_joker"],
        ] {
            let mut g = at_blind_select(&jokers);
            for drag in shelter(&g) {
                g.step(&drag).unwrap();
            }
            g.step(&Action::SelectBlind).unwrap();
            assert_eq!(g.gs.areas.jokers().len(), jokers.len(), "{jokers:?} -> {:?}", keys(&g));
        }
    }

    #[test]
    fn a_fed_blind_start_joker_never_fires() {
        // Burglar gives three more hands when a blind is selected, unless the Dagger ate it first.
        let start = at_blind_select(&["j_ceremonial", "j_burglar"]);
        let mut fed = start.clone();
        for drag in feed(&fed, 1) {
            fed.step(&drag).unwrap();
        }
        fed.step(&Action::SelectBlind).unwrap();
        let mut kept = start.clone();
        for drag in shelter(&kept) {
            kept.step(&drag).unwrap();
        }
        kept.step(&Action::SelectBlind).unwrap();
        assert!(fed.gs.current_round.hands_left < kept.gs.current_round.hands_left);
    }

    #[test]
    fn with_two_daggers_only_a_dagger_can_be_lost() {
        let mut g = at_blind_select(&["j_ceremonial", "j_joker", "j_ceremonial", "j_cavendish"]);
        for drag in shelter(&g) {
            g.step(&drag).unwrap();
        }
        g.step(&Action::SelectBlind).unwrap();
        let left = keys(&g);
        assert!(left.contains(&"j_joker") && left.contains(&"j_cavendish"), "{left:?}");
    }

    /// Acceptance measurement: on 500 random builds of two to six jokers (a third of the
    /// jokers holographic or polychrome, a different dealt hand each time), how often does the
    /// chosen order score as much as the best of all orders? The retired pairwise search is
    /// measured on the same builds. `cargo test --release --lib agreement -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn agreement_with_all_orders() {
        let pool: Vec<&'static str> = jackdaw_data::CENTERS
            .iter()
            .filter(|c| c.set == jackdaw_data::CenterSet::Joker)
            .map(|c| c.key)
            .collect();
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut next = |bound: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % bound
        };
        let (mut builds, mut sort_hits, mut pairwise_hits, mut moved) = (0, 0, 0, 0);
        let mut misses: Vec<String> = Vec::new();
        while builds < 500 {
            let count = 2 + builds % 5;
            let mut jokers: Vec<(&str, Option<EditionKind>)> = Vec::new();
            while jokers.len() < count {
                let key = pool[next(pool.len())];
                let edition = match next(6) {
                    0 => Some(EditionKind::Holo),
                    1 => Some(EditionKind::Polychrome),
                    _ => None,
                };
                jokers.push((key, edition));
            }
            let seed = format!("AGREE{builds}");
            let made = std::panic::catch_unwind(|| dealt(&seed, &jokers));
            let Ok(start) = made else { continue };
            if best_selection(&start, 7, &mut Memo::default()).is_none() {
                continue;
            }
            builds += 1;
            let best = best_of_all_orders(&start);
            let mut sorted = start.clone();
            arrange(&mut sorted, 7);
            moved += usize::from(keys(&sorted) != keys(&start));
            let reached = reference(&sorted, &start);
            if reached >= best * (1. - 1e-9) - 1e-6 {
                sort_hits += 1;
            } else if misses.len() < 12 {
                misses.push(format!("{:.3} of best: {:?} -> {:?}", reached / best, jokers, keys(&sorted)));
            }
            let old = reference(&pairwise(&start, 7), &start);
            pairwise_hits += usize::from(old >= best * (1. - 1e-9) - 1e-6);
        }
        println!("builds {builds}: sort reaches the best order in {sort_hits} ({:.1}%), moved jokers in {moved}; pairwise search in {pairwise_hits} ({:.1}%)",
                 100. * sort_hits as f64 / builds as f64, 100. * pairwise_hits as f64 / builds as f64);
        for miss in &misses {
            println!("  miss {miss}");
        }
        assert!(sort_hits as f64 >= 0.99 * builds as f64);
    }

    /// Not a check: on random builds, how close the best play of every hand type comes to its
    /// own best order, under the order kept between plays as it was built before (by the
    /// reference play alone) and as it is built now (idle jokers placed by their role on the
    /// other hand types), and after [`for_play`].
    /// `cargo test --release --lib every_hand_type -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn every_hand_type_against_its_best_order() {
        let pool: Vec<&'static str> = jackdaw_data::CENTERS
            .iter()
            .filter(|c| c.set == jackdaw_data::CenterSet::Joker)
            .map(|c| c.key)
            .collect();
        let mut state = 0x2545f4914f6cdd1du64;
        let mut next = |bound: usize| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize % bound
        };
        let apply = |g: &Game, order: Option<Vec<usize>>| {
            let mut out = g.clone();
            for drag in order.map(|o| drags(&o)).unwrap_or_default() {
                out.step_in_place(&drag).unwrap();
            }
            out
        };
        let best_for = |start: &Game, play: &Action| {
            let n = start.gs.areas.jokers().len();
            let mut best = 0f64;
            let mut stack = vec![(start.clone(), 0usize)];
            while let Some((g, fixed)) = stack.pop() {
                if fixed == n {
                    best = best.max(score(&g, play));
                    continue;
                }
                for from in fixed..n {
                    let mut next = g.clone();
                    if (fixed + 1..=from).rev().all(|q| next.step_in_place(&Action::SwapJokersLeft(q)).is_ok()) {
                        stack.push((next, fixed + 1));
                    }
                }
            }
            best
        };
        let (mut builds, mut plays) = (0usize, 0usize);
        let (mut old_hits, mut new_hits, mut final_hits) = (0usize, 0usize, 0usize);
        let (mut old_sum, mut new_sum, mut final_sum) = (0f64, 0f64, 0f64);
        let mut worse = 0usize;
        while builds < 400 {
            let count = 2 + builds % 5;
            let mut jokers: Vec<(&str, Option<EditionKind>)> = Vec::new();
            while jokers.len() < count {
                let key = pool[next(pool.len())];
                let edition = if next(6) == 0 { Some(EditionKind::Polychrome) } else { None };
                jokers.push((key, edition));
            }
            let seed = format!("TYPES{builds}");
            let Ok(start) = std::panic::catch_unwind(|| dealt(&seed, &jokers)) else { continue };
            let mut memo = Memo::default();
            let Some((selection, _)) = best_selection(&start, 7, &mut memo) else { continue };
            builds += 1;
            let reference = Action::PlayHand(selection.to_vec());
            let old = apply(&start, arrangement(&start, &reference, &[]).map(|a| a.order));
            let new = apply(&start, choose(&start, 7, false));
            for play in by_type(&start, 7, &mut memo) {
                let best = best_for(&start, &play);
                if best <= 0. {
                    continue;
                }
                plays += 1;
                let (o, n) = (score(&old, &play) / best, score(&new, &play) / best);
                let mut last = new.clone();
                for drag in for_play(&new, &play) {
                    last.step_in_place(&drag).unwrap();
                }
                let f = score(&last, &play) / best;
                old_hits += usize::from(o >= 1. - 1e-9);
                new_hits += usize::from(n >= 1. - 1e-9);
                final_hits += usize::from(f >= 1. - 1e-9);
                worse += usize::from(n < o - 1e-9);
                (old_sum, new_sum, final_sum) = (old_sum + o, new_sum + n, final_sum + f);
            }
        }
        let pct = |k: usize| 100. * k as f64 / plays as f64;
        println!("builds {builds}, plays (best of each hand type) {plays}");
        println!("  kept order, before: best order for the play in {:.1}%, mean {:.4} of best", pct(old_hits), old_sum / plays as f64);
        println!("  kept order, now:    best order for the play in {:.1}%, mean {:.4} of best ({} plays lower than before)", pct(new_hits), new_sum / plays as f64, worse);
        println!("  arranged for the play itself: {:.1}%, mean {:.4} of best", pct(final_hits), final_sum / plays as f64);
    }

    /// Not a check: prints what one arrangement costs as jokers and hand cards grow.
    /// `cargo test --release --lib cost_by -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn cost_by_joker_and_hand_count() {
        let pool = [
            "j_cavendish", "j_card_sharp", "j_ramen", "j_blueprint", "j_joker", "j_jolly", "j_misprint",
            "j_abstract", "j_stuntman", "j_supernova", "j_gros_michel", "j_brainstorm",
        ];
        let extra = ["H_A", "S_K", "D_Q", "C_J", "H_T", "S_9", "D_8", "C_7"];
        for more_cards in [0usize, 8] {
            for wanted in [2usize, 3, 5, 7, 9, 12] {
                let mut g = at_hand(&[]);
                for key in pool.iter().take(wanted) {
                    if g.debug_add(&AddSpec::new(AddKey::parse(key).unwrap())).is_err() {
                        break;
                    }
                }
                for key in extra.iter().take(more_cards) {
                    g.debug_add(&AddSpec::new(AddKey::parse(key).unwrap())).unwrap();
                }
                let rounds = 100u64;
                let clock = std::time::Instant::now();
                let mut drags = 0;
                for salt in 0..rounds {
                    drags = plan(&g, salt).len();
                }
                let first = clock.elapsed().as_secs_f64() * 1e6 / rounds as f64;
                let mut settled = g.clone();
                arrange(&mut settled, 0);
                let clock = std::time::Instant::now();
                for salt in 0..rounds {
                    plan(&settled, salt);
                }
                let kept = clock.elapsed().as_secs_f64() * 1e6 / rounds as f64;
                let clock = std::time::Instant::now();
                for salt in 0..rounds {
                    best_selection(&g, salt, &mut Memo::default());
                }
                let reference = clock.elapsed().as_secs_f64() * 1e6 / rounds as f64;
                println!(
                    "jokers {:2} hand {:2}: from a bad order {first:7.0} us ({drags:2} drags) | already arranged {kept:7.0} us | finding the best play alone {reference:6.0} us",
                    g.gs.areas.jokers().len(),
                    g.gs.areas.hand().len(),
                );
            }
        }
    }

    #[test]
    fn nothing_moves_with_one_joker_or_outside_a_run() {
        assert!(plan(&at_hand(&["j_cavendish"]), 7).is_empty());
        assert!(plan(&at_hand(&[]), 7).is_empty());
    }

    #[test]
    fn a_shop_plans_for_the_next_hand() {
        let mut g = at_hand(&["j_cavendish", "j_joker"]);
        // Leave the hand phase without changing the jokers: the plan must be the same swap.
        g.debug_set(jackdaw_core::debug::SetField::Chips(1e9));
        let (selection, _) = best_selection(&g, 7, &mut Memo::default()).unwrap();
        g.step(&Action::PlayHand(selection.to_vec())).unwrap();
        assert_ne!(g.gs.phase, Phase::SelectingHand);
        assert_eq!(plan(&g, 7), vec![Action::SwapJokersLeft(1)]);
    }

    /// The shop after the first blind, holding these jokers in this order.
    fn in_shop(jokers: &[&str]) -> Game {
        let mut g = at_hand(jokers);
        g.debug_set(jackdaw_core::debug::SetField::Chips(1e9));
        let (selection, _) = best_selection(&g, 7, &mut Memo::default()).unwrap();
        g.step(&Action::PlayHand(selection.to_vec())).unwrap();
        g.step(&Action::CashOut).unwrap();
        assert_eq!(g.gs.phase, Phase::Shop);
        g
    }

    /// Review of 2026-11-26: after a sale the lane arranges what is left, so the number shown
    /// for the sale has to be measured in that order. Blueprint repeats Cavendish here; with
    /// Cavendish sold it belongs in front of the Joker, and the row used to be measured with
    /// Blueprint left at the right end, repeating nothing.
    #[test]
    fn a_sale_is_measured_in_the_order_the_run_will_then_play() {
        let g = in_shop(&["j_joker", "j_blueprint", "j_cavendish"]);
        let sell = Action::SellCard { area: jackdaw_core::area::AreaId::Jokers, index: 2 };
        let shown = crate::lookahead::what_if(&g, &[], &sell, 4, 7, false, true, &mut Memo::default()).unwrap();
        let mut sold = g.clone();
        sold.step(&sell).unwrap();
        arrange(&mut sold, 7);
        assert_eq!(keys(&sold), ["j_blueprint", "j_joker"], "the lane does not re-arrange here: no test");
        let real = crate::lookahead::baseline(&sold, 4, 7, true, &mut Memo::default(), false).unwrap();
        assert!(
            (shown.log_score - real.log_score).abs() < 1e-6,
            "shown {} against {} once sold",
            shown.log_score,
            real.log_score
        );
    }

    /// The same for the build as it is: selecting a blind first moves a Dagger to the right
    /// end, and one that has eaten adds mult, which then stands behind the multiplier. The
    /// lane arranges again at the hand, so the baseline has to do so too.
    #[test]
    fn the_baseline_is_measured_in_the_order_the_next_hand_will_have() {
        let mut g = in_shop(&["j_ceremonial", "j_cavendish"]);
        let id = g.gs.areas.jokers()[0].sort_id;
        g.gs.areas.card_mut(id).unwrap().ability.mult = 20.;
        let shown = crate::lookahead::baseline(&g, 4, 7, true, &mut Memo::default(), false).unwrap();
        let mut next = g.clone();
        next.set_roll_bound(Some(RollBound::Low));
        assert!(advance(&mut next, true));
        assert_eq!(keys(&next), ["j_cavendish", "j_ceremonial"], "the Dagger was not moved to the right end: no test");
        arrange(&mut next, 7);
        assert_eq!(keys(&next), ["j_ceremonial", "j_cavendish"]);
        let real = crate::lookahead::strength(&next, 4, 7, &mut Memo::default()).unwrap();
        assert!(
            (shown.log_score - real.log_score).abs() < 1e-6,
            "shown {} against {} at the hand",
            shown.log_score,
            real.log_score
        );
    }

    /// When a what-if has to arrange the build again before measuring it. A plain sale does
    /// not (most rows of a shop are sales, and arranging after each cost a fifth more
    /// environment time); a sale next to a copying joker, a joker gained and a joker moved do.
    #[test]
    fn a_build_is_arranged_again_only_when_its_order_can_have_changed() {
        use crate::lookahead::needs_arranging;
        let sell = |index: usize| Action::SellCard { area: jackdaw_core::area::AreaId::Jokers, index };
        let plain = in_shop(&["j_joker", "j_cavendish", "j_blue_joker"]);
        assert!(!needs_arranging(&plain, &plain));
        let mut sold = plain.clone();
        sold.step(&sell(1)).unwrap();
        assert!(!needs_arranging(&plain, &sold));
        let mut moved = plain.clone();
        moved.step(&Action::SwapJokersLeft(2)).unwrap();
        assert!(needs_arranging(&plain, &moved));
        let mut gained = plain.clone();
        gained.debug_add(&AddSpec::new(AddKey::parse("j_jolly").unwrap())).unwrap();
        assert!(needs_arranging(&plain, &gained));
        let copying = in_shop(&["j_joker", "j_blueprint", "j_cavendish"]);
        let mut sold = copying.clone();
        sold.step(&sell(2)).unwrap();
        assert!(needs_arranging(&copying, &sold));
    }

    /// The guaranteed score of the best play on offer under the order `g` has now, found
    /// the plain way: every selection of one to five cards, scored by the engine.
    fn best_on_offer(g: &Game) -> f64 {
        let n = g.gs.areas.hand().len();
        crate::candidates::selections(n, 1, 5, None, 7)
            .into_iter()
            .filter_map(|sel| value(g, &Action::PlayHand(sel.to_vec()), RollBound::Low))
            .filter(|s| s.is_finite())
            .fold(0f64, f64::max)
    }

    /// Review of 2026-11-26. The policy is shown every play, so the order has to serve the
    /// best play ON OFFER. A copying joker's best target can depend on which cards are played
    /// and which stay in hand (Blackboard needs every held card black), and a reference play
    /// taken from a shortlist that ignores jokers moved Blueprint away from that target: the
    /// best play then scored about 0.6 of what it had scored in the order the jokers were bought.
    #[test]
    fn the_best_play_on_offer_never_scores_lower_after_arranging() {
        let sets: [&[&str]; 4] = [
            &["j_joker", "j_blueprint", "j_blackboard"],
            &["j_joker", "j_blackboard", "j_blueprint"],
            &["j_blackboard", "j_joker", "j_brainstorm"],
            &["j_joker", "j_brainstorm", "j_blackboard"],
        ];
        let (mut moved, mut higher) = (0, 0);
        for set in sets {
            let jokers: Vec<(&str, Option<EditionKind>)> = set.iter().map(|key| (*key, None)).collect();
            for seed in 0..20 {
                let mut g = dealt(&format!("OFFER{seed}"), &jokers);
                let before = best_on_offer(&g);
                let drags = plan_at_hand(&g, 7);
                moved += usize::from(!drags.is_empty());
                for drag in &drags {
                    g.step(drag).unwrap();
                }
                let after = best_on_offer(&g);
                assert!(
                    after >= before * (1. - 1e-9),
                    "{set:?}, seed {seed}: the best play on offer fell from {before} to {after}"
                );
                higher += usize::from(after > before * (1. + 1e-9));
            }
        }
        // The helper still does its job where the bought order is a poor one.
        assert!(moved >= 20 && higher >= 20, "moved {moved}, higher {higher}");
    }
}
