use crate::features::{Board, C, D, E};
use crate::lookahead::{self, Strength};
use jackdaw_core::hand_eval::{EvalCard, EvalFlags, get_poker_hand_info};
use jackdaw_core::{action::Action, game::Game, rng::RollBound, state::Phase};
use jackdaw_data::centers;
use jackdaw_env::{
    action::{ActionType, FactoredAction, Selection, Targets, consumable_target_info, to_engine},
    mask::{ActionMask, Legality},
};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

/// The error of a state in which the screen offers nothing at all. The game can get there by
/// itself (see `simulation::stuck_tests`); the lane ends such a run as a loss.
pub(crate) const NO_CHOICES: &str = "public state offered no actionable choices";

pub struct Choice {
    pub a: FactoredAction,
    pub engine: Action,
    pub row: [f32; C],
    /// Free joker drags the lane makes on the real run before `engine`. Empty except for a
    /// blind selection that feeds a chosen joker to the Ceremonial Dagger.
    pub before: Vec<Action>,
}
impl Choice {
    pub fn explain(&self) -> Value {
        json!({"action_type":self.a.action_type.index(),"entity_target":self.a.entity_target,
            "card_target":self.a.card_target.map(|s|s.to_vec()),"engine_action":self.engine.to_json(),
            "preview_valid":self.row[7]!=0.,"log_score_low":self.row[8],"log_score_high":self.row[9],
            "conditional_on_hidden_world":self.row[12]!=0., "hand_type_id":self.row[17], "certified_public_score":self.row[19]!=0.})
    }
}
#[derive(Clone, Copy)]
struct Item {
    a: FactoredAction,
    quality: f32,
    summary: Summary,
    draw: [f32; 8],
    tie: u64,
}
pub(crate) fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb) ^ (x >> 31);
    x
}
#[derive(Clone, Copy, Default)]
struct Summary {
    hand: u8,
    scoring: u8,
    held: f32,
    estimate: f32,
    discard: f32,
    // Diversity witnesses, not another score calculator. Their scores still come only
    // from bounded engine execution. In particular, copies/order are not approximated.
    effects: [u8; 6],
    resources: u16,
    /// Which cards of the selection score (bit k: its k-th card).
    pub(crate) scoring_bits: u8,
}
struct HandAnalysis {
    eval: Vec<EvalCard>,
    chips: Vec<f32>,
    retained: Vec<f32>,
    stone: Vec<bool>,
    effects: Vec<[u8; 5]>,
    resources: Vec<u16>,
    total_resources: u16,
    levels: [(f32, f32); 12],
    flags: EvalFlags,
    splash: bool,
    total_held: f32,
    chad: bool,
}
impl HandAnalysis {
    fn new(g: &Game, b: &Board) -> Self {
        let baron = g.has_joker_center(centers::J_BARON);
        let mut eval = Vec::new();
        let mut chips = Vec::new();
        let mut retained = Vec::new();
        let mut stone = Vec::new();
        let mut effects = Vec::new();
        let mut resources = Vec::new();
        let photo = g.has_joker_center(centers::J_PHOTOGRAPH);
        let pareidolia = g.has_joker_center(centers::J_PAREIDOLIA);
        for (i, c) in g.gs.areas.hand().iter().enumerate() {
            eval.push(g.eval_cards(std::iter::once(c))[0]);
            let value = if i < E {
                &b.entities[i * D..(i + 1) * D]
            } else {
                &[]
            };
            let visible = !value.is_empty() && value[5] == 0. && value[6] == 0.;
            let rank = if visible {
                (value[3] * 14.).round() as usize
            } else {
                0
            };
            let is_steel = visible && c.center == centers::M_STEEL;
            let is_stone = visible && c.is_stone();
            stone.push(is_stone);
            let face = !is_stone && (pareidolia || (11..=13).contains(&rank));
            effects.push(if visible {
                [
                    u8::from(c.center == centers::M_GLASS),
                    u8::from(value[11] == 0.25),
                    u8::from(value[10] == 0.75),
                    u8::from(c.center == centers::M_MULT || value[10] == 0.5),
                    u8::from(photo && face),
                ]
            } else {
                [0; 5]
            });
            resources.push(
                u16::from(visible && value[11] == 0.5)
                    + u16::from(visible && c.center == centers::M_GOLD),
            );
            let held = (f32::from(is_steel) + f32::from(baron && rank == 13))
                * (1. + f32::from(visible && value[11] == 0.25));
            retained.push(held);
            chips.push(if visible {
                rank.min(10) as f32 + f32::from(rank == 14) + value[20].exp_m1()
            } else {
                0.
            });
        }
        let total_held = retained.iter().sum();
        let total_resources = resources.iter().sum();
        Self {
            eval,
            chips,
            retained,
            stone,
            effects,
            resources,
            total_resources,
            total_held,
            flags: g.eval_flags(),
            splash: g.has_joker_center(centers::J_SPLASH),
            chad: g.has_joker_center(centers::J_HANGING_CHAD),
            levels: std::array::from_fn(|i| {
                (g.gs.hands[i].chips as f32, g.gs.hands[i].mult as f32)
            }),
        }
    }
    fn classify(&self, sel: &Selection) -> Summary {
        let ix = sel.as_slice();
        if ix.is_empty() {
            return Summary::default();
        }
        let mut cards = [self.eval[ix[0] as usize]; 5];
        for (out, &i) in cards.iter_mut().zip(ix) {
            *out = self.eval[i as usize];
        }
        let info = get_poker_hand_info(&cards[..ix.len()], self.flags);
        let Some(hand) = info.hand else {
            return Summary::default();
        };
        let (mut chips, mult) = self.levels[hand.index()];
        let mut held = self.total_held;
        let mut scoring = 0;
        let mut scoring_bits = 0u8;
        let mut effects = [0; 6];
        let mut resources = self.total_resources;
        for (pos, &i) in ix.iter().enumerate() {
            let i = i as usize;
            held -= self.retained[i];
            resources -= self.resources[i];
            if self.splash || self.stone[i] || info.scoring.as_slice().contains(&(pos as u8)) {
                scoring_bits |= 1 << pos;
                chips += self.chips[i];
                for (out, effect) in effects.iter_mut().zip(self.effects[i]) {
                    *out += effect;
                }
                if scoring == 0 && self.chad {
                    effects[5] = self.effects[i].iter().sum();
                }
                scoring += 1;
            }
        }
        let base = (chips.max(0.) * mult.max(0.)).ln_1p();
        let estimate = 100. * (base + held * 1.5f32.ln()) - 0.04 * ix.len() as f32;
        let discard = ix.len() as f32 * 25. - base * 24. + held * 30.;
        Summary {
            hand: (12 - hand.index()) as u8,
            scoring,
            held,
            estimate,
            discard,
            effects,
            resources,
            scoring_bits,
        }
    }
}
// Enumerate the normal hand fully. For oversized hands, also draw bounded combinations across
// the whole hand, so late positions are represented without a combinatorial explosion.
pub(crate) fn selections(
    n: usize,
    lo: usize,
    hi: usize,
    forced: Option<usize>,
    salt: u64,
) -> Vec<Selection> {
    let mut out = Vec::new();
    let limit = n.min(14);
    let upper = hi.min(n).min(5);
    let lower = lo.min(upper);
    for count in lower..=upper {
        if count == 0 {
            if forced.is_none() {
                out.push(Selection::new(&[]).unwrap())
            }
            continue;
        }
        if count > limit {
            continue;
        }
        let mut ix: Vec<usize> = (0..count).collect();
        loop {
            if forced.is_none_or(|i| ix.contains(&i)) {
                out.push(Selection::new(&ix).unwrap());
            }
            let Some(j) = (0..count).rev().find(|&j| ix[j] < limit - count + j) else {
                break;
            };
            ix[j] += 1;
            for k in j + 1..count {
                ix[k] = ix[k - 1] + 1;
            }
        }
        if n > limit {
            let mut seen = HashSet::new();
            for attempt in 0..192 {
                let mut x = mix(salt ^ ((count * 199 + attempt) as u64));
                let mut cards = Vec::new();
                if let Some(i) = forced {
                    cards.push(i);
                }
                while cards.len() < count {
                    x = mix(x.wrapping_add(17));
                    let i = x as usize % n;
                    if !cards.contains(&i) {
                        cards.push(i);
                    }
                }
                cards.sort_unstable();
                if cards.iter().any(|i| *i >= limit) && seen.insert(cards.clone()) {
                    if let Some(s) = Selection::new(&cards) {
                        out.push(s)
                    }
                }
            }
        }
    }
    out
}
mod preview_rank;

/// Which enumerated plays are scored exactly (`Options::exact_top`): all of them with `top`
/// zero; else the `top` best by the joker-blind estimate, and the best of each hand type and
/// of each size by it (so every kind of play keeps an exactly scored representative).
fn exact_choice(common: &[(Selection, Summary)], top: usize) -> Vec<bool> {
    exact_choice_by(common, top, |j| f64::from(common[j].1.estimate))
}

/// [`exact_choice`] with the plays ranked by `key` (larger first).
fn exact_choice_by(common: &[(Selection, Summary)], top: usize, key: impl Fn(usize) -> f64) -> Vec<bool> {
    if top == 0 || common.len() <= top {
        return vec![true; common.len()];
    }
    let keys: Vec<f64> = (0..common.len()).map(&key).collect();
    let mut order: Vec<usize> = (0..common.len()).collect();
    order.sort_by(|&a, &b| keys[b].total_cmp(&keys[a]).then(a.cmp(&b)));
    let mut on = vec![false; common.len()];
    for &i in &order[..top] {
        on[i] = true;
    }
    let mut class = [false; 16];
    let mut size = [false; 8];
    for &i in &order {
        let (sel, summary) = &common[i];
        let (h, s) = (usize::from(summary.hand).min(15), sel.len().min(7));
        if !class[h] || !size[s] {
            on[i] = true;
            class[h] = true;
            size[s] = true;
        }
    }
    on
}

pub(crate) fn value(g: &Game, a: &Action, bound: RollBound) -> Option<f64> {
    outcome(g, a, bound).map(|(total, _)| total)
}
/// What a play scores and the dollars its scoring pays, at a roll endpoint.
pub(crate) fn outcome(g: &Game, a: &Action, bound: RollBound) -> Option<(f64, f64)> {
    let mut trial = { let _c = crate::prof::scope(crate::prof::CLONE); g.clone() };
    trial.set_roll_bound(Some(bound));
    // A hand play stops once it is scored: the rest of its step (discard, draw, end of the
    // round) cannot change the record read here. Equal to stepping it in full
    // (`outcome_by_full_step`, compared in the tests).
    trial.score_play_in_place(a).ok()?.map(|s| (s.total, s.dollars))
}

/// [`outcome`] the way it was computed before the score-only engine path: the whole step.
#[cfg(test)]
pub(crate) fn outcome_by_full_step(g: &Game, a: &Action, bound: RollBound) -> Option<(f64, f64)> {
    let mut trial = g.clone();
    trial.set_roll_bound(Some(bound));
    trial.step_in_place(a).ok()?;
    trial.gs.sim.last_score.map(|s| (s.total, s.dollars))
}
/// Whether selling the joker at this place ends the rule of the boss blind in play:
/// Luchador does it for any boss (card.lua:2355-2360), and Verdant Leaf ends with the sale
/// of any joker (the engine's shop.rs). Both are written on the cards the player sees.
fn lifts_the_boss(g: &Game, joker: Option<u32>) -> bool {
    let Some(blind) = g.gs.blind.as_ref().filter(|b| b.boss && !b.disabled) else {
        return false;
    };
    if blind.key.is_some_and(|k| k.get().key == "bl_final_leaf") {
        return true;
    }
    joker.and_then(|i| g.gs.areas.jokers().get(i as usize)).is_some_and(|c| c.center.get().key == "j_luchador" && !c.debuff)
}
/// The card actions some jokers pay for although they score nothing more, as (type, selection)
/// of hand indices, in the order they are reserved. Measured on 2026-11-27 (white stake, the
/// scripted policy of `special_play_audit.py`), the score-ordered list offered a lone 6 for
/// Sixth Sense at 12% of the hand decisions where one was possible, a single-card discard for
/// Trading Card at 53%, a discard of three face cards for Faceless Joker at 89%, and the whole
/// Castle suit at 90%. Each witness is reserved whenever its joker is held without a debuff
/// and the hand has the cards, also when the joker would not pay this time (Sixth Sense and
/// Trading Card only pay on the round's first hand or discard): it costs one or two of the
/// 64 places, and the policy learns when to use it. At most five cards per discard.
pub(crate) fn special_witnesses(g: &Game) -> Vec<(ActionType, Vec<usize>)> {
    let hand: Vec<&jackdaw_core::card::Card> = g.gs.areas.hand().iter().collect();
    let held = |key: &str| g.gs.areas.jokers().iter().any(|c| c.center.get().key == key && !c.debuff);
    let pareidolia = held("j_pareidolia");
    let mut out = Vec::new();
    let mut discard_where = |keep: &dyn Fn(&jackdaw_core::card::Card) -> bool, at_least: usize| {
        let cards: Vec<usize> = (0..hand.len()).filter(|&i| keep(hand[i])).take(5).collect();
        if cards.len() >= at_least {
            out.push((ActionType::Discard, cards));
        }
    };
    if held("j_faceless") {
        discard_where(&|c| c.is_face(false, pareidolia), 3);
    }
    if held("j_castle") {
        let suit = g.gs.current_round.castle_card;
        discard_where(&|c| !c.is_stone() && c.base.is_some_and(|b| b.suit == suit), 1);
    }
    if held("j_mail") {
        let rank = g.gs.current_round.mail_card;
        discard_where(&|c| !c.is_stone() && c.base.is_some_and(|b| b.value == rank), 1);
    }
    if held("j_hit_the_road") {
        discard_where(&|c| c.get_id() == Some(11), 1);
    }
    if held("j_sixth_sense") {
        if let Some(i) = (0..hand.len()).find(|&i| hand[i].get_id() == Some(6)) {
            out.push((ActionType::PlayHand, vec![i]));
        }
    }
    if held("j_trading") {
        // The two lowest cards, each alone: what a player gives up for $3.
        let mut order: Vec<usize> = (0..hand.len()).collect();
        order.sort_by_key(|&i| (hand[i].get_id().unwrap_or(0), i));
        for &i in order.iter().take(2) {
            out.push((ActionType::Discard, vec![i]));
        }
    }
    out
}
/// Dollars as a money column shows them.
fn shown_money(dollars: f64) -> f32 {
    (dollars / crate::features::MONEY_SCALE).clamp(-5., 5.) as f32
}
/// Optional candidate arithmetic. The defaults reproduce the schema-6 table exactly.
#[derive(Clone, Copy)]
pub struct Options {
    /// Offer the zero-cost reorder and sort actions of the engine.
    pub free_moves: bool,
    /// Score every enumerated play (low endpoint) and rank plays by that engine result.
    pub exhaustive: bool,
    /// Sampled hands per build-strength estimate; zero disables what-if arithmetic.
    pub lookahead: usize,
    /// Sampled refills per discard candidate; zero disables the discard lookahead.
    pub discard_samples: usize,
    /// Do not offer two run-level actions that a usable consumable makes pointless: selling a
    /// held consumable that could be used right now, and buying a shop consumable into a slot
    /// when the engine also offers to buy and use it at once. Using, or leaving it, remains.
    pub must_use: bool,
    /// Keep the jokers in the best-scoring order found (see `order.rs`); the policy has no
    /// reorder actions of its own when `free_moves` is off.
    pub auto_order: bool,
    /// With `auto_order`: offer the choices a joker's place stands for as extra candidates.
    /// So far one kind: selecting a blind while feeding a chosen joker to the Dagger.
    pub order_choices: bool,
    /// Measure the consequence of selling a joker only in the shop. Outside it the sale stays
    /// on offer with empty consequence columns. (Sales are about three of every four what-ifs.)
    pub sell_what_if_shop_only: bool,
    /// At a hand decision, measure the consequence of selling a joker only when the sale
    /// lifts the boss's rule: Luchador under a boss blind, any joker under Verdant Leaf.
    /// The other sales stay on offer there with empty consequence columns. In the shop and
    /// in a pack every sale is measured as before: in a pack the numbers say which joker to
    /// sell for room, and a frozen policy lost 0.17 blinds without them (2026-11-26).
    pub sell_what_if_boss_only: bool,
    /// Play the cards of a hand in the best order found (see `cards.rs`): a previewed play
    /// whose cards score more in another order shows that score, and choosing it drags the
    /// hand cards into place first. The policy has no drag actions when `free_moves` is off.
    pub card_order: bool,
    /// Do not offer the sale of a joker at the end of a round or at the blind selection.
    /// The shop lies between the two, with the same jokers and the same consequences, so
    /// nothing is lost; the sales stay on offer in the shop, in a pack and during a hand.
    pub no_sales_between_rounds: bool,
    /// Fill the money columns (48..52): a previewed play shows the dollars it pays at both
    /// roll endpoints, and a run-level action with a what-if shows by how much the income of
    /// the next round changes. Public arithmetic on the reconstruction, like the previews.
    pub money: bool,
    /// Reserve candidates for the plays and discards some jokers pay for although they score
    /// nothing more, so a list ordered by score may leave them out (see `special_witnesses`).
    pub special_witnesses: bool,
    /// With `exhaustive`: score exactly only the plays most likely to matter, the top `exact_top`
    /// by the joker-blind estimate and the best of each hand type and each size by it; the other
    /// plays are ranked by the estimate. Zero scores every play (12-01: a speed option).
    pub exact_top: usize,
    /// Before the next round is measured (the build what-ifs, the money columns), make the
    /// discard the jokers that pay for discards want (`lookahead::intended_discard`), so what
    /// they pay shows. Off: unchanged (12-01).
    pub intended_discards: bool,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            free_moves: true,
            exhaustive: false,
            lookahead: 0,
            discard_samples: 0,
            must_use: false,
            auto_order: false,
            order_choices: false,
            sell_what_if_shop_only: false,
            sell_what_if_boss_only: false,
            card_order: false,
            no_sales_between_rounds: false,
            money: false,
            special_witnesses: false,
            exact_top: 0,
            intended_discards: false,
        }
    }
}
/// At most this many run-level candidates per state get a what-if.
const WHAT_IF_LIMIT: usize = 12;
/// At most this many discard candidates per state get a sampled refill estimate.
const DISCARD_LIMIT: usize = 8;
pub fn build(
    g: &Game,
    b: &Board,
    k: usize,
    budget: usize,
    free: u8,
    salt: u64,
    opts: Options,
) -> Result<(Vec<Choice>, usize, usize, Option<Strength>), String> {
    let mut mask = ActionMask::of(g, Legality::Vanilla);
    if free >= 6 || !opts.free_moves {
        mask.forbid_free_moves();
    }
    let n = mask.card_mask.len().min(256);
    let mut pool: Vec<Item> = Vec::new();
    let mut aura_groups = HashSet::new();
    let mut adjacent_swaps = HashSet::new();
    let mut generated = 0usize;
    let mut add = |a: FactoredAction, q: f32, summary: Summary| {
        // Preserve existing tie values for surviving actions, including those after aliases.
        let ix = generated;
        generated += 1;
        // Left(i+1) and Right(i) exchange exactly the same adjacent pair. Deduplicate
        // only these syntactic aliases, by area and public index; never inspect card
        // identities or drop sorting modes, which also set persistent hand_sort.
        let swap = match a.action_type {
            ActionType::SwapJokersLeft | ActionType::SwapHandLeft => a
                .entity_target
                .and_then(|i| i.checked_sub(1))
                .map(|i| (a.action_type, i)),
            ActionType::SwapJokersRight => a.entity_target.map(|i| (ActionType::SwapJokersLeft, i)),
            ActionType::SwapHandRight => a.entity_target.map(|i| (ActionType::SwapHandLeft, i)),
            _ => None,
        };
        if swap.is_some_and(|key| !adjacent_swaps.insert(key)) {
            return;
        }
        let draw = if a.action_type == ActionType::Discard {
            a.card_target
                .map_or([0.; 8], |s| b.draw.for_cards(s.as_slice()))
        } else {
            [0.; 8]
        };
        pool.push(Item {
            a,
            quality: q,
            summary,
            draw,
            tie: mix(salt ^ (ix as u64).wrapping_mul(0x9e3779b97f4a7c15)),
        });
    };
    let common = if mask.allows(ActionType::PlayHand) || mask.allows(ActionType::Discard) {
        selections(
            n,
            mask.min_card_select,
            mask.max_card_select,
            mask.forced_card,
            salt,
        )
    } else {
        vec![]
    };
    let strategy = HandAnalysis::new(g, b);
    let common: Vec<_> = common
        .into_iter()
        .map(|sel| {
            let summary = strategy.classify(&sel);
            (sel, summary)
        })
        .collect();
    // Exhaustive mode: one engine score per enumerated play. The base estimate ignores
    // jokers, so with a real build it misses the best play in a measurable share of states.
    // The low-endpoint outcome of each play scored here, kept so that an offered play's preview
    // does not score it again (the same engine call on the same action).
    let mut low_outcomes: HashMap<Selection, (f64, f64)> = HashMap::new();
    // With `exact_top` the plays are ranked by a joker-aware estimate (`preview_rank`, a few
    // exactly scored probes with the scoring trace) before the top ones are scored exactly; the
    // probes' own scores are exact and kept. Plays left unscored are ranked by that estimate.
    let model = (opts.exhaustive && opts.exact_top > 0 && common.len() > opts.exact_top && mask.allows(ActionType::PlayHand))
        .then(|| preview_rank::ScoreModel::build(g, &common, &strategy.chips));
    let joker_aware: Vec<Option<f64>> = match &model {
        Some(m) => common.iter().map(|(sel, s)| m.estimate(sel, s)).collect(),
        None => Vec::new(),
    };
    let exact: Vec<Option<f64>> = if opts.exhaustive && mask.allows(ActionType::PlayHand) {
        let _timer = crate::prof::scope(crate::prof::EXHAUSTIVE);
        let scored = match &model {
            Some(_) => exact_choice_by(&common, opts.exact_top, |j| {
                joker_aware[j].unwrap_or_else(|| f64::from(common[j].1.estimate).exp_m1())
            }),
            None => exact_choice(&common, opts.exact_top),
        };
        common
            .iter()
            .zip(&scored)
            .map(|((sel, _), &on)| {
                let probed = model.as_ref().and_then(|m| m.probed.get(sel).copied());
                if sel.len() == 0 || !(on || probed.is_some()) {
                    None
                } else {
                    let low = probed.or_else(|| outcome(g, &Action::PlayHand(sel.to_vec()), RollBound::Low));
                    if let Some(found) = low {
                        low_outcomes.insert(*sel, found);
                    }
                    low.map(|(total, _)| total)
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    let best_exact = exact.iter().flatten().fold(0f64, |a, &x| a.max(x));
    for t in ActionType::ALL {
        if !mask.allows(t) {
            continue;
        }
        match t.targets() {
            Targets::None => add(FactoredAction::new(t), 0., Summary::default()),
            Targets::Cards => {
                for (j, (s, summary)) in common.iter().enumerate() {
                    let quality = if t == ActionType::Discard {
                        summary.discard
                    } else if let Some(score) = exact.get(j).copied().flatten() {
                        100. * score.max(0.).ln_1p() as f32
                    } else if let Some(est) = joker_aware.get(j).copied().flatten() {
                        100. * est.max(0.).ln_1p() as f32
                    } else {
                        summary.estimate
                    };
                    add(
                        FactoredAction {
                            action_type: t,
                            entity_target: None,
                            card_target: Some(*s),
                        },
                        quality,
                        *summary,
                    );
                }
            }
            Targets::Entity | Targets::EntityCards => {
                for (e, legal) in mask.entity_mask(t).unwrap_or(&[]).iter().enumerate() {
                    if !legal {
                        continue;
                    }
                    if opts.no_sales_between_rounds
                        && t == ActionType::SellJoker
                        && matches!(g.gs.phase, Phase::RoundEval | Phase::BlindSelect)
                    {
                        continue;
                    }
                    if opts.must_use {
                        let offered = |other: ActionType| {
                            mask.entity_mask(other)
                                .is_some_and(|m| m.get(e).copied().unwrap_or(false))
                        };
                        if (t == ActionType::SellConsumable && offered(ActionType::UseConsumable))
                            || (t == ActionType::BuyCard && offered(ActionType::BuyAndUse))
                        {
                            continue;
                        }
                    }
                    let base = FactoredAction::with_entity(t, e);
                    if t.targets() == Targets::EntityCards || t == ActionType::BuyAndUse {
                        let source = if t == ActionType::UseConsumable {
                            g.gs.areas.consumables()
                        } else if t == ActionType::BuyAndUse {
                            g.gs.areas.shop_jokers()
                        } else {
                            g.gs.areas.pack_cards()
                        };
                        let Some(card) = source.get(e) else {
                            continue;
                        };
                        let (_, configured_max, _) = consumable_target_info(card);
                        if let Some(lo) = g.selection_size(card.sort_id) {
                            let hi = configured_max.max(lo);
                            if card.center == centers::C_AURA {
                                aura_groups.insert((t, Some(e as u32)));
                            }
                            for s in selections(n, lo, hi, mask.forced_card, salt ^ e as u64) {
                                if !g.usable_with(
                                    card.sort_id,
                                    &s.to_vec(),
                                    t != ActionType::BuyAndUse,
                                ) {
                                    continue;
                                }
                                add(
                                    FactoredAction {
                                        card_target: Some(s),
                                        ..base
                                    },
                                    0.,
                                    Summary::default(),
                                );
                            }
                            continue;
                        }
                    }
                    add(base, 0., Summary::default());
                }
            }
        }
    }
    // Class and entity coverage precedes high quality plays, discards and stochastic diversity.
    let mut order: Vec<usize> = (0..pool.len()).collect();
    order.sort_unstable_by(|&a, &c| {
        pool[c]
            .quality
            .total_cmp(&pool[a].quality)
            .then_with(|| pool[a].tie.cmp(&pool[c].tie))
    });
    let mut picked = Vec::new();
    let mut taken = vec![false; pool.len()];
    let mut types = HashSet::new();
    let mut targets = HashSet::new();
    let push = |i: usize, p: &mut Vec<usize>, used: &mut [bool]| {
        if p.len() < k && !used[i] {
            p.push(i);
            used[i] = true;
        }
    };
    for &i in &order {
        if types.insert(pool[i].a.action_type) {
            push(i, &mut picked, &mut taken);
        }
    }
    // At most four distinct public draw witnesses before generic pruning: best single
    // suit, pair rank, trips rank (quads break ties), and straight window. These analytical
    // events use no scoring calls and do not claim optimal discards or union probabilities.
    let mut draw_witnesses = Vec::new();
    for metric in [2, 3, 4, 6] {
        if let Some(&i) = order
            .iter()
            .filter(|&&i| {
                pool[i].a.action_type == ActionType::Discard
                    && pool[i].draw[0] == 1.
                    && pool[i].draw[metric] > 0.
            })
            .max_by(|&&a, &&c| {
                pool[a].draw[metric]
                    .total_cmp(&pool[c].draw[metric])
                    .then_with(|| {
                        if metric == 4 {
                            pool[a].draw[5].total_cmp(&pool[c].draw[5])
                        } else {
                            std::cmp::Ordering::Equal
                        }
                    })
                    .then_with(|| pool[a].quality.total_cmp(&pool[c].quality))
                    .then_with(|| pool[c].tie.cmp(&pool[a].tie))
            })
        {
            if !draw_witnesses.contains(&i) {
                draw_witnesses.push(i);
                push(i, &mut picked, &mut taken);
            }
        }
    }
    // One strongest representative per attainable engine hand type. Break equal scores by
    // using fewer cards, preserving held steel and kings on High Card builds.
    let mut classes = HashSet::new();
    let mut priority = Vec::new();
    // Base poker score cannot discover e.g. a lone Glass King with Photograph/Chad/copies:
    // a mundane pair can rank above every such High Card. Reserve engine previews for
    // representatives of visible scoring effects, then the existing hand/size/held
    // diversity. This is a bounded witness set, not an estimate of Joker combinations.
    for effect in 0..6 {
        if let Some(&i) = order
            .iter()
            .filter(|&&i| {
                pool[i].a.action_type == ActionType::PlayHand && pool[i].summary.effects[effect] > 0
            })
            .max_by(|&&a, &&c| {
                pool[a].summary.effects[effect]
                    .cmp(&pool[c].summary.effects[effect])
                    .then_with(|| pool[a].quality.total_cmp(&pool[c].quality))
                    .then_with(|| pool[c].tie.cmp(&pool[a].tie))
            })
        {
            if !priority.contains(&i) {
                priority.push(i);
            }
        }
    }
    if opts.special_witnesses && g.gs.phase == Phase::SelectingHand {
        // Ahead of every other reserved play: these are the ones a score order never finds.
        let mut reserved = Vec::new();
        for (kind, cards) in special_witnesses(g) {
            let Some(selection) = Selection::new(&cards) else { continue };
            if let Some(i) = (0..pool.len()).find(|&i| pool[i].a.action_type == kind && pool[i].a.card_target == Some(selection)) {
                if !reserved.contains(&i) {
                    reserved.push(i);
                }
            }
        }
        priority.retain(|i| !reserved.contains(i));
        priority.splice(0..0, reserved);
    }
    for &i in &order {
        let item = pool[i];
        if item.a.action_type == ActionType::PlayHand && classes.insert(item.summary.hand) {
            priority.push(i);
        }
    }
    let mut sizes = HashSet::new();
    for &i in &order {
        let item = pool[i];
        if item.a.action_type == ActionType::PlayHand {
            let count = item.a.card_target.unwrap().len();
            if sizes.insert(count) {
                priority.push(i);
            }
        }
    }
    // A one-card High Card preserving the largest held effect is an important counterpoint
    // even when another archetype has the highest base score.
    if let Some(&i) = order
        .iter()
        .filter(|&&i| {
            pool[i].a.action_type == ActionType::PlayHand
                && pool[i].a.card_target.unwrap().len() == 1
        })
        .max_by(|&&a, &&c| {
            pool[a]
                .summary
                .held
                .total_cmp(&pool[c].summary.held)
                .then_with(|| pool[a].quality.total_cmp(&pool[c].quality))
        })
    {
        // Keep the held-effect counterpoint early without displacing all effect witnesses.
        priority.insert(priority.len().min(1), i);
    }
    if strategy.total_resources > 0 {
        // A lower-scoring clear can keep a Blue Seal planet or Gold income. Preview an
        // explicit resource-preserving alternative rather than letting every visible
        // score consume the same high-rank resource cards.
        if let Some(&i) = order
            .iter()
            .filter(|&&i| pool[i].a.action_type == ActionType::PlayHand)
            .max_by(|&&a, &&c| {
                pool[a]
                    .summary
                    .resources
                    .cmp(&pool[c].summary.resources)
                    .then_with(|| pool[a].quality.total_cmp(&pool[c].quality))
                    .then_with(|| pool[c].tie.cmp(&pool[a].tie))
            })
        {
            priority.insert(priority.len().min(2), i);
        }
    }
    for &i in &priority {
        push(i, &mut picked, &mut taken);
    }
    for &i in &order {
        let a = pool[i].a;
        if a.entity_target.is_some() && targets.insert((a.action_type, a.entity_target)) {
            push(i, &mut picked, &mut taken);
        }
    }
    // Aura has one legal card per editionless target. Keep each visible strategic alternative
    // before taking additional variants of ordinary plays and discards.
    for &i in &order {
        let a = pool[i].a;
        if aura_groups.contains(&(a.action_type, a.entity_target)) {
            push(i, &mut picked, &mut taken);
        }
    }
    for t in [ActionType::PlayHand, ActionType::Discard] {
        for &i in order
            .iter()
            .filter(|&&i| pool[i].a.action_type == t)
            .take((k / 5).max(1))
        {
            push(i, &mut picked, &mut taken);
        }
    }
    order.sort_unstable_by_key(|&i| pool[i].tie);
    for i in order {
        push(i, &mut picked, &mut taken);
        if picked.len() == k {
            break;
        }
    }
    let clipped = pool.len() - picked.len();
    let mut plays: Vec<usize> = picked
        .iter()
        .copied()
        .filter(|&i| pool[i].a.action_type == ActionType::PlayHand)
        .collect();
    plays.sort_unstable_by(|&a, &c| pool[c].quality.total_cmp(&pool[a].quality));
    let mut preview = HashSet::new();
    if opts.exhaustive {
        // Every offered play shows its engine score; the budget no longer rations them.
        preview.extend(plays);
    } else {
        for i in priority.into_iter().chain(plays) {
            if preview.len() >= budget / 2 {
                break;
            }
            if taken[i] {
                preview.insert(i);
            }
        }
    }
    let mut calls = exact.iter().flatten().count();
    let mut result = Vec::new();
    for i in picked {
        let item = pool[i];
        let a = to_engine(&item.a, g).map_err(|e| e.to_string())?;
        let mut outcomes = if preview.contains(&i) {
            calls += 2;
            // The low endpoint of a play the exhaustive pass scored is that same call's result.
            let known = match (&a, item.a.card_target) {
                (Action::PlayHand(cards), Some(sel)) if *cards == sel.to_vec() => low_outcomes.get(&sel).copied(),
                _ => None,
            };
            known.or_else(|| outcome(g, &a, RollBound::Low)).zip(outcome(g, &a, RollBound::High))
        } else {
            None
        };
        // The played cards in the best order found, when that scores more than as they lie.
        let mut before = vec![];
        if opts.card_order && outcomes.is_some() {
            if let Action::PlayHand(selection) = &a {
                if let Some(found) = crate::cards::best_order(g, selection) {
                    outcomes = Some((found.low, found.high));
                    before = found.drags;
                }
            }
        }
        let bounds = outcomes.map(|(low, high)| (low.0, high.0));
        let mut row = b.candidate(&item.a, item.quality, bounds);
        if opts.money && item.a.action_type == ActionType::PlayHand {
            if let Some((low, high)) = outcomes {
                // What the play pays, from the same two scorings as its preview.
                row[48] = shown_money(low.1);
                row[49] = shown_money(high.1);
            }
        }
        row[17] = item.summary.hand as f32;
        row[18] = item.summary.held / 8.;
        row[20] = item.summary.scoring as f32 / 5.;
        row[32..40].copy_from_slice(&item.draw);
        if opts.exhaustive && item.a.action_type == ActionType::PlayHand {
            if let Some((low, _)) = bounds {
                // Share of the best enumerated low score, and the exhaustive flag.
                row[45] = (low.max(0.) / best_exact.max(1.)).clamp(0., 1.) as f32;
                row[46] = 1.;
            }
        }
        result.push(Choice {
            a: item.a,
            engine: a,
            row,
            before,
        });
    }
    if result.is_empty() {
        return Err(NO_CHOICES.into());
    }
    // Selecting a blind with a Ceremonial Dagger held: next to the plain selection (the lane
    // keeps the Dagger where it eats nothing) one more per joker it may be fed. Same action
    // type, the joker as target, and the drags that set the feeding up.
    if opts.auto_order && opts.order_choices && g.gs.phase == Phase::BlindSelect {
        if let Some(at) = result.iter().position(|c| c.a.action_type == ActionType::SelectBlind) {
            let mut fed = Vec::new();
            for victim in crate::order::victims(g) {
                if result.len() + fed.len() >= k {
                    break;
                }
                let before = crate::order::feed(g, victim);
                let target = b.candidate(&FactoredAction::with_entity(ActionType::SellJoker, victim), 0., None)[1];
                if before.is_empty() || target < 0. {
                    continue;
                }
                let mut row = result[at].row;
                row[1] = target;
                fed.push(Choice {
                    a: result[at].a,
                    engine: Action::SelectBlind,
                    row,
                    before,
                });
            }
            result.splice(at + 1..at + 1, fed);
        }
    }
    let mut base = None;
    let mut memo = lookahead::Memo::default();
    if opts.lookahead > 0 {
        let hand_phase = g.gs.phase == Phase::SelectingHand;
        let reference = if hand_phase {
            let _timer = crate::prof::scope(crate::prof::CURRENT);
            lookahead::current(g, salt, &mut memo)
        } else {
            let _timer = crate::prof::scope(crate::prof::BASELINE);
            base = lookahead::baseline(g, opts.lookahead, salt, opts.auto_order, &mut memo, opts.intended_discards);
            base
        };
        if let Some(reference) = reference {
            let mut left = WHAT_IF_LIMIT;
            let income = if opts.money { lookahead::income_now(g, hand_phase, opts.auto_order, opts.intended_discards) } else { None };
            for choice in result.iter_mut() {
                use ActionType::*;
                let relevant = match choice.a.action_type {
                    SellJoker => {
                        let at_a_hand = g.gs.phase == Phase::SelectingHand;
                        g.gs.phase == Phase::Shop
                            || (!opts.sell_what_if_shop_only
                                && (!opts.sell_what_if_boss_only || !at_a_hand || lifts_the_boss(g, choice.a.entity_target)))
                    }
                    BuyCard | UseConsumable | RedeemVoucher | PickPackCard | BuyAndUse => true,
                    SkipBlind => !hand_phase,
                    _ => false,
                };
                // A blind selection that feeds the Dagger is measured too. (The drags of a
                // play only put its cards in order: its score is its preview.)
                let relevant = relevant || (choice.a.action_type == SelectBlind && !choice.before.is_empty());
                if !relevant || left == 0 {
                    continue;
                }
                left -= 1;
                calls += 1;
                let _timer = crate::prof::scope(crate::prof::WHAT_IF);
                // The change of the next round's income, for the actions that change the build
                // or the money. Not for skipping a blind (the walk then measures another
                // round) and not for the Dagger's meal.
                let pays = matches!(choice.a.action_type, SellJoker | BuyCard | UseConsumable | RedeemVoucher | PickPackCard | BuyAndUse);
                let (after, then) = lookahead::what_if_paid(
                    g,
                    &choice.before,
                    &choice.engine,
                    opts.lookahead,
                    salt,
                    hand_phase,
                    opts.auto_order,
                    pays && income.is_some(),
                    &mut memo,
                    opts.intended_discards,
                );
                if let (Some(now), Some(then)) = (income, then) {
                    choice.row[50] = shown_money(then - now);
                    choice.row[51] = 1.;
                }
                if let Some(after) = after {
                    choice.row[40] = 1.;
                    choice.row[41] = (after.log_score - reference.log_score).clamp(-4., 4.);
                    choice.row[42] = after.cover_one / 4.;
                    choice.row[43] = after.cover_all / 4.;
                    choice.row[44] = after.clear;
                }
            }
        }
    }
    // One-step sampled lookahead for discards, in the same consequence columns. It is
    // skipped when an offered play already clears the blind: then no discard is needed.
    if opts.discard_samples > 0 && g.gs.phase == Phase::SelectingHand {
        let clears = result
            .iter()
            .any(|c| c.a.action_type == ActionType::PlayHand && c.row[7] > 0. && c.row[10] >= 1.);
        if !clears {
            if let Some(reference) = lookahead::current(g, salt, &mut memo) {
                let mut left = DISCARD_LIMIT;
                for choice in result.iter_mut() {
                    if choice.a.action_type != ActionType::Discard || left == 0 {
                        continue;
                    }
                    left -= 1;
                    calls += 1;
                    if let Some(after) =
                        lookahead::after_discard(g, &choice.engine, opts.discard_samples, salt, &mut memo)
                    {
                        choice.row[40] = 1.;
                        choice.row[41] = (after.log_score - reference.log_score).clamp(-4., 4.);
                        choice.row[42] = after.cover_one / 4.;
                        choice.row[43] = after.cover_all / 4.;
                        choice.row[44] = after.clear;
                        choice.row[47] = 1.;
                    }
                }
            }
        }
    }
    Ok((result, calls, clipped, base))
}

#[cfg(test)]
mod score_play_tests {
    use super::*;
    use jackdaw_core::{
        card::EditionKind,
        debug::{AddKey, AddSpec, SetField},
        run::RunSpec,
    };

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Every hand selection of up to five cards, both roll endpoints, with the score trace on
    /// and off: scoring a play with the score-only engine path (`score_play_in_place`, which
    /// stops once the hand is scored) gives the same record, trace and errors as stepping it in
    /// full. Gold stake, several decks, jokers drawn from the whole pool with editions, and the
    /// round's chips sometimes set just short of the blind so that many plays end the round
    /// (the part of the step the fast path leaves out).
    #[test]
    fn a_play_scored_only_equals_its_full_step() {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let (mut compared, mut ended_round, mut refused) = (0usize, 0usize, 0usize);
        for (d, deck) in ["b_red", "b_plasma", "b_blue", "b_checkered", "b_erratic", "b_abandoned"].iter().enumerate() {
            for run in 0..4 {
                let mut g = Game::new_run(&RunSpec {
                    back: jackdaw_data::center_by_key(deck).unwrap(),
                    stake: 8,
                    seed: format!("SCOREONLY{d}x{run}"),
                    challenge: None,
                })
                .unwrap();
                g.step(&Action::SelectBlind).unwrap();
                for _ in 0..(3 + next(&mut rng) % 4) {
                    let id = jackdaw_data::POOL_JOKER[(next(&mut rng) % 150) as usize];
                    let mut spec = AddSpec::new(AddKey::parse(id.key()).unwrap());
                    spec.edition = match next(&mut rng) % 6 {
                        0 => Some(EditionKind::Foil),
                        1 => Some(EditionKind::Holo),
                        2 => Some(EditionKind::Polychrome),
                        _ => None,
                    };
                    let _ = g.debug_add(&spec);
                }
                for hand in 0..10 {
                    if g.gs.phase != Phase::SelectingHand && !crate::lookahead::advance(&mut g, false) {
                        break;
                    }
                    if hand % 2 == 1 {
                        if let Some(blind) = g.gs.blind.as_ref().map(|b| b.chips) {
                            g.debug_set(SetField::Chips(blind * 0.97));
                        }
                    }
                    let n = g.gs.areas.hand().len();
                    for mask in 1u32..(1 << n) {
                        if mask.count_ones() > 5 {
                            continue;
                        }
                        let play = Action::PlayHand((0..n).filter(|i| mask & (1 << i) != 0).collect());
                        for bound in [RollBound::Low, RollBound::High] {
                            for record in [false, true] {
                                let mut fast = g.clone();
                                fast.set_roll_bound(Some(bound));
                                fast.set_record_scoring(record);
                                let scored = fast.score_play_in_place(&play);
                                let mut full = g.clone();
                                full.set_roll_bound(Some(bound));
                                full.set_record_scoring(record);
                                let stepped = full.step_in_place(&play).map(|_| full.gs.sim.last_score);
                                assert_eq!(format!("{scored:?}"), format!("{stepped:?}"), "{deck} run {run} hand {hand} {play:?} {bound:?}");
                                assert_eq!(format!("{:?}", fast.last_play()), format!("{:?}", full.last_play()));
                                compared += 1;
                                refused += usize::from(stepped.is_err());
                                ended_round += usize::from(stepped.is_ok() && full.gs.phase != Phase::SelectingHand);
                            }
                        }
                        if mask % 17 == 0 {
                            for bound in [RollBound::Low, RollBound::High] {
                                assert_eq!(format!("{:?}", outcome(&g, &play, bound)), format!("{:?}", outcome_by_full_step(&g, &play, bound)));
                            }
                        }
                    }
                    // Move on with a random play of one to five cards, stepped in full.
                    let k = 1 + (next(&mut rng) % 5) as usize;
                    let mut cards: Vec<usize> = (0..n).collect();
                    for i in 0..n {
                        cards.swap(i, i + (next(&mut rng) as usize) % (n - i));
                    }
                    cards.truncate(k.min(n));
                    cards.sort_unstable();
                    if g.step_in_place(&Action::PlayHand(cards)).is_err() {
                        break;
                    }
                }
            }
        }
        eprintln!("compared {compared} scorings, {ended_round} of them ending the round, {refused} refused");
        assert!(compared > 50_000, "only {compared} scorings compared");
        assert!(ended_round > 5_000, "only {ended_round} plays ended the round");
    }
}

#[cfg(test)]
mod exact_choice_tests {
    use super::*;

    fn play(cards: &[usize], hand: u8, estimate: f32) -> (Selection, Summary) {
        (Selection::new(cards).unwrap(), Summary { hand, estimate, ..Summary::default() })
    }

    /// With `exact_top` zero every play is scored, as before the option existed.
    #[test]
    fn zero_scores_every_play() {
        let common: Vec<_> = (0..40).map(|i| play(&[i % 8], (i % 12) as u8, i as f32)).collect();
        assert!(exact_choice(&common, 0).iter().all(|&on| on));
        assert!(exact_choice(&common, 40).iter().all(|&on| on));
    }

    /// Otherwise the best `top` by estimate, and the best of each hand type and each size.
    #[test]
    fn the_top_and_the_best_of_each_kind_are_scored() {
        let mut common = Vec::new();
        for i in 0..60usize {
            let size = 1 + i % 5;
            let cards: Vec<usize> = (0..size).map(|k| (i + k) % 8).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
            common.push(play(&cards, (i % 9) as u8, (i * 7 % 60) as f32));
        }
        let on = exact_choice(&common, 10);
        let mut order: Vec<usize> = (0..common.len()).collect();
        order.sort_by(|&a, &b| common[b].1.estimate.total_cmp(&common[a].1.estimate));
        assert!(order[..10].iter().all(|&i| on[i]), "a play among the top ten by estimate is not scored");
        for hand in 0..9u8 {
            let best = order.iter().copied().find(|&i| common[i].1.hand == hand).unwrap();
            assert!(on[best], "the best play of hand type {hand} is not scored");
        }
        for size in 1..=5usize {
            if let Some(best) = order.iter().copied().find(|&i| common[i].0.len() == size) {
                assert!(on[best], "the best play of size {size} is not scored");
            }
        }
        assert!(on.iter().filter(|&&x| x).count() < common.len(), "everything was scored");
    }
}

/// For the preview audit (`simulation::preview_audit`): on this state, every enumerated play
/// scored exactly (the truth), and for each `top` whether the true best play gets an exact
/// score when the plays are ranked joker-blind and when they are ranked joker-aware
/// (`preview_rank`), with how many of the true top 12 do. Also the hand type and size of the
/// true best play.
#[cfg(test)]
pub(crate) fn ranking_audit(g: &Game, b: &Board, tops: &[usize], salt: u64) -> Option<RankingAudit> {
    let mask = ActionMask::of(g, Legality::Vanilla);
    if !mask.allows(ActionType::PlayHand) {
        return None;
    }
    let n = g.gs.areas.hand().len();
    let strategy = HandAnalysis::new(g, b);
    let common: Vec<_> = selections(n, mask.min_card_select, mask.max_card_select, mask.forced_card, salt)
        .into_iter()
        .map(|sel| {
            let s = strategy.classify(&sel);
            (sel, s)
        })
        .filter(|(sel, _)| sel.len() > 0)
        .collect();
    if common.len() < 2 {
        return None;
    }
    let truth: Vec<f64> = common
        .iter()
        .map(|(sel, _)| value(g, &Action::PlayHand(sel.to_vec()), RollBound::Low).unwrap_or(0.))
        .collect();
    let mut order: Vec<usize> = (0..common.len()).collect();
    order.sort_by(|&a, &b| truth[b].total_cmp(&truth[a]));
    let best = order[0];
    let top12: Vec<usize> = order.iter().copied().take(12).collect();
    let model = preview_rank::ScoreModel::build(g, &common, &strategy.chips);
    let aware: Vec<f64> = common
        .iter()
        .enumerate()
        .map(|(j, (sel, s))| model.estimate(sel, s).unwrap_or_else(|| f64::from(common[j].1.estimate).exp_m1()))
        .collect();
    let mut out = RankingAudit {
        plays: common.len(),
        probes: model.probed.len(),
        best_hand: common[best].1.hand,
        best_size: common[best].0.len(),
        best_score: truth[best],
        rows: Vec::new(),
    };
    for &top in tops {
        let blind = exact_choice(&common, top);
        let jok = exact_choice_by(&common, top, |j| aware[j]);
        let jok_or_probe: Vec<bool> = (0..common.len()).map(|j| jok[j] || model.probed.contains_key(&common[j].0)).collect();
        // The best play that gets an exact score: what the previews can then show at the top.
        let got = |on: &[bool]| (0..common.len()).filter(|&j| on[j]).map(|j| truth[j]).fold(0f64, f64::max);
        out.rows.push((
            top,
            blind[best] || truth[best] <= got(&blind) + 1e-9,
            jok_or_probe[best] || truth[best] <= got(&jok_or_probe) + 1e-9,
            got(&blind) / truth[best].max(1e-9),
            got(&jok_or_probe) / truth[best].max(1e-9),
            top12.iter().filter(|&&j| blind[j]).count(),
            top12.iter().filter(|&&j| jok_or_probe[j]).count(),
            jok_or_probe.iter().filter(|&&x| x).count(),
        ));
    }
    Some(out)
}

#[cfg(test)]
pub(crate) struct RankingAudit {
    pub plays: usize,
    pub probes: usize,
    pub best_hand: u8,
    pub best_size: usize,
    pub best_score: f64,
    /// (top, blind keeps the best, aware keeps the best, blind's best / true best, aware's,
    /// of the true top 12 blind scores, aware scores, plays aware scores exactly)
    pub rows: Vec<(usize, bool, bool, f64, f64, usize, usize, usize)>,
}
