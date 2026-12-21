//! The order of the cards of a play.
//!
//! Played cards score from left to right as they lie in the hand (the game sorts the chosen
//! cards by their place), and the mult is built in that order. A card that adds mult is worth
//! more in front of a card that multiplies it (a Glass Card, a Polychrome card, a King under
//! Triboulet), and Photograph and Hanging Chad act on the first card only. A player drags the
//! hand cards into place before playing. With `free_moves` off the policy has no drag actions,
//! so with the option `card_order` this helper drags for it, as `order.rs` does for the jokers:
//!
//! - It looks only at plays in which the order can matter: one of the played cards is a Glass
//!   Card or Polychrome, or a joker is held that multiplies when a certain card scores or that
//!   acts on the first card.
//! - One recorded scoring gives what each played card does to the mult. Cards that add go
//!   first, cards that multiply last (the same exchange argument as for the jokers). With a
//!   first-card joker every played card is also tried in front.
//! - The engine scores each of these orders; one is taken only when it scores strictly more
//!   than the order the cards lie in. The cards that are not played keep their places.
//!
//! Everything is computed on the public reconstruction with the roll endpoints, like the
//! previews themselves. A play that holds a face-down card is left alone: what that card does
//! is not known.
use crate::candidates::outcome;
use crate::order::{sort_value, Effect};
use jackdaw_core::{
    action::Action,
    card::{EditionKind, Facing},
    game::Game,
    rng::RollBound,
    trace::ScoreKind,
};

/// Jokers that act on the first card of a play only.
const FIRST_CARD: [&str; 2] = ["j_photograph", "j_hanging_chad"];
/// Jokers that multiply the mult when a certain card scores.
const CARD_MULTIPLIERS: [&str; 4] = ["j_triboulet", "j_bloodstone", "j_idol", "j_ancient"];

/// A better order for the cards of a play.
pub(crate) struct Ordered {
    /// Hand drags that put the played cards into it; the other cards keep their places.
    pub drags: Vec<Action>,
    /// What the play then scores and pays, at the low and at the high roll endpoint.
    pub low: (f64, f64),
    pub high: (f64, f64),
}

fn holds(g: &Game, keys: &[&str]) -> bool {
    g.gs.areas.jokers().iter().any(|c| !c.debuff && keys.contains(&c.center.get().key))
}

/// Whether the order of these hand cards can change what the play scores.
fn may_matter(g: &Game, selection: &[usize]) -> bool {
    let hand = g.gs.areas.hand();
    if selection.len() < 2 || g.gs.areas.jokers().iter().any(|c| c.facing == Facing::Back) {
        return false;
    }
    let mut multiplies = false;
    for &i in selection {
        let Some(card) = hand.get(i) else { return false };
        if card.facing == Facing::Back {
            return false;
        }
        multiplies |= card.center.get().key == "m_glass" || card.edition.is_some_and(|e| e.kind == EditionKind::Polychrome);
    }
    multiplies || holds(g, &FIRST_CARD) || holds(g, &CARD_MULTIPLIERS)
}

/// The adjacent hand drags that turn the present order into `order`, whose entry `k` is the
/// present place of the card that should lie at place `k`.
fn drags(order: &[usize]) -> Vec<Action> {
    let mut at: Vec<usize> = (0..order.len()).collect();
    let mut out = vec![];
    for (k, wanted) in order.iter().enumerate() {
        let p = at.iter().position(|x| x == wanted).unwrap_or(k);
        for q in (k + 1..=p).rev() {
            out.push(Action::SwapHandLeft(q));
            at.swap(q, q - 1);
        }
    }
    out
}

/// The drags that make the played cards score in `sequence` (indices into `selection`),
/// leaving every other hand card where it is: the played cards trade places among themselves.
fn drags_for(g: &Game, selection: &[usize], sequence: &[usize]) -> Vec<Action> {
    let mut order: Vec<usize> = (0..g.gs.areas.hand().len()).collect();
    for (place, &card) in selection.iter().zip(sequence) {
        order[*place] = selection[card];
    }
    drags(&order)
}

/// What the play scores and pays at both roll endpoints after `drags`; None when the engine
/// refuses a step.
fn outcomes(g: &Game, drags: &[Action], play: &Action) -> Option<((f64, f64), (f64, f64))> {
    let mut trial = g.clone();
    for drag in drags {
        trial.step_in_place(drag).ok()?;
    }
    outcome(&trial, play, RollBound::Low).zip(outcome(&trial, play, RollBound::High))
}

/// The number the orders are compared by: the low and the high total together, as for the
/// jokers.
fn worth(found: &((f64, f64), (f64, f64))) -> f64 {
    [found.0 .0, found.1 .0].into_iter().filter(|x| x.is_finite()).sum()
}

/// What each played card does to the mult when the play is scored as the cards lie: its own
/// enhancement and edition, and every joker effect that lands on it, retriggers included.
fn effects(g: &Game, selection: &[usize], play: &Action) -> Option<Vec<Effect>> {
    let hand = g.gs.areas.hand();
    let ids: Vec<u32> = selection.iter().filter_map(|&i| hand.get(i).map(|c| c.sort_id)).collect();
    let mut trial = g.clone();
    // The high endpoint shows a multiplier that is a roll (Bloodstone, a Lucky Card).
    trial.set_roll_bound(Some(RollBound::High));
    trial.set_record_scoring(true);
    // Scored only: the trace is complete once the hand is scored.
    trial.score_play_in_place(play).ok()?;
    let mut out = vec![Effect { add: 0., mul: 1. }; ids.len()];
    for event in &trial.last_play()?.events {
        if !matches!(event.kind, ScoreKind::Card | ScoreKind::Edition | ScoreKind::Joker) {
            continue;
        }
        let place = |id: Option<u32>| id.and_then(|id| ids.iter().position(|c| *c == id));
        let Some(i) = place(event.target).or_else(|| place(event.card)) else {
            continue;
        };
        out[i].add += event.mult.unwrap_or(0.);
        out[i].mul *= event.x_mult.unwrap_or(1.);
    }
    Some(out)
}

/// The orders worth scoring, as sequences of indices into the selection: the sort, and with
/// a first-card joker every card in front of the sorted rest. The present order is left out.
fn sequences(g: &Game, effect: &[Effect]) -> Vec<Vec<usize>> {
    let k = effect.len();
    // The sort: cards with a value, among the places they hold now. The others stay.
    let places: Vec<usize> = (0..k).filter(|&i| sort_value(&effect[i]).is_some()).collect();
    let value_of = |i: usize| sort_value(&effect[i]).unwrap_or(0.);
    let mut ranked = places.clone();
    ranked.sort_by(|&a, &b| value_of(b).total_cmp(&value_of(a)));
    let mut sorted: Vec<usize> = (0..k).collect();
    for (place, card) in places.iter().zip(&ranked) {
        sorted[*place] = *card;
    }
    let mut out = vec![sorted.clone()];
    if holds(g, &FIRST_CARD) {
        for first in 0..k {
            let mut sequence = vec![first];
            sequence.extend(sorted.iter().copied().filter(|&card| card != first));
            out.push(sequence);
        }
    }
    let present: Vec<usize> = (0..k).collect();
    let mut seen: Vec<Vec<usize>> = vec![];
    out.retain(|sequence| *sequence != present && !seen.contains(sequence) && { seen.push(sequence.clone()); true });
    out
}

/// A strictly better order for the cards of this play, when there is one. `selection` holds
/// the places of the played cards in the hand, ascending, as the engine action does.
pub(crate) fn best_order(g: &Game, selection: &[usize]) -> Option<Ordered> {
    if !may_matter(g, selection) {
        return None;
    }
    let play = Action::PlayHand(selection.to_vec());
    let present = outcomes(g, &[], &play)?;
    let effect = effects(g, selection, &play)?;
    let mut best: Option<(Vec<Action>, ((f64, f64), (f64, f64)))> = None;
    let mut top = worth(&present);
    for sequence in sequences(g, &effect) {
        let drags = drags_for(g, selection, &sequence);
        let Some(found) = outcomes(g, &drags, &play) else { continue };
        let total = worth(&found);
        if total > top * (1. + 1e-9) + 1e-9 {
            top = total;
            best = Some((drags, found));
        }
    }
    best.map(|(drags, (low, high))| Ordered { drags, low, high })
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_core::{
        area::AreaId,
        debug::{AddKey, AddSpec},
        run::RunSpec,
    };

    /// A hand decision of a fresh run with these jokers, and these playing cards put into the
    /// hand: (card key, enhancement, edition). Returns the game and the hand places of the
    /// added cards, in the order given.
    fn dealt(seed: &str, jokers: &[&str], cards: &[(&str, Option<&str>, Option<EditionKind>)]) -> (Game, Vec<usize>) {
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
        let mut ids = vec![];
        for (key, enhancement, edition) in cards {
            let mut spec = AddSpec::new(AddKey::parse(key).unwrap());
            spec.enhancement = enhancement.map(|name| jackdaw_data::center_by_key(name).unwrap());
            spec.edition = *edition;
            ids.push(g.debug_add(&spec).unwrap());
        }
        let hand = g.gs.areas.hand();
        let places = ids.iter().map(|id| hand.iter().position(|c| c.sort_id == *id).unwrap()).collect();
        (g, places)
    }

    fn sorted(mut places: Vec<usize>) -> Vec<usize> {
        places.sort_unstable();
        places
    }

    /// The low-endpoint total of the play with the hand rearranged by these drags.
    fn total(g: &Game, drags: &[Action], selection: &[usize]) -> f64 {
        outcomes(g, drags, &Action::PlayHand(selection.to_vec())).unwrap().0 .0
    }

    /// The best low-endpoint total over every order of the played cards.
    fn best_of_all_orders(g: &Game, selection: &[usize]) -> f64 {
        fn permutations(items: &[usize]) -> Vec<Vec<usize>> {
            if items.len() <= 1 {
                return vec![items.to_vec()];
            }
            let mut out = vec![];
            for i in 0..items.len() {
                let mut rest = items.to_vec();
                let first = rest.remove(i);
                for mut tail in permutations(&rest) {
                    tail.insert(0, first);
                    out.push(tail);
                }
            }
            out
        }
        let all: Vec<usize> = (0..selection.len()).collect();
        permutations(&all).iter().map(|sequence| total(g, &drags_for(g, selection, sequence), selection)).fold(0f64, f64::max)
    }

    /// The keys of the hand cards at these places after the drags, to see who moved where.
    fn after(g: &Game, drags: &[Action]) -> Vec<u32> {
        let mut trial = g.clone();
        for drag in drags {
            trial.step_in_place(drag).unwrap();
        }
        trial.gs.areas.get(AreaId::Hand).iter().map(|c| c.sort_id).collect()
    }

    /// A pair of fives, one a Mult Card (+4 mult) and one a Glass Card (x2): the Mult Card
    /// has to score first. Whichever way the two lie, the order found is the better one, and
    /// when they lie right nothing is moved.
    #[test]
    fn a_card_that_adds_mult_scores_before_a_card_that_multiplies() {
        let (g, places) = dealt("CARDS1", &[], &[("H_5", Some("m_mult"), None), ("S_5", Some("m_glass"), None)]);
        let selection = sorted(places.clone());
        let hand: Vec<u32> = g.gs.areas.hand().iter().map(|c| c.sort_id).collect();
        let (mult_card, glass_card) = (hand[places[0]], hand[places[1]]);
        let as_dealt = total(&g, &[], &selection);
        let swapped = total(&g, &drags_for(&g, &selection, &[1, 0]), &selection);
        assert!((as_dealt - swapped).abs() > 1., "the two orders score the same ({as_dealt}): no test");
        let found = best_order(&g, &selection);
        if as_dealt > swapped {
            assert!(found.is_none(), "the cards lie in the better order and were moved");
        } else {
            let found = found.expect("the better order was not found");
            assert_eq!(found.low.0, swapped);
            let now = after(&g, &found.drags);
            let (m, x) = (now.iter().position(|c| *c == mult_card).unwrap(), now.iter().position(|c| *c == glass_card).unwrap());
            assert!(m < x, "the Mult Card must lie left of the Glass Card");
        }
        // The better of the two has the Mult Card in front: (1 + 4) x 2 beats 1 x 2 + 4.
        let better = as_dealt.max(swapped);
        let front = if places[0] < places[1] { as_dealt } else { swapped };
        assert_eq!(front, better);
    }

    /// The cards that are not played keep their places, and the played cards stay on the
    /// places they held together: the same engine action plays them.
    #[test]
    fn only_the_played_cards_trade_places() {
        let (g, places) = dealt("CARDS2", &[], &[("S_5", Some("m_glass"), None), ("H_5", Some("m_mult"), None), ("D_5", Some("m_mult"), None)]);
        let selection = sorted(places);
        let before: Vec<u32> = g.gs.areas.hand().iter().map(|c| c.sort_id).collect();
        for sequence in [[2, 0, 1], [1, 2, 0], [2, 1, 0]] {
            let now = after(&g, &drags_for(&g, &selection, &sequence));
            for place in 0..before.len() {
                if selection.contains(&place) {
                    let k = selection.iter().position(|p| *p == place).unwrap();
                    assert_eq!(now[place], before[selection[sequence[k]]], "{sequence:?}: place {place}");
                } else {
                    assert_eq!(now[place], before[place], "{sequence:?}: a card that is not played moved");
                }
            }
        }
    }

    /// Photograph doubles the mult at the first face card, Hanging Chad repeats the first
    /// card twice more, Triboulet doubles at every King and Queen. Over hands that mix such
    /// cards with Mult Cards, Glass Cards and editions, the order found never scores less than
    /// the cards as they lie, and it reaches the best of all orders nearly always.
    #[test]
    fn the_order_found_is_the_best_of_all_orders_or_close() {
        let builds: [&[&str]; 5] = [&[], &["j_photograph"], &["j_hanging_chad"], &["j_triboulet", "j_scary_face"], &["j_photograph", "j_hanging_chad", "j_even_steven"]];
        let cards = [
            ("S_K", Some("m_glass"), None),
            ("H_K", Some("m_mult"), None),
            ("D_Q", None, Some(EditionKind::Polychrome)),
            ("C_8", Some("m_mult"), None),
            ("H_8", None, Some(EditionKind::Holo)),
            ("S_8", Some("m_glass"), None),
        ];
        let (mut cases, mut moved, mut best_reached) = (0, 0, 0);
        for (b, jokers) in builds.iter().enumerate() {
            for seed in 0..4 {
                let (g, places) = dealt(&format!("CARDS{b}{seed}"), jokers, &cards);
                // Plays of two to five of the added cards (pairs, three eights, two pair, a full house).
                for pick in [vec![0, 1], vec![3, 4, 5], vec![0, 1, 3, 4], vec![0, 1, 3, 4, 5], vec![1, 2], vec![0, 2, 3]] {
                    let selection = sorted(pick.iter().map(|&i| places[i]).collect());
                    let as_dealt = total(&g, &[], &selection);
                    let best = best_of_all_orders(&g, &selection);
                    let reached = best_order(&g, &selection).map_or(as_dealt, |found| found.low.0);
                    assert!(reached >= as_dealt, "build {b}, seed {seed}, {pick:?}: {reached} is less than the {as_dealt} the cards score as they lie");
                    cases += 1;
                    moved += usize::from(reached > as_dealt);
                    best_reached += usize::from(reached >= best * (1. - 1e-9));
                }
            }
        }
        println!("{cases} plays: a better order found in {moved}, the best of all orders reached in {best_reached}");
        assert!(moved >= cases / 5 && best_reached * 100 >= cases * 90, "{cases} plays: moved {moved}, best reached {best_reached}");
    }

    /// Nothing is looked at where the order cannot matter, or cannot be known.
    #[test]
    fn plays_whose_order_cannot_matter_are_left_alone() {
        let (plain, places) = dealt("CARDS9", &["j_joker"], &[("H_5", Some("m_mult"), None), ("S_5", None, Some(EditionKind::Holo))]);
        let selection = sorted(places);
        assert!(!may_matter(&plain, &selection) && best_order(&plain, &selection).is_none());
        let (mut hidden, places) = dealt("CARDS9", &[], &[("H_5", Some("m_mult"), None), ("S_5", Some("m_glass"), None)]);
        let selection = sorted(places);
        assert!(may_matter(&hidden, &selection));
        assert!(!may_matter(&hidden, &selection[..1]), "one card has no order");
        let id = hidden.gs.areas.hand().get(selection[0]).unwrap().sort_id;
        hidden.gs.areas.card_mut(id).unwrap().facing = Facing::Back;
        assert!(!may_matter(&hidden, &selection) && best_order(&hidden, &selection).is_none());
    }
}
