//! What a player can work out about a face-down hand card, on top of the engine's own
//! reconstruction.
//!
//! The engine rebuilds a game from the player's view and gives every face-down hand card a
//! stand-in from the cards the deck view still counts, one that fits the card's place in the
//! sorted hand (between the face-up neighbours: a rank range, or a suit range when the hand
//! is sorted by suit). One more thing shows on the screen and is not used there: under The
//! Mark exactly the face cards are dealt face down.
use jackdaw_core::{
    area::AreaId,
    card::{Card, Facing},
    game::Game,
    rebuild::{RebuildError, Rebuilt, Shadow},
    state::HandSort,
};
use serde_json::Value;

/// A game built from the player's view, its face-down hand cards standing for what a player
/// would take them for. Every reconstruction of the lanes and of the bridge goes through here.
pub(crate) fn rebuild(view: &Value, base: Option<Shadow<'_>>, seed: Option<&str>) -> Result<Rebuilt, RebuildError> {
    let mut rebuilt = Game::from_player_view(view, base, seed)?;
    face_cards_under_the_mark(&mut rebuilt.game);
    Ok(rebuilt)
}

/// Where a playing card goes when the hand is sorted, as the engine's reconstruction reads it
/// (`rebuild::sort_key`): by rank, or with `suit_sort` by suit first; a Stone Card goes last.
fn sort_key(c: &Card, suit_sort: bool) -> f64 {
    match c.base.as_ref().filter(|_| !c.is_stone()) {
        None => f64::NEG_INFINITY,
        Some(b) => b.nominal() + b.suit_nominal() * if suit_sort { 1000. } else { 1. } + b.face_nominal(),
    }
}

/// `to` takes the face of `from` (what the card is), and keeps what a player follows: its
/// place, its id, and that it lies face down.
fn with_face_of(to: &Card, from: &Card) -> Card {
    Card { sort_id: to.sort_id, facing: to.facing, wheel_flipped: to.wheel_flipped, view_epoch: to.view_epoch, juice: to.juice, ..*from }
}

/// The Mark deals exactly the face cards face down (blind.lua:605-622), so a face-down hand
/// card is a Jack, Queen or King. Where its stand-in is another card, it exchanges faces with
/// a face card of the draw pile that fits the same place in the sorted hand; a run of
/// face-down cards is then put in order again. Returns the number of faces exchanged.
///
/// Nothing is done with Pareidolia (every card is a face card then and all of them lie face
/// down), and a stand-in stays as it is where the draw pile has no fitting face card.
pub(crate) fn face_cards_under_the_mark(g: &mut Game) -> usize {
    let mark = g.gs.blind.as_ref().and_then(|b| b.key).is_some_and(|k| k.get().key == "bl_mark");
    if !mark || g.has_joker_center(jackdaw_data::centers::J_PAREIDOLIA) {
        return 0;
    }
    let mut hand = g.gs.areas.get(AreaId::Hand).to_vec();
    if hand.iter().all(|c| c.facing != Facing::Back || c.is_face(true, false)) {
        return 0;
    }
    let mut deck = g.gs.areas.get(AreaId::Deck).to_vec();
    let suit_sort = g.gs.hand_sort == HandSort::SuitDesc;
    let shown: Vec<Option<f64>> = hand.iter().map(|c| (c.facing != Facing::Back).then(|| sort_key(c, suit_sort))).collect();
    let in_order = shown.iter().flatten().collect::<Vec<_>>().windows(2).all(|w| w[0] >= w[1]);
    // The keys a face-down card at `i` lies between: its nearest face-up neighbours'.
    let bounds = |i: usize| -> (f64, f64) {
        if !in_order {
            return (f64::NEG_INFINITY, f64::INFINITY);
        }
        let above = shown[..i].iter().rev().flatten().next().copied();
        let below = shown[i + 1..].iter().flatten().next().copied();
        (below.unwrap_or(f64::NEG_INFINITY), above.unwrap_or(f64::INFINITY))
    };
    let mut exchanged = 0;
    for i in 0..hand.len() {
        if hand[i].facing != Facing::Back || hand[i].is_face(true, false) {
            continue;
        }
        let (lo, hi) = bounds(i);
        let fitting = deck.iter().position(|d| {
            let key = sort_key(d, suit_sort);
            d.is_face(true, false) && lo <= key && key <= hi
        });
        let Some(j) = fitting else { continue };
        (hand[i], deck[j]) = (with_face_of(&hand[i], &deck[j]), with_face_of(&deck[j], &hand[i]));
        exchanged += 1;
    }
    if exchanged > 0 && in_order {
        // A hand is sorted after every draw, its face-down cards by what they hide.
        let mut start = 0;
        while start < hand.len() {
            let mut end = start;
            while end < hand.len() && hand[end].facing == Facing::Back {
                end += 1;
            }
            if end > start + 1 {
                let mut faces = hand[start..end].to_vec();
                faces.sort_by(|a, b| sort_key(b, suit_sort).total_cmp(&sort_key(a, suit_sort)));
                for (place, face) in (start..end).zip(faces) {
                    hand[place] = with_face_of(&hand[place], &face);
                }
            }
            start = end.max(start + 1);
        }
    }
    if exchanged > 0 {
        for (area, cards) in [(AreaId::Hand, hand), (AreaId::Deck, deck)] {
            g.gs.areas.clear(area);
            g.gs.areas.set(area, cards);
        }
    }
    exchanged
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::public_history::public_view;
    use jackdaw_core::{action::Action, rebuild::same_view, run::RunSpec};

    /// A real run at the first hand of `boss`, and what its player sees.
    fn at(seed: &str, boss: &str) -> (Game, Value) {
        let mut real = Game::new_run(&RunSpec {
            back: jackdaw_data::center_by_key("b_red").unwrap(),
            stake: 1,
            seed: seed.into(),
            challenge: None,
        })
        .unwrap();
        real.debug_force_boss(jackdaw_data::blind_by_key(boss).unwrap());
        real.step(&Action::SelectBlind).unwrap();
        let view = public_view(real.player_view(7));
        (real, view)
    }

    fn face_down(g: &Game) -> Vec<Card> {
        g.gs.areas.hand().iter().filter(|c| c.facing == Facing::Back).copied().collect()
    }

    /// Every playing card of the run by what it is, in a fixed order.
    fn faces(g: &Game) -> Vec<String> {
        let mut all: Vec<String> = g.playing_cards().map(|c| format!("{:?}", (c.base.map(|b| b.front), c.center, c.edition, c.seal))).collect();
        all.sort();
        all
    }

    /// Each face-down hand card's stand-in lies between its face-up neighbours, and a run of
    /// them is in order: the hand reads as a sorted hand.
    fn reads_as_sorted(g: &Game) -> bool {
        let keys: Vec<f64> = g.gs.areas.hand().iter().map(|c| sort_key(c, g.gs.hand_sort == HandSort::SuitDesc)).collect();
        keys.windows(2).all(|w| w[0] >= w[1])
    }

    #[test]
    fn under_the_mark_a_face_down_hand_card_is_taken_for_a_face_card() {
        let (mut down, mut later) = (0, 0);
        for seed in 0..24 {
            let (mut real, view) = at(&format!("MARK{seed}"), "bl_mark");
            let mut shadow = rebuild(&view, None, Some("GUESS")).unwrap();
            for c in face_down(&shadow.game) {
                assert!(c.is_face(true, false), "seed {seed}: a face-down card under The Mark is taken for {:?}", c.base.map(|b| b.value));
                down += 1;
            }
            assert_eq!(faces(&shadow.game), faces(&real), "seed {seed}: the cards of the run changed");
            assert!(same_view(&public_view(shadow.game.player_view(7)), &view), "seed {seed}: the reconstruction shows another screen");
            assert!(reads_as_sorted(&shadow.game), "seed {seed}: the hand no longer reads as sorted");
            // On through a discard of two face-up cards: the next reconstruction starts from this one.
            let up: Vec<usize> = (0..real.gs.areas.hand().len()).filter(|&i| real.gs.areas.hand().get(i).unwrap().facing != Facing::Back).take(2).collect();
            let discard = Action::Discard(up);
            real.step(&discard).unwrap();
            let _ = shadow.game.step(&discard);
            let view = public_view(real.player_view(7));
            let base = Shadow { game: &shadow.game, ids: &shadow.ids, gone: &[] };
            let next = rebuild(&view, Some(base), None).unwrap();
            for c in face_down(&next.game) {
                assert!(c.is_face(true, false), "seed {seed}, after a discard: taken for {:?}", c.base.map(|b| b.value));
                later += 1;
            }
            assert_eq!(faces(&next.game), faces(&real), "seed {seed}, after a discard: the cards of the run changed");
            assert!(same_view(&public_view(next.game.player_view(7)), &view), "seed {seed}, after a discard: another screen");
            assert!(reads_as_sorted(&next.game), "seed {seed}, after a discard: the hand no longer reads as sorted");
        }
        assert!(down >= 24 && later >= 24, "face-down cards checked: {down} at the deal, {later} after a discard");
    }

    /// The engine's own inference, pinned: under The Wheel a face-down card's stand-in fits its
    /// place in the sorted hand (this is the inference a player makes from the neighbours).
    #[test]
    fn a_face_down_hand_card_is_taken_for_a_card_that_fits_its_place() {
        let (mut down, mut hands) = (0, 0);
        for seed in 0..40 {
            let (real, view) = at(&format!("WHEEL{seed}"), "bl_wheel");
            let shadow = rebuild(&view, None, Some("GUESS")).unwrap();
            let n = face_down(&shadow.game).len();
            if n == 0 {
                continue;
            }
            assert!(reads_as_sorted(&shadow.game), "seed {seed}: a stand-in does not fit its place");
            assert_eq!(faces(&shadow.game), faces(&real));
            down += n;
            hands += 1;
        }
        assert!(hands >= 10 && down >= 15, "{down} face-down cards in {hands} hands");
    }

    /// With Pareidolia every card is a face card and lies face down: nothing can be said.
    #[test]
    fn with_pareidolia_the_mark_tells_nothing() {
        let mut real = Game::new_run(&RunSpec {
            back: jackdaw_data::center_by_key("b_red").unwrap(),
            stake: 1,
            seed: "PAREIDOLIA".into(),
            challenge: None,
        })
        .unwrap();
        real.debug_add(&jackdaw_core::debug::AddSpec::new(jackdaw_core::debug::AddKey::parse("j_pareidolia").unwrap())).unwrap();
        real.debug_force_boss(jackdaw_data::blind_by_key("bl_mark").unwrap());
        real.step(&Action::SelectBlind).unwrap();
        let view = public_view(real.player_view(7));
        let plain = Game::from_player_view(&view, None, Some("GUESS")).unwrap();
        let ours = rebuild(&view, None, Some("GUESS")).unwrap();
        assert_eq!(face_down(&ours.game).len(), ours.game.gs.areas.hand().len(), "not every card lies face down: no test");
        assert!(face_down(&plain.game) == face_down(&ours.game));
    }
}
