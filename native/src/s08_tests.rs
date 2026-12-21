//! The engine's Steamodded S08 mode (`GameState::smods_s08`, engine patch
//! `native/patches/jackdaw-0.3.2-smods-s08.patch`): Sigil, Grim, Familiar and Incantation roll
//! their cards as Steamodded 1.0.0~BETA-1503a does (`smods/src/game_object.lua` 2265-2445,
//! `smods/lovely/pool.toml`): suits in the order Spades, Hearts, Clubs, Diamonds, and Familiar
//! and Incantation draw the suit before the rank. Every other roll stays.

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::{Rank, Suit};
use jackdaw_core::debug::{AddKey, AddSpec, SetField};
use jackdaw_core::game::Game;
use jackdaw_core::rng::element_index;
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::{BlindSlot, Phase};
use jackdaw_data::{BlindId, CenterId, blinds, centers};

const SMODS_SUITS: [Suit; 4] = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];
const VANILLA_SUITS: [Suit; 4] = [Suit::Spades, Suit::Hearts, Suit::Diamonds, Suit::Clubs];
const FACES: [Rank; 3] = [Rank::Jack, Rank::Queen, Rank::King];

fn new_game(seed: &str, on: bool) -> Game {
    let mut g = Game::new_run(&RunSpec {
        back: jackdaw_data::center_by_key("b_red").unwrap(),
        stake: 1,
        seed: seed.into(),
        challenge: None,
    })
    .unwrap();
    g.gs.smods_s08 = on;
    g
}

fn add(g: &mut Game, key: &str) {
    g.debug_add(&AddSpec::new(AddKey::parse(key).unwrap())).unwrap();
}

/// A run at its first hand, holding `consumable`.
fn hand_game(seed: &str, consumable: &str, on: bool) -> Game {
    let mut g = new_game(seed, on);
    g.step(&Action::SelectBlind).unwrap();
    add(&mut g, consumable);
    g
}

fn use_first(g: &mut Game, targets: Option<Vec<usize>>) {
    g.step(&Action::UseConsumable { index: 0, targets }).unwrap();
}

/// The hand's cards by sort id: (sort id, suit and rank, enhancement, edition, seal).
type Row = (u32, Option<(Suit, Rank)>, CenterId, String, String);

fn rows(g: &Game, areas: &[AreaId]) -> Vec<Row> {
    let mut rows: Vec<Row> = areas
        .iter()
        .flat_map(|&a| g.gs.areas.get(a).iter().copied().collect::<Vec<_>>())
        .map(|c| {
            (c.sort_id, c.base.map(|b| (b.suit, b.value)), c.center, format!("{:?}", c.edition), format!("{:?}", c.seal))
        })
        .collect();
    rows.sort_by_key(|r| r.0);
    rows
}

fn hand(g: &Game) -> Vec<Row> {
    rows(g, &[AreaId::Hand])
}

/// Every playing card (a pack returns its dealt hand to the deck when it closes).
fn playing(g: &Game) -> Vec<Row> {
    rows(g, &[AreaId::Hand, AreaId::Deck])
}

/// The off run's rows with Diamonds and Clubs swapped on the cards `changed` picks.
fn swapped(rows: &[Row], changed: impl Fn(u32) -> bool) -> Vec<Row> {
    rows.iter()
        .map(|r| {
            let base = if changed(r.0) { r.1.map(|(s, v)| (swap_dc(s), v)) } else { r.1 };
            (r.0, base, r.2, r.3.clone(), r.4.clone())
        })
        .collect()
}

fn swap_dc(s: Suit) -> Suit {
    match s {
        Suit::Diamonds => Suit::Clubs,
        Suit::Clubs => Suit::Diamonds,
        other => other,
    }
}

/// Grim draws one suit per Ace and Sigil one suit for the hand: the same draw picks from a list
/// whose last two suits are swapped, so the mode swaps Diamonds and Clubs on the cards they make
/// or convert (Grim's new Aces, Sigil's whole hand) and changes nothing else.
#[test]
fn grim_and_sigil_swap_diamonds_and_clubs() {
    let mut changed_cards = 0;
    for i in 0..200 {
        let seed = format!("S08T{i}");
        for key in ["c_grim", "c_sigil"] {
            let (mut off, mut on) = (hand_game(&seed, key, false), hand_game(&seed, key, true));
            let old: Vec<u32> = hand(&off).iter().map(|r| r.0).collect();
            use_first(&mut off, None);
            use_first(&mut on, None);
            let (a, b) = (hand(&off), hand(&on));
            let expected = swapped(&a, |id| key == "c_sigil" || !old.contains(&id));
            assert_eq!(b, expected, "{seed} {key}");
            assert!(off.gs.rng == on.gs.rng, "{seed} {key}: the streams were drawn otherwise");
            changed_cards += a.iter().zip(&b).filter(|(x, y)| x.1 != y.1).count();
        }
    }
    assert!(changed_cards > 0, "no Diamond or Club was ever made: the test shows nothing");
}

/// Familiar and Incantation: per created card the suit comes from the first draw on the card's
/// stream (over Spades, Hearts, Clubs, Diamonds) and the rank from the second; the off run keeps
/// vanilla's rank-then-suit (Spades, Hearts, Diamonds, Clubs). Both are worked out here from a
/// copy of the run's random state taken before the use.
#[test]
fn familiar_and_incantation_draw_the_suit_first() {
    let cases: [(&str, &str, &[Rank]); 2] =
        [("c_familiar", "familiar_create", &FACES), ("c_incantation", "incantation_create", &Rank::ALL[..9])];
    for i in 0..200 {
        let seed = format!("S08T{i}");
        for (key, stream, ranks) in cases {
            let mut games = [hand_game(&seed, key, false), hand_game(&seed, key, true)];
            let mut made = Vec::new();
            for (on, g) in games.iter_mut().enumerate() {
                let old: Vec<u32> = hand(g).iter().map(|r| r.0).collect();
                let mut rng = g.gs.rng.clone();
                use_first(g, None);
                let new: Vec<Row> = hand(g).into_iter().filter(|r| !old.contains(&r.0)).collect();
                assert!(!new.is_empty(), "{seed} {key}: no card made");
                for r in &new {
                    let expected = if on == 1 {
                        let s = element_index(4, rng.seed(stream));
                        let k = element_index(ranks.len(), rng.seed(stream));
                        (SMODS_SUITS[s], ranks[k])
                    } else {
                        let k = element_index(ranks.len(), rng.seed(stream));
                        let s = element_index(4, rng.seed(stream));
                        (VANILLA_SUITS[s], ranks[k])
                    };
                    assert_eq!(r.1, Some(expected), "{seed} {key} mode {on}: card {}", r.0);
                }
                made.push(new);
            }
            let strip = |rows: &[Row]| rows.iter().map(|r| (r.0, r.2, r.3.clone(), r.4.clone())).collect::<Vec<_>>();
            assert_eq!(strip(&made[0]), strip(&made[1]), "{seed} {key}: enhancements, editions or seals differ");
            assert!(games[0].gs.rng == games[1].gs.rng, "{seed} {key}: the streams were drawn otherwise");
        }
    }
}

/// The mode touches no other card: Ouija, Immolate, the suit and copy Tarots and Spectrals end
/// in the same state either way.
#[test]
fn other_consumables_ignore_the_mode() {
    let cases: [(&str, Option<Vec<usize>>); 7] = [
        ("c_ouija", None),
        ("c_immolate", None),
        ("c_cryptid", Some(vec![0])),
        ("c_aura", Some(vec![0])),
        ("c_deja_vu", Some(vec![0])),
        ("c_death", Some(vec![0, 1])),
        ("c_star", Some(vec![0, 1])),
    ];
    for i in 0..50 {
        let seed = format!("S08O{i}");
        for (key, targets) in &cases {
            let (mut off, mut on) = (hand_game(&seed, key, false), hand_game(&seed, key, true));
            use_first(&mut off, targets.clone());
            use_first(&mut on, targets.clone());
            assert_eq!(off.snapshot(), on.snapshot(), "{seed} {key}");
        }
    }
}

/// A boss that debuffs a suit meets the cards Grim and Familiar make with their own (Steamodded)
/// suit: debuffed exactly when the suit is the boss's or the card is Wild.
#[test]
fn created_cards_meet_the_boss_with_their_new_suit() {
    let bosses: [(BlindId, Suit); 4] = [
        (blinds::BL_CLUB, Suit::Clubs),
        (blinds::BL_GOAD, Suit::Spades),
        (blinds::BL_WINDOW, Suit::Diamonds),
        (blinds::BL_HEAD, Suit::Hearts),
    ];
    let mut met = [0; 4];
    for i in 0..4000 {
        if met.iter().all(|&n| n >= 3) {
            break;
        }
        let seed = format!("S08B{i}");
        let mut g = new_game(&seed, true);
        let at_boss = g.step(&Action::SkipBlind).is_ok()
            && g.gs.phase == Phase::BlindSelect
            && g.step(&Action::SkipBlind).is_ok()
            && g.gs.phase == Phase::BlindSelect;
        if !at_boss {
            continue;
        }
        let Some(b) = bosses.iter().position(|(id, _)| g.gs.round_resets.blind_choice(BlindSlot::Boss) == Some(*id)) else {
            continue;
        };
        if met[b] >= 3 {
            continue;
        }
        met[b] += 1;
        let suit = bosses[b].1;
        g.step(&Action::SelectBlind).unwrap();
        for key in ["c_grim", "c_familiar"] {
            let old: Vec<u32> = hand(&g).iter().map(|r| r.0).collect();
            add(&mut g, key);
            let ix = g.gs.areas.get(AreaId::Consumables).len() - 1;
            g.step(&Action::UseConsumable { index: ix, targets: None }).unwrap();
            for c in g.gs.areas.get(AreaId::Hand).iter().filter(|c| !old.contains(&c.sort_id)) {
                let own = c.base.unwrap().suit == suit || c.center == centers::M_WILD;
                assert_eq!(c.debuff, own, "{seed} {key}: card {} {:?} against {suit:?}", c.sort_id, c.base);
            }
        }
    }
    assert!(met.iter().all(|&n| n >= 1), "bosses met {met:?}: widen the seed scan");
}

/// A Grim taken from a Spectral pack (the pack pick uses the card at once) follows the mode too.
#[test]
fn grim_from_a_spectral_pack_follows_the_mode() {
    let mut checked = 0;
    for i in 0..40 {
        let seed = format!("S08P{i}");
        let rows: Vec<Option<(Vec<u32>, Vec<Row>)>> = [false, true]
            .into_iter()
            .map(|on| {
                let mut g = new_game(&seed, on);
                g.step(&Action::SelectBlind).unwrap();
                g.debug_set(SetField::Chips(1e9));
                g.step(&Action::PlayHand(vec![0])).unwrap();
                g.step(&Action::CashOut).unwrap();
                g.gs.areas.clear(AreaId::ShopBooster);
                add(&mut g, "p_spectral_normal_1");
                g.step(&Action::OpenBooster(0)).unwrap();
                if g.gs.phase != Phase::PackOpening || g.gs.areas.get(AreaId::Hand).len() == 0 {
                    return None;
                }
                // The pack holds only a Grim (made in the consumable row, then moved).
                add(&mut g, "c_grim");
                let grim = *g.gs.areas.get(AreaId::Consumables).iter().last().unwrap();
                g.gs.areas.clear(AreaId::Consumables);
                g.gs.areas.clear(AreaId::PackCards);
                g.gs.areas.set(AreaId::PackCards, vec![grim]);
                let old: Vec<u32> = playing(&g).iter().map(|r| r.0).collect();
                g.step(&Action::PickPackCard { index: 0, targets: None }).unwrap();
                Some((old, playing(&g)))
            })
            .collect();
        let (Some((old, a)), Some((_, b))) = (&rows[0], &rows[1]) else { continue };
        assert_eq!(b, &swapped(a, |id| !old.contains(&id)), "{seed}");
        let made: Vec<&Row> = a.iter().filter(|r| !old.contains(&r.0)).collect();
        assert!(made.len() == 2 && made.iter().all(|r| r.1.is_some_and(|(_, v)| v == Rank::Ace)), "{seed}: made {made:?}");
        checked += 1;
    }
    assert!(checked >= 10, "only {checked} packs opened with a dealt hand");
}

/// Clones carry the mode (lanes, practice restarts and look-aheads copy the real run); a
/// snapshot does not (it is a run mode, like the roll bound).
#[test]
fn clones_carry_the_mode_and_snapshots_do_not() {
    let g = new_game("S08C", true);
    assert!(g.clone().gs.smods_s08);
    let mut h = new_game("S08C", false);
    h.clone_from(&g);
    assert!(h.gs.smods_s08);
    assert!(!Game::from_snapshot(&g.snapshot()).unwrap().gs.smods_s08);
    assert_eq!(g.snapshot(), new_game("S08C", false).snapshot());
}
