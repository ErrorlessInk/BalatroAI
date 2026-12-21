//! Exact, candidate-conditioned public sampling events, never sampled shadow identities.
//!
//! These are maxima over single target events: one suit, one rank, or one consecutive
//! rank window. They are not unions over targets, scored-hand probabilities, or win odds.
//! The current helper supports ordinary ranks/suits and Four Fingers. It fails closed on
//! unresolved face-down cards, hidden jokers, Wild/Stone cards, Shortcut, Smeared Joker,
//! Trading Card, and challenge rules. Other scoring modifiers do not change these events.

use serde_json::Value;

use crate::features::{cat, rank, rows};

#[derive(Clone)]
struct DrawTable {
    draws: usize,
    ranks: [[f32; 5]; 13],
    suits: [[f32; 6]; 4],
    windows: Vec<[f32; 32]>,
}

pub struct PublicDraw {
    /// Total, remaining-view, draw-pile, hidden hand, unresolved discard; exact-pool flag.
    pub summary: [f32; 6],
    unknown_pool: bool,
    hand: Vec<(usize, usize)>,
    ranks: [usize; 13],
    suits: [usize; 4],
    need: usize,
    windows: Vec<Vec<usize>>,
    by_size: [Option<DrawTable>; 6],
}

fn count(v: &Value) -> Option<usize> {
    let n = v.as_f64()?;
    (n.is_finite() && n >= 0. && n.fract() == 0. && n <= usize::MAX as f64).then_some(n as usize)
}

fn plain_card(c: &Value) -> Option<(usize, usize)> {
    if c["face_down"].as_bool().unwrap_or(false)
        || !matches!(
            c["key"].as_str(),
            Some("c_base" | "m_bonus" | "m_mult" | "m_glass" | "m_steel" | "m_gold" | "m_lucky")
        )
    {
        return None;
    }
    let rank = rank(&c["rank"]) as usize;
    let suit = cat(&c["suit"], &["Spades", "Hearts", "Clubs", "Diamonds"]) as usize;
    ((2..=14).contains(&rank) && (1..=4).contains(&suit)).then(|| (rank - 2, suit - 1))
}

// C(n, k), using the shorter product. The log fallback below covers huge modified decks.
fn choose(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.;
    }
    let k = k.min(n - k);
    (1..=k).fold(1., |x, i| x * (n - k + i) as f64 / i as f64)
}

fn log_choose(n: usize, k: usize) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    let k = k.min(n - k);
    (1..=k).map(|i| ((n - k + i) as f64 / i as f64).ln()).sum()
}

fn at_least(n: usize, successes: usize, draws: usize, need: usize) -> f32 {
    if need == 0 {
        return 1.;
    }
    if need > successes.min(draws) {
        return 0.;
    }
    let minimum = draws.saturating_sub(n - successes);
    if need <= minimum {
        return 1.;
    }
    let denominator = choose(n, draws);
    let below: f64 = (minimum..need)
        .map(|hits| {
            let numerator = choose(successes, hits) * choose(n - successes, draws - hits);
            if numerator.is_finite() && denominator.is_finite() {
                numerator / denominator
            } else {
                (log_choose(successes, hits) + log_choose(n - successes, draws - hits)
                    - log_choose(n, draws))
                .exp()
            }
        })
        .sum();
    (1. - below).clamp(0., 1.) as f32
}

// Probability of drawing none from `absent` cards, without replacement. Use the shorter
// equivalent product so almost-empty and almost-complete deck draws are both bounded.
fn avoid(n: usize, absent: usize, draws: usize) -> f64 {
    if draws > n - absent {
        return 0.;
    }
    if absent < draws {
        (0..absent).fold(1., |p, i| p * (n - draws - i) as f64 / (n - i) as f64)
    } else {
        (0..draws).fold(1., |p, i| p * (n - absent - i) as f64 / (n - i) as f64)
    }
}

// Inclusion-exclusion over at most five disjoint rank groups. This is an analytical
// hypergeometric probability, not an independent-draw or replacement approximation.
fn all_ranks(n: usize, counts: &[usize], draws: usize) -> f32 {
    if counts.is_empty() {
        return 1.;
    }
    if counts.len() > draws || counts.contains(&0) {
        return 0.;
    }
    let mut probability = 0.;
    for subset in 0..(1usize << counts.len()) {
        let absent: usize = counts
            .iter()
            .enumerate()
            .filter(|(i, _)| subset & (1 << i) != 0)
            .map(|(_, n)| *n)
            .sum();
        let term = avoid(n, absent, draws);
        probability += if subset.count_ones() % 2 == 0 {
            term
        } else {
            -term
        };
    }
    probability.clamp(0., 1.) as f32
}

impl DrawTable {
    fn new(
        n: usize,
        ranks: &[usize; 13],
        suits: &[usize; 4],
        draws: usize,
        windows: &[Vec<usize>],
    ) -> Self {
        let ranks_table =
            std::array::from_fn(|r| std::array::from_fn(|need| at_least(n, ranks[r], draws, need)));
        let suits_table =
            std::array::from_fn(|s| std::array::from_fn(|need| at_least(n, suits[s], draws, need)));
        let windows = windows
            .iter()
            .map(|window| {
                std::array::from_fn(|missing| {
                    if missing >= 1 << window.len() {
                        return 0.;
                    }
                    let counts: Vec<_> = window
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| missing & (1 << i) != 0)
                        .map(|(_, &r)| ranks[r])
                        .collect();
                    all_ranks(n, &counts, draws)
                })
            })
            .collect();
        Self {
            draws,
            ranks: ranks_table,
            suits: suits_table,
            windows,
        }
    }
}

impl PublicDraw {
    pub fn new(view: &Value) -> Self {
        let deck = rows(&view["deck"]);
        let remaining: Vec<_> = deck
            .iter()
            .filter(|c| c["remaining"].as_bool().unwrap_or(false))
            .collect();
        let shown_hand = rows(&view["hand"]);
        let hidden_hand = shown_hand.iter().filter(|c| c["face_down"] == true).count();
        let hidden_play = rows(&view["play"])
            .iter()
            .filter(|c| c["face_down"] == true)
            .count();
        let deck_size = count(&view["deck_size"]);
        let n = deck_size.unwrap_or(0);
        let unresolved = remaining
            .len()
            .saturating_sub(n + hidden_hand + hidden_play);
        let exact_pool =
            deck_size.is_some() && remaining.len() == n && hidden_hand == 0 && hidden_play == 0;
        let mut summary = [0.; 6];
        for (out, value) in
            summary
                .iter_mut()
                .zip([deck.len(), remaining.len(), n, hidden_hand, unresolved])
        {
            *out = (value as f32).ln_1p();
        }
        summary[5] = f32::from(exact_pool);
        let mut result = Self {
            summary,
            unknown_pool: !exact_pool,
            hand: vec![],
            ranks: [0; 13],
            suits: [0; 4],
            need: 5,
            windows: vec![],
            by_size: std::array::from_fn(|_| None),
        };
        if !exact_pool || view["phase"] != "selecting_hand" || !view["run"]["challenge"].is_null() {
            return result;
        }
        for joker in rows(&view["jokers"]) {
            if joker["face_down"] == true {
                return result;
            }
            if joker["debuff"] == true {
                continue;
            }
            match joker["key"].as_str() {
                Some("j_four_fingers") => result.need = 4,
                // Trading Card can destroy cards during the discard. The helper does not
                // emulate dynamic discard effects or any challenge's hand-size modifiers.
                Some("j_shortcut" | "j_smeared" | "j_trading") | None => return result,
                Some(key) if jackdaw_data::center_by_key(key).is_none() => return result,
                _ => {}
            }
        }
        let Some(hand_size) = view["game"]["hand_size"]
            .as_f64()
            .filter(|n| n.is_finite() && *n <= usize::MAX as f64)
        else {
            return result;
        };
        let hand_limit = hand_size.max(0.) as usize;
        for card in shown_hand {
            let Some((r, s)) = plain_card(card) else {
                return result;
            };
            result.hand.push((r, s));
            result.ranks[r] += 1;
            result.suits[s] += 1;
        }
        let mut ranks = [0; 13];
        let mut suits = [0; 4];
        for card in remaining {
            let Some((r, s)) = plain_card(card) else {
                return result;
            };
            ranks[r] += 1;
            suits[s] += 1;
        }
        // Linear rank order A,2,...,K,A; no K,A,2 wraparound window.
        result.windows = (0..=14 - result.need)
            .map(|start| {
                (start..start + result.need)
                    .map(|i| if i == 0 { 12 } else { i - 1 })
                    .collect()
            })
            .collect();
        let serpent = view["blind"]["key"] == "bl_serpent" && view["blind"]["disabled"] != true;
        for selected in 1..=5.min(result.hand.len()) {
            let kept = result.hand.len() - selected;
            let draws = if hand_limit == 0 && kept == 0 {
                0 // The engine ends the round before drawing into an empty zero-size hand.
            } else if serpent {
                // Any candidate discard increments discards_used before refill, including
                // the first discard after the initial normal-sized opening hand.
                n.min(3)
            } else {
                n.min(hand_limit.saturating_sub(kept))
            };
            result.by_size[selected] = Some(
                result.by_size[..selected]
                    .iter()
                    .flatten()
                    .find(|t| t.draws == draws)
                    .cloned()
                    .unwrap_or_else(|| DrawTable::new(n, &ranks, &suits, draws, &result.windows)),
            );
        }
        result
    }

    /// Eight fields appended only to Discard candidates. Invalid/unsupported predictions
    /// have zero numeric placeholders; the final flag distinguishes unknown public pools.
    pub fn for_cards(&self, selected: &[u8]) -> [f32; 8] {
        let mut out = [0.; 8];
        out[7] = f32::from(self.unknown_pool);
        let Some(table) = self.by_size.get(selected.len()).and_then(Option::as_ref) else {
            return out;
        };
        let mut ranks = self.ranks;
        let mut suits = self.suits;
        for &i in selected {
            let Some(&(r, s)) = self.hand.get(i as usize) else {
                return out;
            };
            let (Some(rank_count), Some(suit_count)) =
                (ranks[r].checked_sub(1), suits[s].checked_sub(1))
            else {
                return out;
            };
            ranks[r] = rank_count;
            suits[s] = suit_count;
        }
        out[0] = 1.;
        out[1] = table.draws as f32 / 5.;
        for (s, &kept) in suits.iter().enumerate() {
            out[2] = out[2].max(table.suits[s][self.need.saturating_sub(kept)]);
        }
        for target in 2usize..=4 {
            for (r, &kept) in ranks.iter().enumerate() {
                out[target + 1] = out[target + 1].max(table.ranks[r][target.saturating_sub(kept)]);
            }
        }
        for (i, window) in self.windows.iter().enumerate() {
            let missing = window.iter().enumerate().fold(0, |mask, (bit, &rank)| {
                mask | (usize::from(ranks[rank] == 0) << bit)
            });
            out[6] = out[6].max(table.windows[i][missing]);
        }
        out
    }
}
