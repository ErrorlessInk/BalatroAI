//! Memory inferred from action tapes and the two public observations bracketing an action.
use crate::features::{cat, rank, rows};
use jackdaw_core::action::Action;
use serde_json::Value;

#[derive(Clone)]
pub(crate) struct PublicHistory {
    ectoplasm_uses: u32,
    ectoplasm_exact: bool,
    extinct: Option<bool>,
    plays: [u32; 54],
    plays_complete: bool,
}

// Acquisition bookkeeping can identify copies after a shuffle. Rebuild requires
// numeric prices and creation times, so represent unshown values with zero.
pub(crate) fn public_view(mut view: Value) -> Value {
    for zone in [
        "/hand",
        "/play",
        "/jokers",
        "/consumables",
        "/shop/jokers",
        "/shop/vouchers",
        "/shop/boosters",
        "/pack/cards",
    ] {
        let Some(cards) = view.pointer_mut(zone).and_then(Value::as_array_mut) else {
            continue;
        };
        let shop = zone.starts_with("/shop/");
        let held = matches!(zone, "/jokers" | "/consumables");
        for card in cards {
            if card["face_down"] == true || card["key"].as_str().is_none() {
                continue;
            }
            if !shop {
                card["cost"] = Value::from(0);
            }
            if !held {
                card["sell_cost"] = Value::from(0);
            }
            let loyalty = card["key"] == "j_loyalty_card";
            if let Some(ability) = card.get_mut("ability").and_then(Value::as_object_mut) {
                if !shop {
                    ability.remove("couponed");
                }
                ability.remove("played_this_ante");
                // Loyalty uses the stamp only modulo (every + 1); preserving the
                // exact acquisition hand would distinguish pieces a full cycle apart.
                let cycle = ability
                    .get("extra")
                    .and_then(|v| v["every"].as_f64())
                    .map(|every| every + 1.)
                    .filter(|&n| n.is_finite() && n > 0.);
                if let Some(stamp) = ability.get_mut("hands_played_at_create") {
                    *stamp = if loyalty && let Some(period) = cycle {
                        Value::from(stamp.as_f64().unwrap_or(0.).rem_euclid(period))
                    } else {
                        Value::from(0)
                    };
                }
            }
        }
    }
    view
}

fn has_cavendish(view: &Value) -> bool {
    [
        &view["jokers"],
        &view["shop"]["jokers"],
        &view["pack"]["cards"],
    ]
    .into_iter()
    .any(|area| rows(area).iter().any(|c| c["key"] == "j_cavendish"))
}

fn spectral(view: &Value) -> f64 {
    view["consumable_usage"]["spectral"].as_f64().unwrap_or(0.)
}

fn play_bin(card: &Value) -> usize {
    if card["face_down"] == true {
        return 53;
    }
    if card["key"] == "m_stone" {
        return 52;
    }
    let suit = cat(&card["suit"], &["Spades", "Hearts", "Clubs", "Diamonds"]) as usize;
    let rank = rank(&card["rank"]) as usize;
    if suit > 0 && (2..=14).contains(&rank) {
        (suit - 1) * 13 + rank - 2
    } else {
        53
    }
}

fn used_center<'a>(view: &'a Value, action: &Action) -> Option<&'a str> {
    let (area, index) = match *action {
        Action::UseConsumable { index, .. } => (&view["consumables"], index),
        Action::BuyAndUse { index, .. } => (&view["shop"]["jokers"], index),
        Action::PickPackCard { index, .. } => (&view["pack"]["cards"], index),
        _ => return None,
    };
    area.get(index)?.get("key")?.as_str()
}

impl PublicHistory {
    pub fn from_view(view: &Value) -> Self {
        let new_run = view["phase"] == "blind_select"
            && view["game"]["round"].as_f64() == Some(0.)
            && view["game"]["hands_played"].as_f64() == Some(0.);
        Self {
            ectoplasm_uses: 0,
            ectoplasm_exact: spectral(view) == 0.,
            extinct: if has_cavendish(view) {
                Some(true)
            } else {
                new_run.then_some(false)
            },
            plays: [0; 54],
            plays_complete: view["game"]["hands_played"].as_f64() == Some(0.)
                || (view["phase"] == "round_eval" && view["game"]["blind_on_deck"] == "Boss"),
        }
    }

    pub fn observe(&mut self, before: &Value, action: Option<&Action>, after: &Value) {
        let Some(action) = action else {
            if before == after {
                return;
            }
            // A caller attached without the intervening tape. A fresh lower bound
            // is safe, and confirmed extinction cannot revert within a run.
            let extinct = self.extinct;
            *self = Self::from_view(after);
            if extinct == Some(true) {
                self.extinct = extinct;
            }
            return;
        };

        let new_spectral = spectral(after) - spectral(before);
        let center = used_center(before, action);
        if new_spectral == 1. && center == Some("c_ectoplasm") {
            self.ectoplasm_uses = self.ectoplasm_uses.saturating_add(1);
        } else if new_spectral != 0. && (new_spectral != 1. || center.is_none()) {
            self.ectoplasm_exact = false;
        }

        let cleared = before["phase"] == "selecting_hand" && after["phase"] == "round_eval";
        if let Action::PlayHand(indices) = action {
            if after["game"]["hands_played"].as_f64().unwrap_or(0.)
                > before["game"]["hands_played"].as_f64().unwrap_or(0.)
            {
                for &i in indices {
                    let bin = play_bin(&before["hand"][i]);
                    self.plays[bin] = self.plays[bin].saturating_add(1);
                }
            }
        }
        if cleared && before["game"]["blind_on_deck"] == "Boss" {
            self.plays.fill(0);
            self.plays_complete = true;
        }

        if self.extinct != Some(true) {
            if has_cavendish(after) {
                self.extinct = Some(true);
            } else if cleared {
                let old = rows(&before["jokers"]);
                let new = rows(&after["jokers"]);
                let possible_loss = old.iter().any(|c| c["face_down"] == true)
                    || new.iter().any(|c| c["face_down"] == true);
                let gros =
                    |cards: &[Value]| cards.iter().filter(|c| c["key"] == "j_gros_michel").count();
                // The end-of-round boundary can include a hidden Joker row.
                // A sale, Hex, Madness and Dagger are different transitions.
                if !possible_loss && matches!(action, Action::PlayHand(_)) && gros(new) < gros(old)
                {
                    self.extinct = Some(true);
                } else if possible_loss {
                    self.extinct = None;
                }
            }
        }
    }

    pub fn encode(&self, global: &mut [f32]) {
        global[1112] = (self.ectoplasm_uses as f32).ln_1p();
        global[1113] = f32::from(self.ectoplasm_exact);
        global[1114] = f32::from(self.extinct == Some(true));
        global[1115] = f32::from(self.extinct.is_some());
        global[1170] = f32::from(self.plays_complete);
        for (slot, &count) in global[1116..1170].iter_mut().zip(&self.plays) {
            *slot = (count as f32).ln_1p();
        }
    }
}
