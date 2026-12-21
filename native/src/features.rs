use jackdaw_core::game::Game;
use jackdaw_env::action::{ActionType, FactoredAction};
use jackdaw_env::observation::Encoder;
use serde_json::Value;
use std::collections::BTreeMap;

use crate::public_draw::PublicDraw;

pub const G: usize = 1178;
pub const E: usize = 96;
pub const D: usize = 57;
/// Candidate columns. 0..40 are schema 6, 40..48 the consequence columns of schema 7, and
/// 48..52 the money columns (option `money_columns`; zero without it): what a play pays at
/// the low and at the high roll endpoint, the change of the next round's income after a
/// run-level action, and the flag of that change.
pub const C: usize = 52;
/// Dollars are shown divided by this.
pub const MONEY_SCALE: f64 = 10.;
pub const I: usize = 128;
pub const J: usize = 8;
pub const TAG_BASE: usize = 300;
pub const CENTER_COUNT: usize = TAG_BASE + TAGS.len();
// Stable schema vocabulary, independent of a catalogue's storage order.
const TAGS: [&str; 24] = [
    "tag_boss",
    "tag_buffoon",
    "tag_charm",
    "tag_coupon",
    "tag_d_six",
    "tag_double",
    "tag_economy",
    "tag_ethereal",
    "tag_foil",
    "tag_garbage",
    "tag_handy",
    "tag_holo",
    "tag_investment",
    "tag_juggle",
    "tag_meteor",
    "tag_negative",
    "tag_orbital",
    "tag_polychrome",
    "tag_rare",
    "tag_skip",
    "tag_standard",
    "tag_top_up",
    "tag_uncommon",
    "tag_voucher",
];
const HANDS: [&str; 12] = [
    "High Card",
    "Pair",
    "Two Pair",
    "Three of a Kind",
    "Straight",
    "Flush",
    "Full House",
    "Four of a Kind",
    "Straight Flush",
    "Five of a Kind",
    "Flush House",
    "Flush Five",
];
pub const DECKS: [&str; 15] = [
    "b_red",
    "b_blue",
    "b_yellow",
    "b_green",
    "b_black",
    "b_magic",
    "b_nebula",
    "b_ghost",
    "b_abandoned",
    "b_checkered",
    "b_zodiac",
    "b_painted",
    "b_anaglyph",
    "b_plasma",
    "b_erratic",
];
pub fn number(v: &Value) -> f32 {
    v.as_f64().unwrap_or(0.).clamp(-1e30, 1e30) as f32
}
fn flag(v: &Value) -> f32 {
    f32::from(v.as_bool().unwrap_or(false))
}
pub(crate) fn cat(v: &Value, names: &[&str]) -> f32 {
    names
        .iter()
        .position(|s| Some(*s) == v.as_str())
        .map_or(0., |i| (i + 1) as f32)
}
pub(crate) fn rank(v: &Value) -> f32 {
    let name = v.as_str().unwrap_or("");
    match name {
        "Ace" => 14.,
        "King" => 13.,
        "Queen" => 12.,
        "Jack" => 11.,
        _ => name.parse().unwrap_or(0.),
    }
}
pub fn log(v: f32) -> f32 {
    v.signum() * v.abs().ln_1p()
}
pub fn rows(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}

// Two normalized joint histograms of the public deck viewer's multiset. No opaque card IDs
// or sequence positions enter these bins. A Stone stays in the unknown rank/suit bin.
fn public_inventory(view: &Value, global: &mut [f32]) {
    const BLOCK: usize = 364;
    for card in rows(&view["deck"]) {
        let r = (rank(&card["rank"]) as usize).saturating_sub(1).min(13);
        let suit = cat(&card["suit"], &["Spades", "Hearts", "Clubs", "Diamonds"]) as usize;
        let enh = cat(
            &card["key"],
            &[
                "c_base", "m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold",
                "m_lucky",
            ],
        ) as usize;
        let seal = cat(&card["seal"], &["Red", "Blue", "Gold", "Purple"]) as usize;
        let edition = cat(
            &card["edition"],
            &["foil", "holo", "polychrome", "negative"],
        ) as usize;
        let remaining = card["remaining"].as_bool().unwrap_or(false);
        for block in 0..=usize::from(remaining) {
            let start = 256 + block * BLOCK;
            for j in [
                r * 5 + suit,
                70 + r * 10 + enh,
                210 + r * 5 + seal,
                280 + r * 5 + edition,
            ] {
                global[start + j] += 1. / 16.;
            }
            if enh == 6 && seal == 1 {
                global[start + 350 + r] += 1. / 16.;
            }
        }
    }
    for h in rows(&view["blind"]["eye_hands"]) {
        if let Some(i) = HANDS.iter().position(|x| Some(*x) == h.as_str()) {
            global[984 + i] = 1.;
        }
    }
    if let Some(i) = HANDS
        .iter()
        .position(|x| Some(*x) == view["blind"]["mouth_hand"].as_str())
    {
        global[996 + i] = 1.;
    }
}

// One row per complete visible card tuple. Sorting these tuple keys makes input order
// irrelevant, while counts distinguish copies without exposing any opaque card identity.
fn inventory_groups(view: &Value) -> (Vec<f32>, usize) {
    type Key = (usize, u8, u8, u8, u8, u64);
    let mut groups: BTreeMap<Key, [usize; 2]> = BTreeMap::new();
    for c in rows(&view["deck"]) {
        let center = c["key"]
            .as_str()
            .and_then(jackdaw_data::center_by_key)
            .map_or(0, |id| id.0 as usize + 1);
        let bonus = c["perma_bonus"].as_f64().unwrap_or(0.);
        // Canonicalize signed zero, but group before converting to float32 or taking logs.
        let bonus = if bonus == 0. { 0. } else { bonus };
        let key = (
            center,
            rank(&c["rank"]) as u8,
            cat(&c["suit"], &["Spades", "Hearts", "Clubs", "Diamonds"]) as u8,
            cat(&c["edition"], &["foil", "holo", "polychrome", "negative"]) as u8,
            cat(&c["seal"], &["Red", "Blue", "Gold", "Purple"]) as u8,
            bonus.to_bits(),
        );
        let counts = groups.entry(key).or_default();
        counts[0] += 1;
        counts[1] += usize::from(c["remaining"].as_bool().unwrap_or(false));
    }
    let mut inventory = vec![0.; I * J];
    for (row, (&(center, rank, suit, edition, seal, bonus), counts)) in
        inventory.chunks_exact_mut(J).zip(groups.iter())
    {
        let bonus = f64::from_bits(bonus);
        row.copy_from_slice(&[
            center as f32,
            rank as f32 / 14.,
            suit as f32 / 4.,
            edition as f32 / 4.,
            seal as f32 / 4.,
            (bonus.signum() * bonus.abs().ln_1p()) as f32,
            counts[0] as f32 / 16.,
            counts[1] as f32 / 16.,
        ]);
    }
    (inventory, groups.len().saturating_sub(I))
}

fn strategic_public(view: &Value, global: &mut [f32]) {
    // The inherited awarded-tag bitmap is not the pending queue. Counts remain complete
    // even when an unusually long ordered queue exceeds the shared entity capacity.
    for tag in rows(&view["tags"]) {
        if let Some(i) = TAGS.iter().position(|key| Some(*key) == tag.as_str()) {
            global[1008 + i] += 1. / 8.;
        }
    }
    for (start, hand) in [
        (1032, &view["blinds"]["Small"]["orbital_hand"]),
        (1044, &view["blinds"]["Big"]["orbital_hand"]),
        (1056, &view["game"]["last_hand_played"]),
        (1068, &view["game"]["most_played_hand"]),
    ] {
        if let Some(i) = HANDS.iter().position(|key| Some(*key) == hand.as_str()) {
            global[start + i] = 1.;
        }
    }
    for (i, key) in [
        "unused_discards",
        "hands_played",
        "interest_amount",
        "inflation",
        "rental_rate",
        "bankrupt_at",
    ]
    .iter()
    .enumerate()
    {
        global[1080 + i] = log(number(&view["game"][*key]));
    }
    global[1086] = flag(&view["game"]["boss_rerolled"]);
    global[1087] = log(number(&view["current_round"]["discards_used"]));
    for (i, key) in ["tarot", "planet", "spectral", "all"].iter().enumerate() {
        global[1088 + i] = log(number(&view["consumable_usage"][*key]));
    }
}

pub struct Board {
    pub global: Vec<f32>,
    pub entities: Vec<f32>,
    pub inventory: Vec<f32>,
    pub draw: PublicDraw,
    pub meta: [f32; 8],
    pub offsets: [usize; 7],
    pub overflow: usize,
    pub remaining: f32,
    pub uncertain: bool,
    pub certifiable: bool,
    strategic: [f32; 11],
}
impl Board {
    pub fn new(v: &Value, shadow: &Game, encoder: &mut Encoder, rounds: u32) -> Self {
        let mut global = vec![0.; G];
        // Every field of this engine instance derives from a public view and public action history.
        global[..235].copy_from_slice(encoder.encode(&shadow.gs).global());
        public_inventory(v, &mut global);
        strategic_public(v, &mut global);
        for (i, hand) in HANDS.iter().enumerate() {
            global[1092 + i] = log(number(&v["hands"][*hand]["played_this_round"]));
        }
        let draw = PublicDraw::new(v);
        global[1104..1110].copy_from_slice(&draw.summary);
        // 1110/1111 are filled by the history-owning frame builder.
        let (inventory, inventory_overflow) = inventory_groups(v);
        let stake = number(&v["run"]["stake"]);
        let deck = DECKS
            .iter()
            .position(|s| Some(*s) == v["run"]["back"].as_str())
            .unwrap_or(0);
        global[235] = stake / 8.;
        global[236 + deck] = 1.;
        let blind = |key: &Value| {
            key.as_str()
                .and_then(jackdaw_data::blind_by_key)
                .map_or(0., |id| (id.0 + 1) as f32 / 32.)
        };
        global[251] = blind(&v["blind"]["key"]);
        global[252] = blind(&v["blinds"]["Boss"]["key"]);
        global[253] = number(&v["pack"]["choices_remaining"]) / 5.;
        global[254] = number(&v["current_round"]["cash_out"]) / 40.;
        global[255] = number(&v["game"]["probabilities_normal"]) / 4.;
        let phase = global[..6].iter().position(|n| *n == 1.).unwrap_or(5) as f32;
        let meta = [
            phase,
            stake,
            deck as f32,
            number(&v["game"]["ante"]),
            rounds as f32,
            number(&v["game"]["dollars"]),
            number(&v["current_round"]["hands_left"]),
            number(&v["current_round"]["discards_left"]),
        ];
        let zones = [
            &v["hand"],
            &v["jokers"],
            &v["consumables"],
            &v["shop"]["jokers"],
            &v["shop"]["vouchers"],
            &v["shop"]["boosters"],
            &v["pack"]["cards"],
        ];
        let mut entities = vec![0.; E * D];
        let mut offsets = [0; 7];
        let mut n = 0;
        // Stone's base rank/suit are not public. These before-score transformations
        // can expose the reconstructed stand-in even when every card is face up.
        // This deliberately marks the whole board; it is not a per-selection proof.
        let active_joker = |key: &str| {
            rows(&v["jokers"])
                .iter()
                .any(|c| c["key"] == key && c["face_down"] != true && c["debuff"] != true)
        };
        let latent_stone = rows(&v["hand"])
            .iter()
            .any(|c| c["key"] == "m_stone" && c["face_down"] != true && c["debuff"] != true);
        // Hook's sampled held-card discards use ordinary RNG, outside RollBound.
        // Equal low/high endpoints do not resolve their effects on current scoring.
        let mut uncertain = (v["blind"]["key"] == "bl_hook" && v["blind"]["disabled"] != true)
            || (latent_stone
                && (active_joker("j_vampire")
                    || (active_joker("j_midas_mask") && active_joker("j_pareidolia"))));
        for (zone, list) in zones.into_iter().enumerate() {
            offsets[zone] = n;
            for (pos, c) in rows(list).iter().enumerate() {
                if zone < 2 && c["face_down"].as_bool() == Some(true) {
                    uncertain = true;
                }
                if n < E {
                    let r = &mut entities[n * D..(n + 1) * D];
                    r[0] = [1., 2., 3., 4., 4., 4., 5.][zone];
                    r[1] = c["key"]
                        .as_str()
                        .and_then(jackdaw_data::center_by_key)
                        .map_or(0., |x| (x.0 + 1) as f32);
                    r[2] = pos as f32;
                    r[3] = rank(&c["rank"]) / 14.;
                    r[4] = cat(&c["suit"], &["Spades", "Hearts", "Clubs", "Diamonds"]) / 4.;
                    r[5] = flag(&c["face_down"]);
                    r[6] = flag(&c["debuff"]);
                    r[7] = flag(&c["forced"]);
                    r[8] = log(number(&c["cost"]));
                    r[9] = log(number(&c["sell_cost"]));
                    r[10] = cat(&c["edition"], &["foil", "holo", "polychrome", "negative"]) / 4.;
                    r[11] = cat(&c["seal"], &["Red", "Blue", "Gold", "Purple"]) / 4.;
                    let a = &c["ability"];
                    let s = &c["stickers"];
                    r[12] = flag(&s["eternal"]);
                    r[13] = flag(&s["rental"]);
                    r[14] = flag(&s["perishable"]);
                    r[15] = number(&s["perish_tally"]) / 5.;
                    r[16] = flag(&c["sellable"]);
                    r[17] = flag(&c["shaking"]);
                    r[18] = log(number(&a["mult"]));
                    r[19] = log(number(&a["x_mult"]));
                    r[20] = log(number(&a["bonus"]) + number(&a["perma_bonus"]));
                    r[21] = log(number(&a["extra"]));
                    r[22] = (zone + 1) as f32 / 7.;
                    r[23] = cat(&c["shape"], &["half", "photograph", "square", "wee"]) / 4.;
                    for (j, k) in [
                        "h_mult",
                        "h_x_mult",
                        "h_dollars",
                        "p_dollars",
                        "t_mult",
                        "t_chips",
                        "h_size",
                        "d_size",
                        "extra_value",
                        "invis_rounds",
                        "caino_xmult",
                        "yorick_discards",
                        "loyalty_remaining",
                    ]
                    .iter()
                    .enumerate()
                    {
                        r[24 + j] = log(number(&a[*k]));
                    }
                    r[37] = cat(
                        &a["to_do_poker_hand"],
                        &[
                            "High Card",
                            "Pair",
                            "Two Pair",
                            "Three of a Kind",
                            "Straight",
                            "Flush",
                            "Full House",
                            "Four of a Kind",
                            "Straight Flush",
                            "Five of a Kind",
                            "Flush House",
                            "Flush Five",
                        ],
                    ) / 12.;
                    r[38] = flag(&s["pinned"]);
                    r[39] = log(a["extra"]
                        .as_object()
                        .map_or(0., |v| v.values().map(number).sum()));
                    let extra = &a["extra"];
                    for (j, k) in [
                        "mult",
                        "chips",
                        "x_mult",
                        "Xmult",
                        "dollars",
                        "odds",
                        "count",
                        "remaining",
                        "chip_mod",
                        "mult_mod",
                        "x_mult_mod",
                        "rounds",
                        "hand_add",
                        "every",
                    ]
                    .iter()
                    .enumerate()
                    {
                        r[40 + j] = log(number(&extra[*k]));
                    }
                    let target = match c["key"].as_str() {
                        Some("j_idol") => &v["current_round"]["idol_card"],
                        Some("j_mail") => &v["current_round"]["mail_card"],
                        Some("j_ancient") => &v["current_round"]["ancient_card"],
                        Some("j_castle") => &v["current_round"]["castle_card"],
                        _ => &Value::Null,
                    };
                    r[54] = rank(&target["rank"]) / 14.;
                    r[55] = cat(&target["suit"], &["Spades", "Hearts", "Clubs", "Diamonds"]) / 4.;
                    let playing = c["key"]
                        .as_str()
                        .is_some_and(|key| key == "c_base" || key.starts_with("m_"));
                    if playing && !c["face_down"].as_bool().unwrap_or(false) {
                        r[56] = f32::from(
                            v["blind"]["key"] == "bl_pillar"
                                && v["blind"]["disabled"] != true
                                && c["debuff"] == true,
                        );
                    }
                }
                n += 1;
            }
        }
        // Append memory only after all physical zones, preserving every action pointer.
        // The Fool token reuses the consumed card's centre embedding, not an ordinal scalar.
        if let Some(id) = v["game"]["last_tarot_planet"]
            .as_str()
            .and_then(jackdaw_data::center_by_key)
        {
            if n < E {
                entities[n * D] = 7.;
                entities[n * D + 1] = (id.0 + 1) as f32;
            }
            n += 1;
        }
        for (pos, tag) in rows(&v["tags"]).iter().enumerate() {
            if n < E {
                let r = &mut entities[n * D..(n + 1) * D];
                r[0] = 6.;
                r[1] = TAGS
                    .iter()
                    .position(|key| Some(*key) == tag.as_str())
                    .map_or(0., |i| (TAG_BASE + i) as f32);
                r[2] = pos as f32;
            }
            n += 1;
        }
        let remaining = (number(&v["blind"]["chips"]) - number(&v["game"]["chips"])).max(1.);
        let skip_tag = |slot: &str| {
            v["blinds"][slot]["tag"]
                .as_str()
                .and_then(jackdaw_data::tag_by_key)
                .map_or(0., |t| (1 + t.0) as f32 / 24.)
        };
        let strategic = [
            skip_tag("Small"),
            skip_tag("Big"),
            cat(
                &v["pack"]["kind"],
                &["Arcana", "Celestial", "Spectral", "Standard", "Buffoon"],
            ) / 5.,
            log(number(&v["blinds"]["Big"]["chips"])),
            log(number(&v["blinds"]["Boss"]["chips"])),
            cat(&v["blinds"]["Small"]["orbital_hand"], &HANDS) / 12.,
            cat(&v["blinds"]["Big"]["orbital_hand"], &HANDS) / 12.,
            log(number(&v["game"]["unused_discards"])),
            log(number(&v["game"]["hands_played"])),
            log(5. * (1. + number(&v["game"]["skips"]))),
            global[1008 + 5],
        ];
        Self {
            strategic,
            global,
            entities,
            inventory,
            draw,
            meta,
            offsets,
            overflow: n.saturating_sub(E) + inventory_overflow,
            remaining,
            uncertain,
            certifiable: !uncertain
                && rows(&v["jokers"]).is_empty()
                && matches!(v["blind"]["key"].as_str(), Some("bl_small" | "bl_big")),
        }
    }
    pub fn target(&self, a: &FactoredAction) -> Option<usize> {
        use ActionType::*;
        let zone = match a.action_type {
            SwapHandLeft | SwapHandRight => 0,
            SellJoker | SwapJokersLeft | SwapJokersRight => 1,
            SellConsumable | UseConsumable => 2,
            BuyCard | BuyAndUse => 3,
            RedeemVoucher => 4,
            OpenBooster => 5,
            PickPackCard => 6,
            _ => return None,
        };
        a.entity_target.map(|i| self.offsets[zone] + i as usize)
    }
    pub fn candidate(
        &self,
        a: &FactoredAction,
        quality: f32,
        low_high: Option<(f64, f64)>,
    ) -> [f32; C] {
        let mut r = [0.; C];
        r[0] = a.action_type.index() as f32;
        r[1] = self.target(a).filter(|i| *i < E).map_or(-1., |i| i as f32);
        r[2..7].fill(-1.);
        if let Some(cards) = a.card_target {
            for (slot, &i) in r[2..7].iter_mut().zip(cards.as_slice()) {
                if (i as usize) < E {
                    *slot = i as f32;
                }
            }
            r[11] = cards.len() as f32 / 5.;
        }
        if a.card_target.is_some() {
            r[12] = f32::from(self.uncertain);
        }
        if let Some((lo, hi)) = low_high {
            // Lossy observation encodings can coincide for distinct scores. Certify
            // only finite raw endpoints within the existing restricted support.
            r[13] = f32::from(lo != hi);
            r[19] = f32::from(self.certifiable && lo.is_finite() && hi.is_finite() && lo == hi);
            let lo = lo.clamp(0., 1e30) as f32;
            let hi = hi.clamp(0., 1e30) as f32;
            r[7] = 1.;
            r[8] = log(lo);
            r[9] = log(hi);
            r[10] = (lo / self.remaining).clamp(0., 4.);
        }
        r[21..32].copy_from_slice(&self.strategic);
        r[14] = quality / 1000.;
        r[15] = f32::from(a.action_type.is_free());
        r[16] = a.entity_target.map_or(-1., |i| i as f32 / 32.);
        r
    }
}

#[cfg(test)]
mod center_key_dump {
    /// Not a check: prints every center in id order with the facts the game's own data holds
    /// (name, set, rarity, cost, sticker and copy compatibility, config), for the Python-side
    /// tables that are indexed by center id (`balatro_ai/data/center_keys.json`).
    /// `cargo test --release --lib print_center_keys -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn print_center_keys() {
        for (i, c) in jackdaw_data::CENTERS.iter().enumerate() {
            println!(
                "CENTER	{i}	{}	{}	{:?}	{:?}	{:?}	{}	{}	{}	{:?}",
                c.key, c.name, c.set, c.rarity, c.cost, c.blueprint_compat, c.eternal_compat, c.perishable_compat, c.config
            );
        }
    }
}
