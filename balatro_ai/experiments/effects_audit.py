"""Audit the effect table against the wiki's joker pages and the engine's own data.

    python -m balatro_ai.experiments.effects_audit --wiki-pages <joker_pages.json> [--output <json>]

``joker_pages.json`` maps a joker's name to the wiki text of its page (balatrowiki.org, fetched
separately through the wiki's read-only API; this tool makes no network request). Every page
starts with an infobox: effect text, rarity, type, activation, price and the three
compatibilities. Checked for each of the 150 jokers:

  facts       the engine's rarity, price and compatibilities (balatro_ai/data/centers.json)
              against the infobox: is the pinned engine's data what the wiki shows today?
  when        the infobox activation against the table's trigger columns
  what        the infobox type (additive mult, multiplicative mult, chips, economy, retrigger)
              against what the table says the joker gives
  how much    numbers in the effect text against the table's sizes
  names       suits, face ranks and poker hands named in the effect text against the table

A line it prints is a difference to look at, not necessarily an error: the table states a
typical total where the text gives a rate (Bull, Blue Joker), and a text can name a suit or a
hand only as an example.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from balatro_ai import effects_table as et

RARITY = {'common': 1, 'uncommon': 2, 'rare': 3, 'legendary': 4}
WHEN = {'on scored': ('on_scored',), 'on held': ('on_held',), 'independent': ('on_hand',), 'on played': ('on_hand', 'on_scored'),
        'on discard': ('on_discard',), 'on other jokers': ('other_jokers',), 'on blind select': ('on_blind',),
        'on blind selected': ('on_blind',), 'end of round': ('on_round_end',), 'on round end': ('on_round_end',)}
WHAT = {'additive mult': ('mult', 'g_mult'), '+mult': ('mult', 'g_mult'), 'multiplicative mult': ('xmult', 'g_xmult'),
        'xmult': ('xmult', 'g_xmult'), 'chips': ('chips', 'g_chips'), '+chips': ('chips', 'g_chips'),
        'retrigger': ('retrigger',), 'economy': ('dollars', 'g_dollars', 'g_value', 'rule_economy', 'cap', 'mk_tag')}
SUITS = {'diamond': 'diamonds', 'heart': 'hearts', 'spade': 'spades', 'club': 'clubs'}
RANKS = {'king': 13, 'queen': 12, 'jack': 11, 'ace': 14}
HANDS = [('straight flush', 'straight_flush'), ('full house', 'full_house'), ('four of a kind', 'four'),
         ('three of a kind', 'three'), ('two pair', 'two_pair'), ('flush', 'flush'), ('straight', 'straight'), ('pair', 'pair')]


def infobox(text):
    """The fields of the page's first template, by name."""
    body = text.split('\n}}', 1)[0]
    fields = {}
    for part in re.split(r'\n\|\s*', body)[1:]:
        if '=' in part:
            name, value = part.split('=', 1)
            fields[name.strip().lower()] = value.strip()
    return fields


def plain(effect):
    """Effect text without markup: {{mult|+4}} becomes "+4 Mult", {{hl|orange|King}} becomes "King"."""
    text = re.sub(r'\{\{\s*(xmult|mult|chips)\s*\|\s*([^}|]+)[^}]*\}\}', lambda m: f"{m.group(2)} {m.group(1)}", effect, flags=re.I)
    text = re.sub(r'\{\{[^}|]*\|(?:[^}|]*\|)*([^}|]*)\}\}', r'\1', text)
    return re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]|<[^>]+>|'''?", r'\1', text)


def sizes(row):
    """The table's printed sizes of a row (scaling undone)."""
    out = {}
    for name in ('chips', 'mult', 'xmult', 'dollars', 'g_chips', 'g_mult', 'g_xmult', 'g_dollars', 'hands', 'discards',
                 'hand_size', 'retrigger', 'chance'):
        if name in row and not (name == 'chance' and row[name] == 1.0):
            value = row[name] * et.SCALE.get(name, 1.0)
            out[name] = value + 1.0 if name == 'xmult' else value
    return out


def audit(pages):
    centers = [c for c in et.centers() if c['set'] == 'Joker']
    rows = et.rows()
    findings = []

    def note(key, check, detail):
        findings.append(dict(key=key, check=check, detail=detail))

    for c in centers:
        key, row = c['key'], rows[c['key']]
        box = infobox(pages[c['name']])
        effect = plain(box.get('effect', ''))
        low = effect.lower()
        # facts: the engine against the wiki
        if RARITY.get(box.get('rarity', '').lower()) != c['rarity']:
            note(key, 'facts', f"rarity: engine {c['rarity']}, wiki {box.get('rarity')!r}")
        price = re.search(r'\d+', box.get('buyprice', ''))
        if price and float(price.group()) != c['cost']:
            note(key, 'facts', f"price: engine {c['cost']}, wiki {box.get('buyprice')!r}")
        for field, fact in (('compat-copyable', 'blueprint_compat'), ('compat-perishable', 'perishable_compat'),
                            ('compat-eternal', 'eternal_compat')):
            if field in box and (box[field].strip() in ('1', 'yes', 'true')) != c[fact]:
                note(key, 'facts', f"{field}: engine {c[fact]}, wiki {box[field]!r}")
        # when
        activation = box.get('activation', '').lower()
        expected = next((flags for name, flags in WHEN.items() if activation.startswith(name)), None)
        if expected and not any(row.get(flag) for flag in expected):
            note(key, 'when', f"wiki activation {box.get('activation')!r}, table has none of {expected}: {triggers(row)}")
        # what
        kind = box.get('type', '').lower()
        gives = next((cols for name, cols in WHAT.items() if kind.startswith(name)), None)
        if gives and not any(col in row for col in gives):
            note(key, 'what', f"wiki type {box.get('type')!r}, table gives {sorted(sizes(row))}")
        # how much
        text_numbers = {float(x) for x in re.findall(r'(?<![\w.])\d+(?:\.\d+)?', effect)}
        for name, value in sizes(row).items():
            shown = {value, abs(value), round(1 / value) if name == 'chance' and value else value}
            if name == 'chance':
                shown |= {round(value * d) for d in (2, 3, 4, 5, 6, 10, 1000) if abs(value * d - round(value * d)) < 1e-9}
            if not shown & text_numbers:
                note(key, 'how much', f"table {name} = {value:g}, text: {effect[:150]!r}")
        # names
        for word, suit in SUITS.items():
            if word in low and not row.get(f's_{suit}'):
                note(key, 'names', f"text names {suit}, table does not: {effect[:120]!r}")
        for word, rank in RANKS.items():
            if re.search(rf'\b{word}s?\b', low) and not row.get(f'r_{rank}'):
                note(key, 'names', f"text names {word}, table does not: {effect[:120]!r}")
        if 'face card' in low and not all(row.get(f'r_{r}') for r in (11, 12, 13)):
            note(key, 'names', f"text names face cards, table does not: {effect[:120]!r}")
        rest = low
        for phrase, hand in HANDS:
            if phrase in rest:
                rest = rest.replace(phrase, ' ')
                if not row.get(f'h_{hand}'):
                    note(key, 'names', f"text names {phrase}, table does not: {effect[:120]!r}")
    return findings


def triggers(row):
    return sorted(k for k in row if k.startswith('on_') or k in ('passive', 'other_jokers'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--wiki-pages', required=True)
    parser.add_argument('--output')
    args = parser.parse_args(argv)
    pages = json.loads(Path(args.wiki_pages).read_text(encoding='utf-8'))
    findings = audit(pages)
    by_check = {}
    for f in findings:
        by_check.setdefault(f['check'], []).append(f)
    print(f"150 jokers, {len(findings)} differences: " + ', '.join(f"{k} {len(v)}" for k, v in by_check.items()))
    for check, items in by_check.items():
        print(f"== {check}")
        for f in items:
            print(f"  {f['key']:22s} {f['detail']}")
    if args.output:
        Path(args.output).write_text(json.dumps(findings, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
