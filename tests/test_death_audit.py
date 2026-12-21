import json

import torch

from balatro_ai.checkpoint import model_from_config, save_checkpoint
from balatro_ai.env import NativeEnv
from balatro_ai.experiments import death_audit


def test_skipping_a_blind_is_taken_away_only_up_to_the_named_ante():
    # kinds: 0 play, 2 select blind, 3 skip blind, 15 joker left (a free reorder)
    kinds = torch.tensor([[2, 3, 15, 0], [2, 3, 15, 0], [3, 15, 0, 0]])
    mask = torch.tensor([[True, True, True, False], [True, True, True, False], [True, True, False, False]])
    ante = torch.tensor([1, 2, 1])
    keep = death_audit.allowed(mask, kinds, ante, no_skip_ante=1)
    assert keep.tolist() == [[True, False, False, False],   # ante 1: no skip, no reorder
                             [True, True, False, False],    # ante 2: skipping is allowed again
                             [True, True, False, False]]    # nothing else left: the legal mask stands
    assert death_audit.allowed(mask, kinds, ante, no_skip_ante=0)[0].tolist() == [True, True, False, False]


def test_the_audit_plays_only_the_named_decks_and_records_every_hand(tmp_path):
    env = NativeEnv(num_envs=2, num_threads=1, candidates=64, preview_budget=16)
    schema = env.spec()
    cfg = dict(width=32, layers=1, heads=4, score_prior=4., num_envs=2, horizon=4, num_threads=1,
               candidates=64, preview_budget=16, max_steps=1500, device='cpu', precision='fp32')
    model = model_from_config(schema, cfg)
    path = save_checkpoint(tmp_path / 'ck', model, torch.optim.AdamW(model.parameters()), schema, cfg, dict(update=1))
    out = tmp_path / 'audit.json'
    death_audit.main(['--checkpoint', str(path), '--output', str(out), '--episodes', '2', '--threads', '1',
                      '--device', 'cpu', '--stake', '8', '--decks', 'b_plasma', 'b_black', '--no-skip-ante', '1'])
    games = json.loads(out.read_text(encoding='utf-8'))
    assert sorted(g['deck'] for g in games) == ['b_black', 'b_black', 'b_plasma', 'b_plasma']
    # each game names its index, so two audits of the same games can be paired game by game
    assert sorted((g['deck'], g['index']) for g in games) == [
        ('b_black', 53000), ('b_black', 53001), ('b_plasma', 53000), ('b_plasma', 53001)]
    for g in games:
        assert {'Pair', 'Flush', 'High Card'} <= set(g['hands'])
        assert all(set(h) == {'played', 'level'} for h in g['hands'].values())
        entered = {(b['ante'], b['slot']) for b in g['blinds']}
        if g['blinds'] and (g['ante'] > 1 or g['death_slot'] != 'Small'):
            assert (1, 'Small') in entered
    assert 'plays' not in games[0]  # only asked for with --plays


def test_every_play_is_recorded_with_its_hand_and_the_best_previewed_other_hand(tmp_path):
    env = NativeEnv(num_envs=2, num_threads=1, candidates=64, preview_budget=16)
    schema = env.spec()
    cfg = dict(width=32, layers=1, heads=4, score_prior=4., num_envs=2, horizon=4, num_threads=1,
               candidates=64, preview_budget=16, max_steps=1500, device='cpu', precision='fp32')
    torch.manual_seed(13)   # the games depend on the untrained model's weights
    model = model_from_config(schema, cfg)
    path = save_checkpoint(tmp_path / 'ck', model, torch.optim.AdamW(model.parameters()), schema, cfg, dict(update=1))
    out = tmp_path / 'audit.json'
    death_audit.main(['--checkpoint', str(path), '--output', str(out), '--episodes', '3', '--threads', '1',
                      '--device', 'cpu', '--stake', '1', '--decks', 'b_red', 'b_checkered', '--plays'])
    games = json.loads(out.read_text(encoding='utf-8'))
    assert sum(len(g['plays']) for g in games) > 0
    for g in games:
        for r in g['plays']:
            assert r['hand'] in death_audit.HAND_NAMES
            assert r['best'] is None or r['score'] is None or r['best'] >= r['score'] - 1e-6
            assert r['best_other'] is None or r['best'] is None or r['best'] >= r['best_other'] - 1e-6
            assert r['ante'] >= 1 and r['need'] > 0 and isinstance(r['jokers'], list)
        # The hand names come from column 17 of the chosen candidate: counted over the plays,
        # they match the hands' own play counts, except the game's last play (made after the
        # last view the audit saw). Not where a boss dealt cards face down: there the preview
        # guesses the hidden cards from public information, and the hand scored can differ.
        if {b['blind'] for b in g['blinds']} & {'bl_wheel', 'bl_mark', 'bl_house', 'bl_fish'}:
            continue
        counted = {}
        for r in g['plays']:
            counted[r['hand']] = counted.get(r['hand'], 0) + 1
        extra = {h: counted.get(h, 0) - x['played'] for h, x in g['hands'].items()}
        assert all(d >= 0 for d in extra.values()) and sum(extra.values()) <= 1
