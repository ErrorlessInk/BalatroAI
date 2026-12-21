"""Discard what-ifs read by their own zero-initialised layer (``discard_whatif_split``).

With ``discard_samples`` on, the native module fills a discard row's columns 40-47 (consequence
columns shared with the build what-ifs, and the discard flag). A trained model reads 40-44 with
weights learnt on build what-ifs, so switching the option on moves its moves (28% of hand
decisions at u5456, experiments/discard_start.py). The split hides those columns of discard rows
from the old layer and gives them to a new one that starts at zero: the start is unchanged."""
import numpy as np
import pytest
import torch

from balatro_ai.model import ActorCritic, to_tensors

SPEC = dict(global_dim=8, entity_count=6, entity_dim=6, candidate_dim=52, candidates=6, schema_version=1, action_version=2)
DISCARD = 1


def observations(n=20, seed=0):
    rng = np.random.default_rng(seed)
    ent = np.zeros((n, 6, 6), np.float32)
    for i, k in enumerate(rng.integers(2, 7, n)):
        ent[i, :k, 0] = 1
        ent[i, :k, 1] = rng.integers(1, 40, k)
        ent[i, :k, 2:] = rng.normal(size=(k, 4))
    cand = np.zeros((n, 6, 52), np.float32)
    cand[:, :, 0] = rng.integers(0, 3, (n, 6))           # plays, discards, blind selections
    cand[:, :, 1:7] = -1
    cand[:, :, 7:] = rng.normal(size=(n, 6, 45))
    meta = np.zeros((n, 8), np.float32)
    meta[: n // 2, 0] = 1
    return to_tensors(dict(entities=ent, candidates=cand, meta=meta, mask=np.ones((n, 6), np.uint8),
                           **{'global': rng.normal(size=(n, 8)).astype(np.float32)}), compact=False)


def blanked(obs):
    """What the policy saw before the option: discard rows' columns 40-47 empty."""
    cand = obs['candidates'].clone()
    rows = (cand[:, :, 0].long() == DISCARD)[..., None]
    cand[:, :, 40:48] = torch.where(rows, torch.zeros_like(cand[:, :, 40:48]), cand[:, :, 40:48])
    return dict(obs, candidates=cand)


def pair(seed=3):
    torch.manual_seed(seed)
    plain = ActorCritic(SPEC, width=32, layers=1, heads=4).eval()
    split = ActorCritic(SPEC, width=32, layers=1, heads=4, discard_whatif_split=True).eval()
    missing, unexpected = split.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith('discard_attrs.') for k in missing)
    return plain, split


def test_a_new_split_sees_the_discard_what_ifs_as_the_old_model_saw_their_absence():
    plain, split = pair()
    obs = observations()
    assert (obs['candidates'][:, :, 0] == DISCARD).any()
    with torch.no_grad():
        for x, y in zip(split(obs), plain(blanked(obs))):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        for x, y in zip(split(blanked(obs)), plain(blanked(obs))):
            torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_the_split_layer_moves_only_discard_rows():
    _, split = pair()
    torch.nn.init.normal_(split.discard_attrs.weight, std=0.5)
    obs = observations()
    with torch.no_grad():
        shown, hidden = split(obs)[0], split(blanked(obs))[0]
    rows = obs['candidates'][:, :, 0].long() == DISCARD
    torch.testing.assert_close(shown[~rows], hidden[~rows], rtol=0, atol=0)
    assert (shown[rows] - hidden[rows]).abs().max() > 1e-3


def test_the_split_needs_the_what_if_columns():
    with pytest.raises(ValueError):
        ActorCritic(dict(SPEC, candidate_dim=45), width=32, layers=1, heads=4, discard_whatif_split=True)


def test_surgery_splits_the_discard_what_ifs_and_keeps_every_output(tmp_path):
    from balatro_ai.checkpoint import load_model_checkpoint
    from balatro_ai.experiments.surgery import split_discard_whatifs
    torch.manual_seed(8)
    config = dict(width=32, layers=1, heads=4)
    model = ActorCritic(SPEC, **config)
    source = tmp_path / 'source.pt'
    torch.save(dict(format_version=1, schema=SPEC, config=config, progress=dict(update=10, steps=100),
                    model=model.state_dict(), optimizer=torch.optim.Adam(model.parameters()).state_dict()), source)
    state = split_discard_whatifs(source, tmp_path / 'target.pt')
    assert state['config']['discard_whatif_split'] is True
    grown, _ = load_model_checkpoint(tmp_path / 'target.pt')
    obs = observations()
    with torch.no_grad():
        for x, y in zip(model.eval()(blanked(obs)), grown.eval()(obs)):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
    with pytest.raises(ValueError):
        split_discard_whatifs(tmp_path / 'target.pt', tmp_path / 'again.pt')
