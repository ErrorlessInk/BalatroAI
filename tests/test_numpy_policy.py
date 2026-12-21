"""The NumPy forward pass computes what the PyTorch network computes (balatro_ai/planning/numpy_policy.py)."""
import numpy as np
import pytest
import torch

pytest.importorskip('balatro_native')

from balatro_ai.env import NativeEnv  # noqa: E402
from balatro_ai.model import ActorCritic  # noqa: E402
from balatro_ai.planning.numpy_policy import NumpyPolicy, export_state  # noqa: E402
from balatro_ai.planning.worlds import Policy, env_kwargs  # noqa: E402

CONFIG = dict(candidates=64, preview_budget=16, max_steps=1500, progress_reward_scale=0.5, free_moves=False,
              exhaustive_preview=True, lookahead_samples=2, auto_order=True, order_choices=True,
              no_sales_between_rounds=True, money_columns=True, special_witnesses=True)


def packets(steps=(0, 3, 9, 18, 30)):
    """Frames of a few games at several depths (hand play, shops, packs), moves drawn at random."""
    env = NativeEnv(num_envs=12, seed=3, **env_kwargs(CONFIG, 2, decks=['b_red', 'b_blue', 'b_black']))
    packet = env.reset()
    rng = np.random.default_rng(1)
    out = []
    for step in range(max(steps) + 1):
        if step in steps:
            out.append({k: np.array(packet[k]) for k in ('global', 'entities', 'inventory', 'candidates', 'mask', 'meta')})
        legal = np.asarray(packet['mask'], bool)
        packet = env.step([int(rng.choice(np.flatnonzero(row))) for row in legal])
    return env.spec(), out


@pytest.fixture(scope='module')
def frames():
    return packets()


@pytest.mark.parametrize('options', [
    dict(),
    dict(candidate_scorer='mlp', score_prior=0.3, whatif_prior=0.2),
    dict(order_choices=True, effect_table=True, discard_whatif_split=True),
])
def test_numpy_forward_matches_pytorch(frames, options):
    spec, states = frames
    torch.manual_seed(7)
    model = ActorCritic(spec, width=32, layers=2, heads=4, **options).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():       # layers that start at zero must be exercised too
            if p.abs().sum() == 0 or name.startswith('choice'):
                p.normal_(0., 0.2)
    reference = Policy(model, 'cpu')
    ours = NumpyPolicy(*export_state(model, CONFIG))
    for packet in states:
        a, b = reference(packet), ours(packet)
        legal = np.asarray(packet['mask'], bool)
        assert np.array_equal(np.isfinite(a[0]), legal) and np.array_equal(np.isfinite(b[0]), legal)
        with np.errstate(invalid="ignore"):             # illegal moves are -inf in both
            assert np.abs(np.where(legal, a[0] - b[0], 0.)).max() < 2e-4
        assert np.abs(a[1] - b[1]).max() < 2e-4 and np.abs(a[2] - b[2]).max() < 2e-4
        assert np.array_equal(a[0].argmax(1), b[0].argmax(1))
    # Rows can be evaluated a few at a time (as the world pool does) with the same result.
    part = ours(states[2], rows=[1, 5, 7])
    full = ours(states[2])
    assert np.allclose(part[1][[1, 5, 7]], full[1][[1, 5, 7]], atol=1e-5) and np.all(part[1][[0, 2]] == 0)


def test_a_saved_file_gives_the_same_network(frames, tmp_path):
    import json

    spec, states = frames
    torch.manual_seed(2)
    model = ActorCritic(spec, width=32, layers=1, heads=2).eval()
    weights, info = export_state(model, CONFIG)
    np.savez(tmp_path / 'net.npz', __info__=np.array(json.dumps(info)), **weights)
    loaded = NumpyPolicy.load(tmp_path / 'net.npz')
    assert loaded.config['candidates'] == 64
    a, b = NumpyPolicy(weights, info)(states[1]), loaded(states[1])
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_unsupported_networks_are_refused(frames):
    spec, _ = frames
    model = ActorCritic(spec, width=32, layers=1, heads=2, value_bins=5).eval()
    with pytest.raises(NotImplementedError):
        export_state(model, CONFIG)
