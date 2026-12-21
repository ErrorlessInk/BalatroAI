import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('plateau_probe',
                                              Path(__file__).resolve().parents[1] / 'scripts' / 'plateau_probe.py')
plateau_probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plateau_probe)


def test_without_decks_the_probe_keeps_the_saves_own_decks(monkeypatch):
    monkeypatch.delenv('DECKS', raising=False)
    assert plateau_probe.only_decks() == {}


def test_decks_puts_the_probe_on_those_decks_only(monkeypatch):
    monkeypatch.setenv('DECKS', 'b_yellow')
    assert plateau_probe.only_decks() == {'universal_decks': False, 'decks': ['b_yellow']}
    monkeypatch.setenv('DECKS', 'b_yellow,b_blue')
    assert plateau_probe.only_decks()['decks'] == ['b_yellow', 'b_blue']


# ---- decks mode: the maths on the per-fold, per-deck gradients (12-05, Fable's 14:35 and 14:50 sections) ----
import numpy as np
import pytest
import torch


def test_a_decision_falls_in_the_fold_of_its_lane():
    rows = torch.arange(24)
    assert plateau_probe.fold_of(rows, lanes=6, folds=3).tolist() == ((rows % 6) % 3).tolist()


def test_gram_is_every_weighted_inner_product_of_the_fold_deck_gradients():
    g = torch.Generator().manual_seed(0)
    vectors = torch.randn(3, 4, 50, generator=g)
    weight = torch.rand(50, generator=g)
    got = plateau_probe.gram(vectors, weight, block=7)
    want = torch.einsum('fdp,gep,p->fdge', vectors.double(), vectors.double(), weight.double()).numpy()
    assert got.shape == (3, 4, 3, 4)
    assert np.allclose(got, want)
    assert np.allclose(plateau_probe.gram(vectors), torch.einsum('fdp,gep->fdge', vectors.double(),
                                                                 vectors.double()).numpy())


def signal_and_private_noise(means, noise, folds):
    """Fold-deck gradients mean_d + noise_fd, each noise in coordinates of its own (orthogonal to the
    means and to every other noise), so every cross-fold product is exactly the means' product."""
    decks, width = means.shape
    vectors = torch.zeros(folds, decks, width + folds * decks * noise.shape[-1], dtype=torch.float64)
    for f in range(folds):
        for d in range(decks):
            vectors[f, d, :width] = means[d]
            at = width + (f * decks + d) * noise.shape[-1]
            vectors[f, d, at:at + noise.shape[-1]] = noise[f, d]
    return vectors


def test_the_summary_separates_signal_from_noise_by_crossing_folds():
    g = torch.Generator().manual_seed(1)
    folds, decks = 4, 3
    means = torch.randn(decks, 10, generator=g, dtype=torch.float64)
    noise = torch.randn(folds, decks, 5, generator=g, dtype=torch.float64) * 2
    decisions = np.array([[100., 50., 80.]] * folds)
    s = plateau_probe.deck_summary(plateau_probe.gram(signal_and_private_noise(means, noise, folds)), decisions)
    mu = means.numpy()
    noise_sq = (noise.numpy() ** 2).sum(-1)                      # [fold, deck]
    signal = (mu ** 2).sum(-1)
    assert np.allclose(s['self_signal'], signal)
    assert np.allclose(s['same_fold'], signal + noise_sq.mean(0))
    assert np.allclose(s['clarity'], signal / (signal + noise_sq.mean(0)))
    assert np.allclose(s['snr_per_decision'], signal / noise_sq.mean(0) / decisions.mean(0))
    per_fold = signal[None] + noise_sq
    assert np.allclose(s['volume'], (per_fold / per_fold.sum(1, keepdims=True)).mean(0))
    total = mu.sum(0)
    assert np.isclose(s['total_signal'], total @ total)
    assert np.allclose(s['signal_share'], mu @ total / (total @ total))
    assert np.isclose(s['cooperation'], (total @ total) / signal.sum())
    for d in range(decks):
        others = total - mu[d]
        assert np.isclose(s['cosine_others'][d], mu[d] @ others / np.sqrt(signal[d] * (others @ others)))
        for e in range(decks):
            assert np.isclose(s['pairwise'][d, e], mu[d] @ mu[e] / np.sqrt(signal[d] * signal[e]))
    whole_sq = np.mean([(per_fold[f].sum() + (total @ total) - signal.sum()) for f in range(folds)])
    assert np.isclose(s['total_clarity'], (total @ total) / whole_sq)


def test_cooperation_is_one_when_decks_are_unrelated_and_the_deck_count_when_they_agree():
    unrelated = torch.eye(3, dtype=torch.float64)
    same = torch.ones(3, 4, dtype=torch.float64)
    none = torch.zeros(4, 3, 1, dtype=torch.float64)
    decisions = np.ones((4, 3))
    a = plateau_probe.deck_summary(plateau_probe.gram(signal_and_private_noise(unrelated, none, 4)), decisions)
    b = plateau_probe.deck_summary(plateau_probe.gram(signal_and_private_noise(same, none, 4)), decisions)
    assert np.isclose(a['cooperation'], 1.) and np.allclose(a['cosine_others'], 0.)
    assert np.isclose(b['cooperation'], 3.) and np.allclose(b['cosine_others'], 1.)
    assert np.allclose(b['clarity'], 1.)


def test_signal_shares_add_up_to_one():
    g = torch.Generator().manual_seed(2)
    vectors = torch.randn(5, 4, 30, generator=g) + torch.randn(1, 4, 30, generator=g)
    s = plateau_probe.deck_summary(plateau_probe.gram(vectors), np.ones((5, 4)))
    assert np.isclose(s['signal_share'].sum(), 1.)
    assert np.isclose(s['volume'].sum(), 1.)


def test_a_deck_with_no_signal_has_no_cosine():
    means = torch.tensor([[1., 0.], [0., 0.]], dtype=torch.float64)
    s = plateau_probe.deck_summary(plateau_probe.gram(signal_and_private_noise(
        means, torch.ones(3, 2, 1, dtype=torch.float64), 3)), np.ones((3, 2)))
    assert np.isnan(s['cosine_others'][1]) and np.isnan(s['pairwise'][0, 1])


def test_leave_one_fold_out_error_of_a_fold_mean_is_its_standard_error():
    g = torch.Generator().manual_seed(3)
    vectors = torch.randn(6, 2, 20, generator=g, dtype=torch.float64)
    K = plateau_probe.gram(vectors)
    out = plateau_probe.jackknife(plateau_probe.deck_summary, K, np.ones((6, 2)))
    per_fold = np.array([K[f, 0, f, 0] for f in range(6)])
    assert np.isclose(out['same_fold']['estimate'][0], per_fold.mean())
    assert np.isclose(out['same_fold']['se'][0], per_fold.std(ddof=1) / np.sqrt(6))
    assert out['pairwise']['se'].shape == (2, 2)


def test_leave_one_fold_out_error_is_zero_when_every_fold_is_the_same():
    means = torch.tensor([[1., 2., 0.], [0., 1., 1.]], dtype=torch.float64)
    vectors = means[None].repeat(5, 1, 1)
    out = plateau_probe.jackknife(plateau_probe.deck_summary, plateau_probe.gram(vectors), np.ones((5, 2)))
    for name in ('self_signal', 'cooperation', 'cosine_others', 'total_signal', 'signal_share'):
        assert np.allclose(out[name]['se'], 0.)


DECK_NAMES = [f'deck{i}' for i in range(15)]


def fake(cos=0.2, cos_se=0.1, coop=(1.2, .1), total=(10., 1.), volume=None, clarity=None, signal=None,
         share=None, **cosines):
    """A jackknife result of 15 decks with the quantities the verdicts read."""
    est = lambda v: dict(estimate=np.asarray(v, dtype=float), se=np.zeros_like(np.asarray(v, dtype=float)))
    c = np.full(15, cos)
    for k, v in cosines.items():
        c[int(k[1:])] = v
    out = dict(cosine_others=dict(estimate=c, se=np.full(15, cos_se)),
               cooperation=dict(estimate=np.float64(coop[0]), se=np.float64(coop[1])),
               total_signal=dict(estimate=np.float64(total[0]), se=np.float64(total[1])),
               volume=est(np.full(15, 1 / 15) if volume is None else volume),
               clarity=est(np.full(15, .1) if clarity is None else clarity),
               self_signal=dict(estimate=np.ones(15), se=np.full(15, .1)) if signal is None else signal,
               signal_share=dict(estimate=np.full(15, 1 / 15), se=np.full(15, .005)) if share is None else share)
    return out


def test_a_total_signal_under_three_errors_cannot_be_measured():
    v = plateau_probe.judge(fake(total=(1., .5)), fake(total=(1., .5)), DECK_NAMES)
    assert v['condition1']['verdict'] == 'unmeasurable'


def test_one_or_two_decks_pulled_back_is_not_general():
    a = fake(d3=-.3, d7=-.25)
    v = plateau_probe.judge(a, a, DECK_NAMES)['condition1']
    assert v['verdict'] == 'some' and v['pulled_back'] == ['deck3', 'deck7']
    assert v['lowest_cosine'] == 'deck3'


def test_three_decks_pulled_back_or_cooperation_below_one_is_general():
    a = fake(d1=-.3, d2=-.3, d9=-.3)
    assert plateau_probe.judge(a, a, DECK_NAMES)['condition1']['verdict'] == 'general'
    b = fake(coop=(.8, .05))
    v = plateau_probe.judge(b, b, DECK_NAMES)['condition1']
    assert v['verdict'] == 'general' and v['cooperation_below_one'] and v['pulled_back'] == []


def test_a_cosine_whose_interval_reaches_zero_is_not_pulled_back():
    a = fake(d4=-.15)                                            # -0.15 + 1.96 x 0.1 > 0
    v = plateau_probe.judge(a, a, DECK_NAMES)['condition1']
    assert v['verdict'] == 'none' and v['lowest_cosine'] == 'deck4'


def test_a_deck_whose_sign_differs_without_adam_scaling_is_unclear_not_pulled_back():
    v = plateau_probe.judge(fake(d5=-.3), fake(d5=.1), DECK_NAMES)['condition1']
    assert v['pulled_back'] == [] and v['unclear_sign'] == ['deck5'] and v['verdict'] == 'none'


def test_volume_and_clarity_against_the_median_pick_the_fix():
    volume = np.full(15, 1 / 15)
    volume[0], volume[1] = .01, .25                              # quiet: under median / 3; loud: over 3 x median
    clarity = np.full(15, .1)
    clarity[1] = .02                                             # under median / 3
    signal = dict(estimate=np.ones(15), se=np.full(15, .1))
    signal['se'][2] = .6                                         # its own signal under two errors
    a = fake(volume=volume, clarity=clarity, signal=signal)
    v = plateau_probe.judge(a, a, DECK_NAMES)['condition2']
    assert v['per_deck']['deck0'] == dict(volume='quiet', clarity='clear', fix='per_deck_advantage_norm')
    assert v['per_deck']['deck1'] == dict(volume='loud', clarity='unclear', fix='more_games')
    assert v['per_deck']['deck2'] == dict(volume='normal', clarity='unclear', fix='more_games')
    assert v['per_deck']['deck3'] == dict(volume='normal', clarity='clear', fix='none')
    assert v['holds_on'] == ['deck0', 'deck1', 'deck2']


def test_a_signal_share_is_far_from_even_only_when_its_interval_is_past_the_line():
    share = dict(estimate=np.full(15, 1 / 15), se=np.full(15, .005))
    share['estimate'][0], share['estimate'][1], share['estimate'][2] = .01, .25, .025
    v = plateau_probe.judge(fake(share=share), fake(share=share), DECK_NAMES)['condition2']
    assert v['share_outside'] == ['deck0', 'deck1']              # deck2: 0.025 - 1.96 x 0.005 < 2.2%
