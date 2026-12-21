import numpy as np
import pytest
import torch

from balatro_ai.checkpoint import save_checkpoint, load_checkpoint
from balatro_ai.curriculum import Curriculum
from balatro_ai.model import ActorCritic, to_tensors
from balatro_ai.ppo import gae, optimize


SPEC = dict(global_dim=8, entity_count=5, entity_dim=6, candidate_dim=12,
            candidates=4, schema_version=1, action_version=2)


def packet(n=4):
    ent = np.zeros((n, 5, 6), np.float32)
    ent[:, :2, 0] = 1
    ent[:, 0, 1] = 7
    ent[:, 1, 1] = 31
    ent[:, 1, 2] = 1
    cand = np.zeros((n, 4, 12), np.float32)
    cand[:, :, 1:7] = -1
    cand[:, 0, 2] = 0
    cand[:, 1, 2] = 1
    return dict(entities=ent, candidates=cand, mask=np.tile([1, 1, 0, 0], (n, 1)),
                **{'global': np.zeros((n, 8), np.float32)})


def test_semantic_candidates_mask_and_permutation():
    torch.manual_seed(1)
    model = ActorCritic(SPEC, width=32)
    obs = to_tensors(packet(), 'cpu')
    logits, _, _ = model(obs)
    assert torch.isneginf(logits[:, 2:]).all()
    assert torch.all(logits[:, 0] != logits[:, 1])
    obs['candidates'] = obs['candidates'][:, [1, 0, 3, 2]]
    swapped = model(obs)[0]
    torch.testing.assert_close(swapped[:, :2], logits[:, [1, 0]])


def test_gae_boundaries_and_timeout_bootstrap():
    rewards = torch.tensor([[1., 2.], [100., 100.]])
    values = torch.zeros_like(rewards)
    next_values = torch.tensor([[88., 7.], [0., 0.]])
    terminated = torch.tensor([[True, False], [True, True]])
    truncated = torch.tensor([[False, True], [False, False]])
    adv, tgt = gae(rewards, values, next_values, terminated, truncated, gamma=1., lam=1.)
    torch.testing.assert_close(adv, torch.tensor([[1., 9.], [100., 100.]]))
    torch.testing.assert_close(adv, tgt)


def test_ppo_uses_recorded_legal_support_and_updates():
    torch.manual_seed(2)
    model = ActorCritic(SPEC, width=32)
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    obs = to_tensors(packet(), 'cpu')
    with torch.no_grad():
        logits, values, _ = model(obs)
        actions = torch.tensor([0, 1, 1, 0])
        logp = logits.log_softmax(-1).gather(1, actions[:, None]).squeeze(1)
    original = [p.detach().clone() for p in model.parameters()]
    metrics = optimize(model, opt, obs, actions, logp, torch.tensor([1., -1., -1., 1.]),
                       values + 1, torch.tensor([0., 1., 0., 1.]), dict(epochs=2, minibatch=4))
    assert metrics['updates'] == 2 and all(np.isfinite(v) for v in metrics.values())
    assert any(not torch.equal(a, b) for a, b in zip(original, model.parameters()))


def test_checkpoint_roundtrip_and_schema_rejection(tmp_path):
    model = ActorCritic(SPEC, width=32)
    opt = torch.optim.Adam(model.parameters())
    save_checkpoint(tmp_path, model, opt, SPEC, {'width':32}, {'steps':42}, best=True)
    expected = model(to_tensors(packet(), 'cpu'))[0].detach()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    state = load_checkpoint(tmp_path/'latest.pt', model, opt, SPEC)
    assert state['progress']['steps'] == 42 and (tmp_path/'best.pt').is_file()
    torch.testing.assert_close(expected, model(to_tensors(packet(), 'cpu'))[0])
    with pytest.raises(ValueError, match='schema'):
        load_checkpoint(tmp_path/'latest.pt', model, opt, {**SPEC, 'action_version': 999})


def test_curriculum_only_qualifying_validation_promotes():
    c = Curriculum([1], minimum=20, threshold=.5)
    row = dict(eval_id='a', stake=1, episodes=20, wins=11, split='test')
    assert not c.observe(row)
    assert not c.observe({**row, 'split':'validation', 'episodes':19})
    assert c.observe({**row, 'eval_id':'b','split':'validation'})
    assert c.stakes == [1, 2]
    assert not c.observe({**row, 'eval_id':'b','stake':2,'split':'validation'})


def test_transformer_padded_entities_and_batched_eval():
    model = ActorCritic(SPEC, width=32, layers=2, heads=4).eval()
    assert len(model.blocks) == 2
    obs = to_tensors(packet(), 'cpu')
    out = model(obs)
    for i, expected in enumerate(out):
        torch.testing.assert_close(model({k:v[:1] for k,v in obs.items()})[i], expected[:1])
    obs['entities'][:, 2:, 1:] = 100
    for a,b in zip(out, model(obs)):
        torch.testing.assert_close(a, b)


def test_transformer_separate_phase_values():
    model = ActorCritic(SPEC, width=32, layers=2, heads=4)
    with torch.no_grad():
        model.value_hand.weight.zero_()
        model.value_hand.bias.fill_(3.)
        model.value_macro.weight.zero_()
        model.value_macro.bias.fill_(-2.)
    obs = to_tensors(packet(), 'cpu')
    obs['meta'] = torch.zeros(4, 8)
    obs['meta'][0,0] = 1
    torch.testing.assert_close(model(obs)[1], torch.tensor([3., -2., -2., -2.]))


def test_truncation_collector_uses_final_state_and_marks_fault():
    from balatro_ai.train import collect

    class ValueFromPublic(torch.nn.Module):
        def forward(self, obs):
            value = obs['global'][:, 0]
            logits = value.new_zeros(obs['mask'].shape).masked_fill(~obs['mask'], -torch.inf)
            return logits, value, value

    class TimedOut:
        def step(self, actions):
            p = packet(2)
            p['global'][:, 0] = 100
            final = {k:v[0].copy() for k,v in packet(1).items()}
            final['global'][0] = 7
            return {**p, 'rewards':np.ones(2, dtype=np.float32), 'terminated':np.zeros(2, bool),
                    'truncated':np.ones(2, bool), 'final_observations':{0:final}, 'episodes':[
                        {'env':0,'reason':'step_limit','won':False},
                        {'env':1,'reason':'refused','won':False}], 'stats':{'decisions':1,'refusals':1}}
    _, batch, _, stats, _ = collect(TimedOut(), packet(2), ValueFromPublic(), 1, 'cpu')
    assert stats['decisions'] == 1
    assert batch['valid'].tolist() == [[True, False]]
    assert batch['next_values'].tolist() == [[7., 0.]]
    assert batch['outcomes'].isnan().all()


def test_aux_outcome_tracks_only_within_episode():
    from balatro_ai.ppo import outcome_targets
    y = torch.tensor([[torch.nan], [0.], [torch.nan], [1.], [torch.nan]])
    got = outcome_targets(y, torch.tensor([[False],[True],[False],[True],[False]]))
    torch.testing.assert_close(got[:4,0], torch.tensor([0.,0.,1.,1.]))
    assert got[-1,0].isnan()


def test_public_boss_identity_changes_contextual_value():
    model = ActorCritic({**SPEC, 'global_dim':256}, width=32, layers=1, heads=4)
    obs = to_tensors(packet(), 'cpu')
    obs['global'] = torch.zeros(4, 256)
    obs['global'][:, 251:253] = torch.tensor([[1,2],[1,3],[2,2],[2,3]]) / 32
    model(obs)[1].sum().backward()
    assert model.active_blind.weight.grad[1:3].abs().sum() > 0
    assert model.upcoming_boss.weight.grad[2:4].abs().sum() > 0


def test_public_rebuild_is_censored_and_retains_native_work_counts():
    from balatro_ai.train import collect, add_episode, empty_summary

    class ValueFromPublic(torch.nn.Module):
        def forward(self, obs):
            v = obs['global'][:, 0]
            return v.new_zeros(obs['mask'].shape).masked_fill(~obs['mask'], -torch.inf), v, v

    fault = dict(env=0, stake=1, deck='b_red', won=False, ante=1, reason='public_rebuild')
    class RebuildFailure:
        def step(self, actions):
            # Even if a future engine returns a final frame, a reconstruction fault is invalid.
            final = {k:v[0].copy() for k,v in packet(1).items()}
            return {**packet(1), 'rewards':np.array([1.], np.float32), 'terminated':np.array([False]),
                    'truncated':np.array([True]), 'final_observations':{0:final}, 'episodes':[fault],
                    'stats':{'decisions':1,'rebuild_errors':1,'candidate_pruned':17}}
    _, batch, episodes, stats, _ = collect(RebuildFailure(), packet(1), ValueFromPublic(), 1, 'cpu')
    assert batch['valid'].tolist() == [[False]]
    assert batch['outcomes'].isnan().all()
    assert stats['decisions'] == stats['rebuild_errors'] == 1 and stats['candidate_pruned'] == 17
    summary = empty_summary()
    for row in [*episodes, {**fault,'reason':'loss'}, {**fault,'reason':'win','won':True}]:
        add_episode(summary, row)
    assert summary['attempts'] == 3 and summary['episodes'] == 2 and summary['wins'] == 1
    assert summary['censored_episodes'] == 1 and summary['censored_by_reason'] == {'public_rebuild':1}
    assert summary['by_stake']['1']['episodes'] == 2


@pytest.mark.parametrize('fault', [{'censored':1}, {'attempts':21}, {'attempted':21},
                                   {'quality_valid':False}, {'episodes':0}])
def test_censored_validation_cannot_promote(fault):
    c = Curriculum([1], minimum=16, threshold=.5)
    cell = dict(stake=1, episodes=20, wins=20)
    cell.update(fault)
    assert not c.observe(dict(eval_id='x',split='validation',cells=[cell]))
    assert c.stakes == [1]


def test_full_episode_outcome_reservoir_spans_rollouts_and_clears_faults():
    from balatro_ai.train import collect
    from balatro_ai.ppo import OutcomeReservoir

    class ValueFromPublic(torch.nn.Module):
        def forward(self, obs):
            v = obs['global'][:, 0]
            return v.new_zeros(obs['mask'].shape).masked_fill(~obs['mask'], -torch.inf), v, v

    class SevenStepEpisode:
        def __init__(self):
            self.step_count = 0
        def step(self, actions):
            self.step_count += 1
            p = packet(2)
            p['global'][:,0] = self.step_count
            end = self.step_count == 7
            return {**p, 'rewards':np.zeros(2, np.float32), 'terminated':np.array([end,False]),
                    'truncated':np.array([False,end]), 'final_observations':{},
                    'episodes':[{'env':0,'reason':'win','won':True},
                                {'env':1,'reason':'public_rebuild','won':False}] if end else [],
                    'stats':{'decisions':2}}
    cache = OutcomeReservoir(2, per_episode=4, seed=2)
    env, model = SevenStepEpisode(), ValueFromPublic()
    frame, batch, *_ = collect(env, packet(2), model, 4, 'cpu', outcome_memory=cache)
    assert batch['completed_outcomes'] == [] and all(len(a)==4 for a in cache.slots)
    _, batch, *_ = collect(env, frame, model, 3, 'cpu', outcome_memory=cache)
    samples = batch['completed_outcomes']
    assert len(samples)==4 and samples[0][0]['global'][0] == 0
    assert all(y == 1 for _,y in samples) and all(not a for a in cache.slots)
    assert all(set(row) == {'global','entities'} for row,y in samples)
    assert batch['outcomes'].isnan().all()
    cfg = {'epochs':1,'minibatch':6}
    actual = ActorCritic(SPEC, width=32, layers=1, heads=4)
    from balatro_ai.train import learn
    metrics = learn(actual, torch.optim.Adam(actual.parameters()), batch, cfg)
    assert metrics['outcome_samples'] == 4 and metrics['outcome_loss'] > 0


def test_completed_outcome_cache_bound():
    from balatro_ai.ppo import OutcomeReservoir
    cache = OutcomeReservoir(2, per_episode=2, completed_limit=3)
    p = packet(2)
    for _ in range(7):
        cache.observe(p, np.array([True,True]), np.array([1.,0.]))
    assert len(cache.drain()) == 3 and cache.drain() == []


def test_native_float_stake_uses_integer_dashboard_key():
    from balatro_ai.train import add_episode, empty_summary

    summary = empty_summary()
    add_episode(summary, dict(stake=1.0, deck='b_red', won=False, ante=2, reason='loss'))
    assert summary['by_stake'] == {'1':dict(episodes=1, wins=0, ante_sum=2, max_ante=2)}


def test_resume_merges_mixed_historical_stake_keys_idempotently():
    from balatro_ai.train import normalize_stake_summary

    summary = {'episodes':10,'wins':4,'by_stake':{
        '1.0':dict(episodes=5,wins=2,ante_sum=17,max_ante=8),
        '1':dict(episodes=3,wins=1,ante_sum=7,max_ante=4),
        '8.0':dict(episodes=2,wins=1,ante_sum=10,max_ante=8)}}
    expected = {'episodes':10,'wins':4,'by_stake':{
        '1':dict(episodes=8,wins=3,ante_sum=24,max_ante=8),
        '8':dict(episodes=2,wins=1,ante_sum=10,max_ante=8)}}
    normalize_stake_summary(summary)
    assert summary == expected
    normalize_stake_summary(summary)
    assert summary == expected


def test_collection_reports_public_phase_ante_deck_and_controllable_coverage():
    from balatro_ai.train import collect

    class PublicPolicy(torch.nn.Module):
        def forward(self, obs):
            v = obs['global'][:, 0]
            return v.new_zeros(obs['mask'].shape).masked_fill(~obs['mask'], -torch.inf), v, v

    current = packet(2)
    current['meta'] = np.array([[1,1,0,2,0,0,0,0], [3,8,2,4,0,0,0,0]], np.float32)
    current['mask'][1,1] = 0
    class Step:
        def step(self, actions):
            return {**current, 'rewards':np.zeros(2,np.float32), 'terminated':np.zeros(2,bool),
                    'truncated':np.zeros(2,bool), 'episodes':[], 'stats':{'decisions':2}}
    _, _, _, stats, _ = collect(Step(), current, PublicPolicy(), 2, 'cpu')
    coverage = stats['coverage']
    assert coverage['by_phase'] == {'1':2, '3':2}
    assert coverage['policy_by_phase'] == {'1':2}
    assert coverage['by_ante'] == {'2':2, '4':2}
    assert coverage['by_deck'] == {'b_red':2, 'b_yellow':2}
    assert coverage['by_deck_stake'] == {'b_red:1':2, 'b_yellow:8':2}


def test_forward_in_chunks_gives_the_whole_batch_in_order():
    """Collection may run the policy a few thousand lanes at a time to bound GPU memory;
    the rows come back in order and equal to the one-pass result."""
    from balatro_ai.train import forward_in_chunks
    torch.manual_seed(3)
    model = ActorCritic(SPEC, width=16, layers=1, heads=2).eval()
    frames = packet(8)
    frames['global'] = np.random.default_rng(5).normal(size=(8, 8)).astype(np.float32)
    frames['entities'][5:, 2, 0] = 1                        # the last lanes hold one more entity
    sizes = []
    seen = model.forward

    def counting(obs):
        sizes.append(len(obs['mask']))
        return seen(obs)
    model.forward = counting
    with torch.no_grad():
        whole = forward_in_chunks(model, frames, 'cpu', 'fp32', 0)
        assert sizes == [8]
        parts = forward_in_chunks(model, frames, 'cpu', 'fp32', 3)
        assert sizes == [8, 3, 3, 2]
        assert forward_in_chunks(model, frames, 'cpu', 'fp32', 8)[0].shape == whole[0].shape and sizes[-1] == 8
    assert len(parts) == len(whole)
    for a, b in zip(whole, parts):
        assert a.shape == b.shape and torch.allclose(a, b, atol=1e-5, equal_nan=True)
