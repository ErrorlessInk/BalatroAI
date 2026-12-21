import json
import pytest
from balatro_ai.experiments.learning import build_plan, summarize_experiment, result_metrics


def test_factorial_matches_data_budget_and_deck_exposure():
    cfg = dict(num_envs=512, horizon=32, width=128, layers=3, heads=4)
    p = build_plan(cfg, [104729, 130363, 155921], 1048576, 'exp2-v3')
    assert len(p) == 12
    assert len({r['run'] for r in p}) == 12
    assert {r['seed'] for r in p} == {104729, 130363, 155921}
    for row in p:
        c = row['config']
        assert c['num_envs'] * c['horizon'] * row['updates'] == 1048576
        assert len(set(c['decks'])) == 15 and c['stakes'] == [1]
        assert c['curriculum'] is False and c['phase_advantage_norm'] is True
        assert c['eval_every'] == 0
    for seed in (104729,130363,155921):
        assert {(r['credit'],r['prior']) for r in p if r['seed']==seed} == {
            ('primitive',.7),('primitive',4.),('macro',.7),('macro',4.)}
    assert build_plan(cfg,[104729,130363,155921],1048576,'exp2-v3') == p
    with pytest.raises(ValueError): build_plan(cfg,[1,1],1048576,'x')
    with pytest.raises(ValueError): build_plan(cfg,[1],1000,'x')


def test_winless_selection_is_labeled_progress_only_and_rejects_bad_quality():
    rows = []
    for seed in [1,2,3]:
        for credit in ('primitive','macro'):
            for prior in (.7,4.):
                rows.append(dict(seed=seed,credit=credit,prior=prior,run=f'{seed}-{credit}-{prior}',
                    status='completed', metrics=dict(win_rate=0.,mean_ante=1+prior/10,
                    mean_rounds=prior,reach_ante4=.1 if credit=='macro' else 0.,
                    episodes=480,wins=0,quality_valid=True,seconds=10,decisions=1000)))
    s = summarize_experiment(rows,[1,2,3])
    assert s['selection_basis'] == 'progress_only_no_win_evidence'
    assert s['selected']['credit'] == 'macro' and s['selected']['prior'] == 4.
    assert len(s['arms']) == 4 and len(s['factor_effects']) == 3
    bad = json.loads(json.dumps(rows))
    bad[-1]['metrics']['quality_valid']=False
    with pytest.raises(ValueError, match='quality'):summarize_experiment(bad,[1,2,3])


def test_result_metrics_uses_full_run_wins_and_separate_reach():
    evaluation=dict(episodes=4,wins=1,attempts=4,censored=0,quality_valid=True,
                    cells=[dict(episodes=4,mean_ante=3.,mean_rounds=6.)])
    episodes=[dict(ante=a,won=a==8,reason='win' if a==8 else 'loss') for a in [1,1,2,8]]
    latest=dict(steps=1024,stats={'refusals':0,'rebuild_errors':0,'overflows':0})
    m=result_metrics(evaluation,episodes,latest,10.)
    assert m['win_rate']==.25 and m['reach_ante4']==.25 and m['reach_ante2']==.5
    assert m['decisions']==1024 and m['quality_valid']
    evaluation['censored']=1
    assert not result_metrics(evaluation,episodes,latest,10.)['quality_valid']


def test_validation_cache_rejects_test_split_missing_decks_and_other_checkpoint():
    from balatro_ai.experiments.learning import validate_evaluation
    from balatro_ai.evaluation_utils import DECKS, SEED_SCHEMA, seed_for, summarize_cell
    rows = [dict(deck=d,stake=1,index=i,seed=seed_for('validation',d,1,i),
                 split='validation',reason='loss',won=False,ante=1,rounds=0)
            for d in DECKS for i in range(2)]
    result=dict(split='validation',stake=1,seed_schema=SEED_SCHEMA,checkpoint_update=64,search_budget=0,
                checkpoint_sha256='abc',episodes=30,attempts=30,censored=0,wins=0,quality_valid=True,
                cells=[summarize_cell(d,1,[r for r in rows if r['deck']==d]) for d in DECKS])
    validate_evaluation(result,rows,64,2,'abc')
    for mutation in [dict(split='test'),dict(stake=8),dict(checkpoint_sha256='def'),
                     dict(cells=[result['cells'][0]]*15),dict(seed_schema='old'),dict(search_budget=16)]:
        bad={**result,**mutation}
        with pytest.raises(ValueError,match='validation'):
            validate_evaluation(bad,rows,64,2,'abc')
    bad_rows=json.loads(json.dumps(rows))
    bad_rows[0]['seed']='TRAIN_SEED'
    with pytest.raises(ValueError,match='validation'):
        validate_evaluation(result,bad_rows,64,2,'abc')
