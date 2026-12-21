import pytest

from balatro_ai.curriculum import Curriculum


DECKS = ['b_red', 'b_blue', 'b_black']


def evaluation(wins=(24, 24, 8), counts=(32, 32, 32), **extra):
    cells = [dict(deck=d, stake=1, wins=w, episodes=n, attempts=n, censored=0, quality_valid=True)
             for d, w, n in zip(DECKS, wins, counts)]
    row = dict(eval_id='a', split='validation', stake=1, cells=cells,
               episodes=sum(counts), attempts=sum(counts), wins=sum(wins), quality_valid=True, censored=0)
    row.update(extra)
    return row


def curriculum():
    return Curriculum([1], minimum=32, threshold=.55, required_decks=DECKS, deck_floor=.2)


def test_every_deck_needs_coverage_but_not_the_same_high_win_rate():
    c = curriculum()
    row = evaluation()
    summary = c.assess(row)
    assert summary['eligible'] and summary['covered_decks'] == 3
    assert summary['mean_rate'] == pytest.approx(56/96)
    assert summary['min_rate'] == .25
    assert c.observe(row) and c.stakes == [1, 2]


def test_single_deck_cannot_certify_a_universal_policy():
    c = curriculum()
    row = evaluation(wins=(32, 32, 32))
    row['cells'] = row['cells'][:1]
    assert not c.assess(row)['eligible']
    assert not c.observe(row)


@pytest.mark.parametrize('changes', [dict(counts=(32, 32, 16)), dict(wins=(32, 32, 0))])
def test_per_deck_sample_minimum_and_floor_block_aggregate_shortcuts(changes):
    c = curriculum()
    assert not c.observe(evaluation(**changes))
    assert c.stakes == [1]


def test_validation_objective_weights_decks_equally_not_by_sample_count():
    c = Curriculum([1], minimum=20, threshold=.6, required_decks=DECKS, deck_floor=.2)
    row = evaluation(wins=(900, 5, 5), counts=(1000, 20, 20))
    summary = c.assess(row)
    assert summary['mean_rate'] == pytest.approx((.9+.25+.25)/3)
    assert not summary['eligible'] and not c.observe(row)


def test_faults_test_results_and_duplicate_cells_cannot_promote():
    for bad in ('fault', 'test', 'duplicate'):
        row = evaluation()
        if bad == 'fault':
            row['cells'][1].update(censored=1, quality_valid=False)
        elif bad == 'test':
            row['split'] = 'test'
        else:
            row['cells'].append(dict(row['cells'][0]))
        c = curriculum()
        assert not c.assess(row)['coverage_complete']
        assert not c.observe(row)


def test_full_coverage_score_is_available_even_before_promotion_threshold():
    c = curriculum()
    summary = c.assess(evaluation(wins=(2, 3, 1)))
    assert summary['coverage_complete'] and not summary['eligible']
    assert summary['mean_rate'] == pytest.approx(6/96)


def test_resume_remembers_the_validation_identity_without_repromoting_it():
    c = Curriculum([1, 2], minimum=32, threshold=.55, required_decks=DECKS,
                   deck_floor=.2, last_eval='a')
    row = evaluation()
    for cell in row['cells']:
        cell['stake'] = 2
    assert not c.observe(row)


def test_universal_decks_are_exposed_from_initial_white_stake():
    from balatro_ai import train
    assert callable(getattr(train, 'training_decks', None)), 'training deck selection is not implemented'
    assert train.training_decks({'decks':['b_red']}) == train.ALL_DECKS
    assert train.training_decks({'universal_decks':False,'decks':['b_red']}) == ['b_red']


def test_default_validation_command_covers_the_actual_training_decks():
    from balatro_ai import train
    from pathlib import Path
    assert callable(getattr(train, 'validation_command', None)), 'universal validation command is not implemented'
    command = train.validation_command(Path('snapshot.pt'), Path('runs/a'), 1, {}, DECKS)
    start = command.index('--decks')+1
    assert command[start:start+3] == DECKS
    assert command[command.index('--episodes')+1] == '32'


def test_best_checkpoint_never_compares_against_a_different_deck_objective():
    from balatro_ai import train
    assert callable(getattr(train, 'validation_ranking', None)), 'objective-aware ranking is not implemented'
    assessment = curriculum().assess(evaluation(wins=(2, 3, 1)))
    objective = dict(metric='equal_deck_win_rate_v1', decks=DECKS, minimum=32)
    legacy = dict(best_validation=[1, 1.])
    new_rank = train.validation_ranking(assessment, 1, legacy, objective)
    assert new_rank == (1, 6/96, 1/32)
    matching = dict(best_validation=[1, .75, .5], best_validation_objective=objective)
    assert train.validation_ranking(assessment, 1, matching, objective) is None
    missing = curriculum().assess(evaluation(counts=(32, 32, 16)))
    assert train.validation_ranking(missing, 1, legacy, objective) is None
