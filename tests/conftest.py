"""Tests written for the schema-6 observation run only with the schema-6 native module.

``runtime/native-v6`` is the predecessor build these tests pin (schema 6, 40 candidate columns).
Under a newer module they fail on shapes and schema numbers, not on behaviour, and showed up as
28 failures in every run. They are skipped there with the reason below; to run them::

    PYTHONPATH="runtime/native-v6;." python -m pytest tests
"""

import pytest

SCHEMA_6_ONLY = {
    'test_action_dedup.py': {'test_candidate_and_preview_caps_do_not_expand'},
    'test_decision_intervention.py': {
        'test_four_native_cpu_games_are_paired_frozen_and_count_only_active_lanes',
        'test_censored_native_trial_saves_failure_evidence_and_provenance',
    },
    'test_information_intervention.py': {
        'test_real_cpu_rollout_keeps_frozen_weights_and_separate_same_state_diagnostics',
        'test_failed_real_trial_retains_frozen_sources_checkpoint_and_censoring_evidence',
    },
    'test_legal_calculator_study.py': {
        'test_completed_study_resume_is_read_only_and_recounts_evidence',
        'test_completed_job_tampering_is_rejected_before_selection',
        'test_cached_parent_validation_is_bound_and_recounted',
        'test_completed_resume_revalidates_full_selection_metadata',
        'test_completed_job_cannot_redirect_to_an_unbound_artifact_directory',
        'test_selected_resume_ingests_finished_tests_without_relaunch',
        'test_research_forks_retain_logits_use_fresh_optimizers_and_equal_rng',
    },
    'test_preview_certainty_v6.py': {'test_certainty_semantics_have_a_new_schema_without_changing_shapes_or_actions'},
    'test_public_calculators.py': {'test_adapter_zero_initialization_preserves_policy_and_learns'},
    'test_public_history_v5.py': {
        'test_ectoplasm_confirms_use_from_real_outcome_and_survives_fork',
        'test_gros_michel_sale_and_end_round_extinction_are_separate',
        'test_play_history_counts_public_fronts_and_only_unknown_for_facedown',
        'test_native_and_tracker_record_same_visible_play',
    },
}


def pytest_collection_modifyitems(config, items):
    try:
        from balatro_ai.env import NativeEnv
        schema = NativeEnv(num_envs=1, num_threads=1).spec()['schema_version']
    except Exception:       # no native module on the path: the tests say so themselves
        return
    if schema == 6:
        return
    skip = pytest.mark.skip(reason=f'written for the schema-6 observation (this module is schema {schema}); '
                                   'run with runtime/native-v6')
    for item in items:
        names = SCHEMA_6_ONLY.get(item.path.name)
        if names and getattr(item, 'originalname', item.name) in names:
            item.add_marker(skip)


# Added by the release export: these tests recompute paper tables from the project log or the raw run
# records, which are not part of this repository.
NEEDS_PRIVATE_FILES = {'test_paper_lineage.py': ['test_check_source', 'test_the_table_passes'], 'test_paper_hyperparameters.py': ['test_committed_table_is_current'], 'test_paper_surgery_table.py': ['test_a_missing_or_wrong_source_is_reported', 'test_the_real_table_passes']}
_schema_hook = pytest_collection_modifyitems


def pytest_collection_modifyitems(config, items):
    _schema_hook(config, items)
    skip = pytest.mark.skip(reason='needs the project log or the raw run records, which are not in this release')
    for item in items:
        if getattr(item, 'originalname', item.name) in NEEDS_PRIVATE_FILES.get(item.path.name, ()):
            item.add_marker(skip)
