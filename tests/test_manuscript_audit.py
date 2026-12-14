"""Provenance follows checkpoint identity; recall accounting remains exhaustive."""
import json

import pandas as pd
import pytest

from experiments.pipeline_design.result_audit import digest, model_evidence, recall_rows, render_models


def test_replacing_alias_checkpoint_invalidates_historical_inference(tmp_path):
    checkpoint = tmp_path/'case.json'
    checkpoint.write_text(json.dumps({'competitor': {'model': 'jev-latest'}, 'records': []}))
    history = {'checkpoints': {str(checkpoint): {'sha256': digest(checkpoint), 'inferred_model': 'jev-1.13.0'}}}
    assert model_evidence(checkpoint, history)[0] == 'jev-1.13.0'
    checkpoint.write_text(json.dumps({'competitor': {'model': 'jev-latest'}, 'records': ['new result']}))
    assert 'unresolved' in model_evidence(checkpoint, history)[1]
    checkpoint.write_text(json.dumps({'competitor': {'model': 'jev-1.15.0'}}))
    model, evidence = model_evidence(checkpoint, history)
    assert model == 'jev-1.15.0'
    rendered = render_models({'cohorts': [{'cohort': 'Replacement validation', 'models': [{'model': model, 'evidence': evidence}]}],
                              'reviewer_requested_ids': ['gpt-new-reviewer']})
    assert 'jev-1.15.0' in rendered and 'gpt-new-reviewer' in rendered
    assert 'date-based inferences' in rendered


def test_recorded_response_model_takes_precedence_over_alias_inference(tmp_path):
    checkpoint = tmp_path/'case.json'
    checkpoint.write_text(json.dumps({'competitor': {'model': 'jev-latest'}, 'resolved_model': 'jev-1.16.0'}))
    assert model_evidence(checkpoint, {}) == ('jev-1.16.0', 'provider-recorded')


def test_loss_accounting_uses_selected_reviewer_and_reconciles(tmp_path):
    (tmp_path/'frozen_pipelines.json').write_text(json.dumps({'branches': {'proprietary': {'reviewer': {'name': 'new-reviewer'}}}}))
    frame = pd.DataFrame([{'name': 'new-reviewer', 'branch': 'proprietary', 'phenotype': 'test',
                          'available_narrow': 10, 'unavailable_narrow': 2, 'tp': 7,
                          'fn_unclassified': 2, 'fn_classified': 1, 'recall': .7}])
    frame.to_csv(tmp_path/'review_metrics.csv', index=False)
    result = recall_rows(tmp_path)
    assert len(result) == 1 and result.iloc[0].reference_narrow == 12
    assert result.iloc[0].recall == .7
    frame.loc[0, 'fn_classified'] = 3
    frame.to_csv(tmp_path/'review_metrics.csv', index=False)
    with pytest.raises(ValueError, match='does not reconcile'):
        recall_rows(tmp_path)
