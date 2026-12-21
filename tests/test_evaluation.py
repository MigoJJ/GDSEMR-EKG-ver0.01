import numpy as np
import pytest

from src.models.evaluation import evaluate_with_thresholds, find_best_thresholds


def test_thresholds_only_use_validation_and_fallback_for_ineligible_classes():
    y = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 0], [1, 0, 0],
                  [1, 0, 0], [0, 0, 0], [0, 0, 0]])
    p = np.array([[.7, .7, .1], [.7, .7, .1], [.6, .2, .1], [.6, .2, .1],
                  [.6, .2, .1], [.4, .2, .1], [.3, .2, .1]])
    thresholds, details = find_best_thresholds(y, p, candidates=np.array([.4, .5, .6]))
    np.testing.assert_allclose(thresholds, [.5, .5, .5])
    assert [d['optimized'] for d in details] == [True, False, False]
    assert details[2]['n_positive'] == 0
    metrics = evaluate_with_thresholds(y, p, thresholds, ['A', 'B', 'C'])
    assert metrics['macro_auroc'] == 1.0
    assert metrics['auroc_defined_classes'] == 2
    assert metrics['per_class']['C']['auroc'] is None
    assert metrics['per_class']['C']['sensitivity'] is None
    assert not metrics['per_class']['A']['reportable']
    assert metrics['macro_f1'] == pytest.approx(2 / 3)
    assert metrics['micro_f1'] == pytest.approx(1.0)


def test_no_defined_auroc_is_none_and_false_positives_are_counted():
    y = np.zeros((4, 2)); p = np.full((4, 2), .6)
    metrics = evaluate_with_thresholds(y, p, [.5, .5], ['A', 'B'])
    assert metrics['macro_auroc'] is None
    assert metrics['macro_f1'] == 0
    assert metrics['per_class']['A']['specificity'] == 0


@pytest.mark.parametrize('labels, probabilities', [(np.array([[2]]), np.array([[.5]])),
                                                    (np.array([[1]]), np.array([[np.nan]])),
                                                    (np.array([]), np.array([]))])
def test_invalid_data_rejected(labels, probabilities):
    with pytest.raises(ValueError):
        find_best_thresholds(labels, probabilities)
