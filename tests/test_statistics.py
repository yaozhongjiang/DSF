import numpy as np

from lorasteer.evaluation.statistics import infer_paired


def test_paired_inference_detects_shift():
    left = np.arange(20, dtype=float) + 1
    right = np.arange(20, dtype=float)
    result = infer_paired(left, right, bootstrap_samples=1000, permutation_samples=2000)
    assert result.mean_difference == 1.0
    assert result.ci_low > 0
    assert result.permutation_p < 0.01
