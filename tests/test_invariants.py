# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Tests for pairwise ranking fidelity, Kendall tau, and Spearman rank correlation."""

from __future__ import annotations

import math

import pytest

from sciml_precision_audit import ranking_fidelity_audit


def test_ranking_fidelity_exact_kendall_inversions_and_top1_flip() -> None:
    ref_scores = [0.10, 0.20, 0.30, 0.40]
    cand_scores = [0.22, 0.12, 0.45, 0.35]

    report = ranking_fidelity_audit(ref_scores, cand_scores, lower_is_better=True)

    assert report.total_pairs == 6
    assert report.pairwise_inversions == 2
    assert report.inversion_rate == pytest.approx(2.0 / 6.0, rel=1e-12)
    assert report.kendall_tau_a == pytest.approx(1.0 / 3.0, rel=1e-12)
    assert report.kendall_tau_b == pytest.approx(1.0 / 3.0, rel=1e-12)
    assert report.kendall_tau == pytest.approx(1.0 / 3.0, rel=1e-12)
    assert report.top1_preserved is False
    assert report.spearman_rho == pytest.approx(0.6, rel=1e-12)
    assert report["pairwise_inversions"] == 2
    assert report.to_dict()["top1_preserved"] is False


def test_ranking_fidelity_ties_higher_is_better_and_scipy_parity() -> None:
    ref_scores = [1.0, 2.0, 3.0, 4.0, 5.0]
    cand_scores = [1.0, 2.0, 2.0, 5.0, 4.0]

    report = ranking_fidelity_audit(ref_scores, cand_scores, lower_is_better=False)
    assert report.top1_preserved is False
    assert report.total_pairs == 10
    assert report.pairwise_inversions == 1
    assert report.kendall_tau_a == pytest.approx((8 - 1) / 10.0, rel=1e-12)
    assert report.kendall_tau_b == pytest.approx(7.0 / math.sqrt(90.0), rel=1e-12)

    scipy_stats = pytest.importorskip("scipy.stats")
    scipy_tau = scipy_stats.kendalltau(ref_scores, cand_scores, variant="b").statistic
    scipy_rho = scipy_stats.spearmanr(ref_scores, cand_scores).statistic
    assert report.kendall_tau_b == pytest.approx(float(scipy_tau), rel=1e-12)
    assert report.spearman_rho == pytest.approx(float(scipy_rho), rel=1e-12)


def test_ranking_fidelity_constant_collapse() -> None:
    report = ranking_fidelity_audit([0.1, 0.2, 0.3], [0.5, 0.5, 0.5], lower_is_better=True)
    assert report.kendall_tau_a == 0.0
    assert report.kendall_tau_b == 0.0
    assert report.spearman_rho == 0.0
    assert report.top1_preserved is False


def test_ranking_fidelity_top1_fails_on_new_tie_at_the_top() -> None:
    report = ranking_fidelity_audit([1.0, 2.0, 3.0], [1.0, 1.0, 3.0], lower_is_better=True)
    assert report.top1_preserved is False


def test_ranking_fidelity_top1_passes_when_one_of_two_tied_winners_is_kept() -> None:
    report = ranking_fidelity_audit([1.0, 1.0, 3.0], [1.0, 2.0, 3.0], lower_is_better=True)
    assert report.top1_preserved is True
