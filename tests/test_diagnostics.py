"""Tests for original-pixel diagnostics and their interpretation."""

import dataclasses
import json

import numpy as np
import pytest

from stitcher import _diagnostics as diagnostics


def test_alignment_uses_pixel_centers_final_matrix_and_row_path() -> None:
    source = np.array([[2.0, 3.0], [10.0, 8.0], [200.0, 20.0]])
    errors = np.array([1.0, 2.0, 3.0])
    destination = source + np.column_stack((errors, np.zeros(3)))
    scales = (0.4, 0.5, 0.25, 0.8)
    src_preview = (source + 0.5) * scales[2:] - 0.5
    dst_preview = (destination + 0.5) * scales[:2] - 0.5
    result = diagnostics.alignment_statistics(
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        (src_preview, dst_preview),
        scales,
        np.arange(30, dtype=float),
    )
    assert result.inlier_count == 3
    assert result.median_px == pytest.approx(2.0)
    assert result.p95_px == pytest.approx(2.9)
    assert result.seam_inlier_count == 2
    assert result.seam_median_px == pytest.approx(1.5)
    assert result.seam_p95_px == pytest.approx(1.95)
    assert result.seam_distance_px == 100.0


def test_empty_matches_and_json_schema() -> None:
    result = diagnostics.alignment_statistics(
        np.eye(2, 3),
        (np.empty((0, 2)), np.empty((0, 2))),
        (1.0, 1.0, 1.0, 1.0),
        np.array([0.0]),
    )
    assert result.inlier_count == result.seam_inlier_count == 0
    assert result.median_px is result.p95_px is None
    assert result.seam_median_px is result.seam_p95_px is None
    report = diagnostics.StitchReport(
        result,
        diagnostics.SeamStatistics(20, None, None, 0, 0),
        8,
        16,
        16,
        False,
        True,
        True,
    )
    data = json.loads(json.dumps(dataclasses.asdict(report), allow_nan=False))
    assert data["schema_version"] == 2
    assert data["matching"] is None
    assert data["seam"]["matching"] is None
    assert data["alignment"]["median_px"] is None
    assert data["seam"]["adaptive_pixels"] == 0
    assert data["output_icc"] is True
    summary = diagnostics.format_summary(report)
    assert "n/a (no local inliers)" in summary[1][0]
    assert "n/a (missing samples)" in summary[2][0]


def make_report(median: float, count: int = 5) -> diagnostics.StitchReport:
    return diagnostics.StitchReport(
        diagnostics.AlignmentStatistics(
            count, median, median, count, median, median, 100.0
        ),
        diagnostics.SeamStatistics(10, 8.0, 10.0, 42, 43),
        8,
        16,
        16,
        False,
        True,
        True,
    )


@pytest.mark.parametrize(
    ("median", "label", "severity"),
    [
        (0.999, "low", "good"),
        (1.0, "inspect", "warning"),
        (2.0, "inspect", "warning"),
        (2.001, "review", "bad"),
    ],
)
def test_local_rating_boundaries(median: float, label: str, severity: str) -> None:
    text, actual = diagnostics.format_summary(make_report(median))[1]
    assert f"rating: {label}" in text
    assert actual == severity


def test_sparse_and_seam_comparisons() -> None:
    report = make_report(0.2, count=4)
    assert "limited" in diagnostics.format_summary(report)[1][0]
    assert "lower than straight baseline" in diagnostics.format_summary(report)[2][0]
    for value, expected in [(9.5, "similar"), (10.5, "similar"), (11.0, "higher")]:
        seam = dataclasses.replace(report.seam, adaptive_mean_8bit=value)
        text, _ = diagnostics.format_summary(dataclasses.replace(report, seam=seam))[2]
        assert expected in text
        assert "42 valid pixels" in text and "43 valid pixels" in text


def test_matching_schema_and_summary() -> None:
    report = make_report(0.2)
    report = dataclasses.replace(
        report,
        matching=diagnostics.MatchStatistics(True, 0.5, 200, (1.2,), (-0.1,), None),
        seam=dataclasses.replace(
            report.seam,
            matching=diagnostics.MatchRenderStatistics(42, 10, 5, 0.01),
        ),
    )
    data = json.loads(json.dumps(dataclasses.asdict(report), allow_nan=False))
    assert data["matching"]["strength"] == 0.5
    assert data["seam"]["matching"]["before_mean_8bit"] == 10
    lines = diagnostics.format_summary(report)
    assert "applied" in lines[-2][0] and "0.50" in lines[-2][0]
    assert "before 10.00" in lines[-1][0]
    assert "after 5.00" in lines[-1][0]
    assert "1.00%" in lines[-1][0] and lines[-1][1] == "warning"
    skipped = dataclasses.replace(
        report,
        matching=dataclasses.replace(
            report.matching, applied=False, reason="low confidence"
        ),
    )
    assert "low confidence" in diagnostics.format_summary(skipped)[-2][0]
    assert diagnostics.format_summary(skipped)[-2][1] == "warning"
