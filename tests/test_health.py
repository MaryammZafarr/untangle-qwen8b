from untangle_qwen8b import files
from untangle_qwen8b.analysis import health


def engine_verdict(tmp_path, rows: list[dict]) -> tuple[str, bool]:
    report = health.Report(tmp_path, "qwen8b", 0.0, None)
    files.write_csv(report.folder("ceiling") / "engine_000.csv", rows)
    health.engine(report, report.folder("ceiling"), "ceiling")
    return report.lines[-1], report.verdicts[-1][1]


def picture(image_id: str, max_gap: float, mean_gap: float, rows: int) -> dict:
    return {"image_id": image_id, "max_gap": max_gap, "mean_gap": mean_gap, "rows": rows,
            "greedy_gold_equal": True, "answers_equal": True}


def test_the_mean_gap_is_taken_over_all_rows(tmp_path):
    # one picture's own mean is above 0.005, but over all 40 rows the mean is 0.004 (README note 4)
    line, ok = engine_verdict(tmp_path, [picture("a", 0.03, 0.016, 10)] + [picture(f"b{i}", 0.0, 0.0, 10) for i in range(3)])
    assert ok and "over all 40 rows 0.004" in line


def test_the_mean_gap_over_all_rows_still_has_its_limit(tmp_path):
    _, ok = engine_verdict(tmp_path, [picture("a", 0.03, 0.016, 10), picture("b", 0.0, 0.0, 10)])
    assert not ok


def test_the_largest_gap_keeps_its_limit(tmp_path):
    _, ok = engine_verdict(tmp_path, [picture("a", 0.0625, 0.0001, 10)] + [picture(f"b{i}", 0.0, 0.0, 10) for i in range(99)])
    assert not ok
