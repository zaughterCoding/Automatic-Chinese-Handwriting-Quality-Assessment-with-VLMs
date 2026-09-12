import sys
import types

from handwriting_assessment.metrics import compute_f1, compute_rouge_score, normalize_label


def test_normalize_label_accepts_explanatory_generation():
    assert normalize_label("答案：优秀。") == "优秀"
    assert normalize_label("无法判断") is None


def test_compute_f1_returns_macro_and_micro_metrics():
    result = compute_f1(["优秀", "答案：中等", "不合格"], ["优秀", "中等", "优秀"])
    assert result["优秀"]["P"] == 1.0
    assert result["优秀"]["R"] == 0.5
    assert "macro" in result
    assert "micro" in result


def test_compute_f1_rejects_mismatched_lengths():
    try:
        compute_f1(["优秀"], ["优秀", "中等"])
    except ValueError as exc:
        assert "same length" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_compute_rouge_score_uses_weighted_task2_formula(monkeypatch):
    class FakeRouge:
        def get_scores(self, predictions, references, avg):
            assert avg is True
            assert predictions == ["好 字"]
            assert references == ["好 字"]
            return {
                "rouge-1": {"f": 0.5},
                "rouge-2": {"f": 0.25},
                "rouge-l": {"f": 0.75},
            }

    fake_module = types.SimpleNamespace(Rouge=FakeRouge)
    monkeypatch.setitem(sys.modules, "rouge_chinese", fake_module)

    result = compute_rouge_score(["好字"], ["好字"])

    assert result == {
        "ROUGE-1": 0.5,
        "ROUGE-2": 0.25,
        "ROUGE-L": 0.75,
        "score": 0.525,
    }


def test_compute_rouge_score_rejects_mismatched_lengths():
    try:
        compute_rouge_score(["好"], ["好", "坏"])
    except ValueError as exc:
        assert "same length" in str(exc)
    else:
        raise AssertionError("expected ValueError")
