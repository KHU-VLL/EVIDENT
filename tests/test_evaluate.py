import sys

import pytest

import evaluate


def test_compute_metrics_rejects_empty_results():
    with pytest.raises(ValueError, match="empty evaluation cohort"):
        evaluate.compute_metrics([])


def test_compute_metrics_preserves_first_prediction_and_invalid_samples():
    results = [
        {"predictions": [[0, 2]], "gt_windows": [[5, 6], [0, 3]]},
        {"predictions": [[5, 6], [0, 2]], "gt_windows": [[0, 2]]},
        {"predictions": [], "gt_windows": [[0, 2]]},
        {"predictions": [[0, 2]], "gt_windows": []},
    ]
    assert evaluate.compute_metrics(results) == pytest.approx(
        {
            "R1@0.3": 25.0,
            "R1@0.5": 25.0,
            "R1@0.7": 0.0,
            "mIoU": 100.0 / 6,
            "num_samples": 4,
            "num_invalid": 1,
        }
    )


def test_compute_metrics_all_invalid_predictions_are_zero():
    assert evaluate.compute_metrics(
        [{"predictions": [], "gt_windows": [[0, 2]]}]
    ) == {
        "R1@0.3": 0.0,
        "R1@0.5": 0.0,
        "R1@0.7": 0.0,
        "mIoU": 0.0,
        "num_samples": 1,
        "num_invalid": 1,
    }


@pytest.mark.parametrize("distributed", [False, True])
def test_main_rejects_empty_annotation_before_model_setup(
    tmp_path, monkeypatch, distributed
):
    annotation = tmp_path / "empty.json"
    annotation.write_text("[]")
    output = tmp_path / "results.json"

    if distributed:
        monkeypatch.setenv("WORLD_SIZE", "2")
    else:
        monkeypatch.delenv("WORLD_SIZE", raising=False)

    def unexpected_setup(*args, **kwargs):
        pytest.fail("Empty annotations must fail before model or distributed setup")

    monkeypatch.setattr(evaluate.dist, "init_process_group", unexpected_setup)
    monkeypatch.setattr(evaluate.torch.cuda, "current_device", unexpected_setup)
    monkeypatch.setattr(evaluate, "resolve_checkpoint", unexpected_setup)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate.py",
            "--checkpoint",
            "unused",
            "--annotation",
            str(annotation),
            "--video_dir",
            str(tmp_path),
            "--output",
            str(output),
        ],
    )

    with pytest.raises(ValueError, match="no evaluation samples"):
        evaluate.main()
    assert not output.exists()
