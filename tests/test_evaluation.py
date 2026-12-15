from qml_suite.evaluation import evaluate_predictions


def test_metrics_are_valid():
    result = evaluate_predictions([0, 1, 0, 1], [0, 1, 1, 1])
    assert result["accuracy"] == 0.75
    assert 0 <= result["f1_macro"] <= 1
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]
