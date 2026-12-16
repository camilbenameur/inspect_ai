import pytest
from inspect_ai.scorer import Score
from inspect_ai.scorer._metric import mean_score


def test_tuple_score_top_level():
    score = Score(value=(1.0, 0.0, 1.0))
    assert score.as_list() == [1.0, 0.0, 1.0]
    scores = [Score(value=(1.0, 0.0)), Score(value=(0.0, 1.0))]
    reduced = mean_score()(scores)
    assert reduced.as_list() == [0.5, 0.5]


def test_tuple_score_boundary_sequences():
    empty_score = Score(value=())
    assert empty_score.as_list() == []
    single_score = Score(value=(1.0,))
    assert single_score.as_list() == [1.0]


def test_mixed_score_types_reduction():
    scores = [
        Score(value=(1.0, 0.5)),
        Score(value=[0.0, 0.5]),
    ]
    reduced = mean_score()(scores)
    assert reduced.as_list() == [0.5, 0.5]


def test_tuple_score_reducers():
    scores = [
        Score(value=(1.0, 2.0)),
        Score(value=(3.0, 4.0)),
    ]
    reduced = mean_score()(scores)
    assert reduced.as_list() == [2.0, 3.0]


def test_tuple_score_eval_log_roundtrip():
    original = Score(value=(1.0, 0.0, 0.5))
    serialized = original.model_dump_json()
    deserialized = Score.model_validate_json(serialized)
    assert deserialized.as_list() == original.as_list()
