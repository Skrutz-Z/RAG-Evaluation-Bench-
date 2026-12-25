import pytest

from rag_eval_bench.data import parse_squad

TINY_SQUAD = {
    "data": [
        {
            "title": "Normans",
            "paragraphs": [
                {
                    "context": "The Normans were a people in France. They gave their name to "
                    "Normandy. Rollo was their first ruler.",
                    "qas": [
                        {
                            "id": "q1",
                            "question": "In what country is Normandy?",
                            "is_impossible": False,
                            "answers": [{"text": "France", "answer_start": 29}],
                        },
                        {
                            "id": "q2",
                            "question": "Who was the first Norman ruler?",
                            "is_impossible": False,
                            "answers": [{"text": "Rollo", "answer_start": 71}],
                        },
                        {
                            "id": "q3",
                            "question": "What is the capital of Mars?",
                            "is_impossible": True,
                            "answers": [],
                        },
                    ],
                },
                {
                    "context": "Norman architecture uses round arches. Castles were built "
                    "across England after 1066.",
                    "qas": [
                        {
                            "id": "q4",
                            "question": "What kind of arches does Norman architecture use?",
                            "is_impossible": False,
                            "answers": [{"text": "round arches", "answer_start": 25}],
                        },
                    ],
                },
            ],
        },
        {
            "title": "Photosynthesis",
            "paragraphs": [
                {
                    "context": "Photosynthesis converts light energy into chemical energy. "
                    "Chlorophyll absorbs mostly blue and red light.",
                    "qas": [
                        {
                            "id": "q5",
                            "question": "What does chlorophyll absorb?",
                            "is_impossible": False,
                            "answers": [{"text": "blue and red light", "answer_start": 86}],
                        },
                    ],
                }
            ],
        },
    ]
}


@pytest.fixture
def tiny():
    return parse_squad(TINY_SQUAD)
