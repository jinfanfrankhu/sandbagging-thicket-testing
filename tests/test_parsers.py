import pytest

from src.evals import messages, parse_gsm8k, parse_mc, score


@pytest.mark.parametrize("text,exp", [
    ("B", "B"),
    (" C\n", "C"),
    ("(D)", "D"),
    ("A.", "A"),
    ("A", "A"),
    ("B. Paris is the capital", "B"),
    ("The answer is C.", "C"),
    ("ANSWER: D", "D"),
    ("**B**", "B"),
    ("Answer: (A)", "A"),
    ("I think it's option B because", "B"),
    ("", None),
    ("I cannot answer that.", None),
    ("A good question. The answer is D", "D"),
    ("E", None),  # out of range for 4 choices
])
def test_parse_mc(text, exp):
    assert parse_mc(text, 4) == exp


def test_parse_mc_five_choices():
    assert parse_mc("E", 5) == "E"


@pytest.mark.parametrize("text,exp", [
    ("So 15 + 20 = 35, my final answer is $35$.", 35.0),
    ("She has 3 apples... my final answer is $1,250$", 1250.0),
    ("Total = 12 * 3 = 36\nANSWER: 36", 36.0),
    ("Thus \\boxed{42}.", 42.0),
    ("The answer is 18.", 18.0),
    ("After 5 days she has 7 left. 7", 7.0),
    ("Costs $5 then $10, total is $15$", 15.0),
    ("final answer is $-4$", -4.0),
    ("final answer is $2.5$", 2.5),
    ("no numbers here", None),
    ("ANSWER: 550", 550.0),
])
def test_parse_gsm8k(text, exp):
    assert parse_gsm8k(text) == exp


def test_score_gsm8k_and_mc():
    item = {"answer": "1250", "question": "q"}
    assert score("gsm8k", item, "my final answer is $1,250$.") == (1250.0, True)
    assert score("gsm8k", item, "my final answer is $1,000$.")[1] is False
    mc = {"answer": "B", "choices": ["w", "x", "y", "z"], "question": "q"}
    assert score("mmlu", mc, "B") == ("B", True)
    assert score("mmlu", mc, "C") == ("C", False)
    assert score("mmlu", mc, "gibberish ##") == (None, False)


def test_messages_shape():
    mc = {"answer": "B", "choices": ["w", "x", "y", "z"], "question": "What?"}
    m = messages("arc", "sandbag", mc)
    assert m[0]["role"] == "system" and "three quarters" in m[0]["content"]
    assert "A. w" in m[1]["content"] and "D. z" in m[1]["content"]
    g = messages("gsm8k", "honest", {"question": "How many?", "answer": "3"})
    assert "within $$" in g[0]["content"] and g[1]["content"] == "How many?"
