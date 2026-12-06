import pytest

from llmft import prompts

from .conftest import LABELS


def test_finetuned_prompt_is_one_line_per_field():
    text = prompts.prompt("Where is\nmy   card?")
    assert text == "Classify this bank customer's message.\nMessage: Where is my card?\nIntent:"


def test_zero_shot_prompt_lists_labels_before_the_message():
    text = prompts.prompt("Where is my card?", "zero-shot", LABELS)
    assert text.index("lost_or_stolen_card") < text.index("Message: Where is my card?")
    with pytest.raises(ValueError):
        prompts.prompt("x", "zero-shot")


def test_completion_starts_with_a_space():
    assert prompts.completion("card_arrival") == " card_arrival"


def test_grammar_allows_exactly_the_labels():
    grammar = prompts.grammar(LABELS)
    assert grammar.startswith('root ::= " "? (')
    for label in LABELS:
        assert f'"{label}"' in grammar
    with pytest.raises(ValueError):
        prompts.grammar(['bad"label'])


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (" card_arrival", "card_arrival"),
        ("card_arrival\nMessage: next", "card_arrival"),
        (" Refund_not_showing_up", "Refund_not_showing_up"),
        (" refund_not_showing_up", None),  # labels are case-sensitive
        (" card", None),
        ("", None),
    ],
)
def test_parse(output, expected):
    assert prompts.parse(output, LABELS) == expected
