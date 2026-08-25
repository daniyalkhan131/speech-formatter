"""Gemma correction stage, driven by a stub model. No weights loaded."""

from __future__ import annotations

import pytest

from speech_formatter.config import load_pipeline_config
from speech_formatter.correction import GemmaCorrector, tidy_output


class StubReply:
    """Stands in for gemma_infer.GenerationResult."""

    def __init__(self, text: str):
        self.text = text


class StubTextModel:
    """Stands in for gemma_infer.TextInference; records what it was asked."""

    def __init__(self, reply: str):
        self.reply = reply
        self.calls: list[dict] = []

    def ask(self, prompt, *, system=None, **kwargs):
        self.calls.append({"prompt": prompt, "system": system, **kwargs})
        return StubReply(self.reply)


def _corrector(reply: str) -> tuple[GemmaCorrector, StubTextModel]:
    corrector = GemmaCorrector(load_pipeline_config().correction)
    stub = StubTextModel(reply)
    corrector._text = stub  # bypass the lazy loader; no Gemma weights needed
    return corrector, stub


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Hello there.", "Hello there."),
        ('  "Hello there."  ', "Hello there."),
        ("Here is the translation: Hello there.", "Hello there."),
        ("Here's the English translation: Hello there.", "Hello there."),
        ("Translation: Hello there.", "Hello there."),
        ("Corrected text - Hello there.", "Hello there."),
        ("Sure, here is the translation: Hello there.", "Hello there."),
        ("“Hello there.”", "Hello there."),
    ],
)
def test_tidy_output_strips_wrappers(raw, expected):
    assert tidy_output(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        'He said "hello" and left.',            # inner quotes are content
        "Translation is a difficult art.",      # not a preamble, just a sentence
        "Here we go again.",
    ],
)
def test_tidy_output_leaves_real_content_alone(raw):
    assert tidy_output(raw) == raw


def test_blank_input_never_reaches_the_model():
    corrector, stub = _corrector("should not be used")
    assert corrector.correct("") == ""
    assert corrector.correct("   \n ") == ""
    assert stub.calls == []


def test_correct_sends_the_configured_prompt_and_tidies_the_reply():
    corrector, stub = _corrector("Here is the translation: Peace be upon you.")

    assert corrector.correct("  as-salamu alaykum  ") == "Peace be upon you."

    call = stub.calls[0]
    assert "as-salamu alaykum" in call["prompt"]
    assert "Translate the following transcript into English" in call["prompt"]
    assert "translator" in call["system"]
    assert call["max_new_tokens"] == corrector.cfg.max_new_tokens


def test_empty_reply_comes_back_empty_so_the_pipeline_can_fall_back():
    corrector, _ = _corrector("   ")
    assert corrector.correct("hola") == ""
