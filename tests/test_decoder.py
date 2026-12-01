from src.decoder import argmax, is_number_complete, is_number_prefix, legal_token_ids, mask_logits

FAKE_VOCAB = {
    0: "2",
    1: "3",
    2: "23",
    3: ".",
    4: "-",
    5: "hello",
    6: '"',
    7: ",",
}


def test_number_prefix_accepts_partial_numbers() -> None:
    assert is_number_prefix("") is True
    assert is_number_prefix("2") is True
    assert is_number_prefix("2.") is True
    assert is_number_prefix("2.5") is True


def test_number_prefix_rejects_garbage() -> None:
    assert is_number_prefix("2.5.") is False
    assert is_number_prefix("hello") is False


def test_number_complete_requires_digits_after_the_dot() -> None:
    assert is_number_complete("2") is True
    assert is_number_complete("2.5") is True
    assert is_number_complete("2.") is False
    assert is_number_complete("-") is False


def test_legal_token_ids_rejects_non_numeric_tokens() -> None:
    legal = legal_token_ids(FAKE_VOCAB, "", is_number_prefix)
    legal_strings = {FAKE_VOCAB[i] for i in legal}
    assert "hello" not in legal_strings
    assert '"' not in legal_strings
    assert "2" in legal_strings


def test_masking_overrides_a_confident_but_illegal_model_choice() -> None:
    fake_logits = [1.0, 0.5, 0.2, 0.1, 0.05, 99.0, 0.01, 0.01]
    legal = legal_token_ids(FAKE_VOCAB, "", is_number_prefix)
    masked = mask_logits(fake_logits, legal)
    chosen = FAKE_VOCAB[argmax(masked)]
    assert chosen != "hello"
    assert chosen in ("2", "23", "-", "3")


def test_leading_zero() -> None:
    assert is_number_prefix("01") is False
    assert is_number_complete("01") is False
