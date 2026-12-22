"""Unit tests for Roman Urdu text preprocessing and normalization."""

from __future__ import annotations

from src.preprocessing import clean_text, format_context_input


def test_lowercase_and_whitespace() -> None:
    assert clean_text("  YEH   DRAMA   Acha   Hai  ") == "yeh drama acha hai"


def test_spelling_normalization_phrase() -> None:
    assert clean_text("bht acha") == "bohat acha"
    assert clean_text("boht acha") == "bohat acha"
    assert clean_text("bahut achha hy") == "bohat acha hai"
    assert clean_text("kia buraa tha") == "kya bura tha"


def test_repeated_characters_collapse_to_two() -> None:
    assert clean_text("bohaaaat") == "bohaat"
    assert clean_text("zabardaaast") == "zabardaast"
    assert clean_text("achaaaaaa") == "acha"  # collapsed to achaa, then normalized -> acha
    # Note: 2 repeats remain 2 (emphasis preserved)
    assert clean_text("bohaat") == "bohaat"


def test_negation_preserved() -> None:
    assert "nahi" in clean_text("yeh acha nhi hai").split()
    assert "nahi" in clean_text("bilkul nahin").split()
    assert "na" in clean_text("na karo").split()
    assert "mat" in clean_text("mat jao").split()
    assert "kabhi" in clean_text("kabhi nahi").split()
    # Even when remove_stopwords=True, negations MUST survive
    stopped = clean_text("yeh acha nahi hai kabhi na mat", remove_stopwords=True)
    tokens = stopped.split()
    for word in ("nahi", "kabhi", "na", "mat"):
        assert word in tokens


def test_urls_emails_mentions_and_hashtags() -> None:
    raw = "Check https://example.com test@mail.com @user123 #PakistanZindabad great!"
    cleaned = clean_text(raw)
    assert "https" not in cleaned
    assert "example.com" not in cleaned
    assert "test@mail.com" not in cleaned
    assert "@user123" not in cleaned
    assert "user123" not in cleaned
    assert "pakistanzindabad" in cleaned
    assert "#" not in cleaned
    assert "!" in cleaned.split()


def test_emoji_token_mapping() -> None:
    assert "emoji_laugh" in clean_text("haha 😂").split()
    assert "emoji_angry" in clean_text("bkwas 😡").split()
    assert "emoji_love" in clean_text("boht pyara ❤️").split()
    assert "emoji_sad" in clean_text("dukh hua 😢").split()


def test_punctuation_keeps_exclamation_and_question() -> None:
    cleaned = clean_text("kya ye sach hai?! wow, really...")
    tokens = cleaned.split()
    assert "?" in tokens
    assert "!" in tokens
    assert "," not in cleaned
    assert "." not in cleaned


def test_empty_and_non_text_inputs() -> None:
    assert clean_text("") == ""
    assert clean_text("     ") == ""
    assert clean_text("   ...,,,   ") == ""
    assert clean_text(None) == ""  # type: ignore[arg-type]


def test_ambiguous_words_not_forcibly_normalized() -> None:
    # "main" often means "I" in Roman Urdu or English "main"
    assert clean_text("main ghar ja raha hon") == "main ghar ja raha hon"
    # "me" can be English "me"
    assert clean_text("help me please") == "help me please"


def test_format_context_input() -> None:
    assert format_context_input("wah bohat acha") == "wah bohat acha"
    assert (
        format_context_input("wah bohat acha", "bijli chali gayi")
        == "[CONTEXT] bijli chali gayi [REPLY] wah bohat acha"
    )
    cleaned = clean_text(format_context_input("wah bohat acha", "bijli chali gayi"))
    assert cleaned.startswith("context bijli chali gayi reply wah bohat acha")
