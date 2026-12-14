import pytest

from app.utils.language import LanguageNormalization, normalize_language_hint, to_engine_language


COHERE_LANGUAGES = (
    "ar", "de", "el", "en", "es", "fr", "it",
    "ja", "ko", "nl", "pl", "pt", "vi", "zh",
)


@pytest.mark.parametrize("code", COHERE_LANGUAGES)
def test_cohere_language_hints_use_supported_iso_codes(code):
    assert to_engine_language(code, provider="cohere") == code


@pytest.mark.parametrize("hint,expected", [
    ("en-US", "en"),
    ("zh_CN", "zh"),
    ("PT-br", "pt"),
])
def test_cohere_language_hints_accept_regional_subtags(hint, expected):
    assert to_engine_language(hint, provider="cohere") == expected


@pytest.mark.parametrize("hint", ["ru", "English", "not-a-language"])
def test_unsupported_cohere_language_hints_use_auto_detection(hint):
    assert to_engine_language(hint, provider="cohere") is None


def test_normalization_result_distinguishes_fallback_from_missing_hint():
    assert normalize_language_hint("ru", provider="cohere") == LanguageNormalization(
        effective_hint=None, fallback=True)
    assert normalize_language_hint("en-US", provider="cohere") == LanguageNormalization(
        effective_hint="en", fallback=False)
    assert normalize_language_hint(None, provider="cohere") == LanguageNormalization(
        effective_hint=None, fallback=False)


def test_qwen_language_normalization_is_unchanged():
    assert to_engine_language("zh-CN") == "Chinese"
    assert to_engine_language("English") == "English"
    assert to_engine_language("ru", provider="qwen") == "Russian"
    assert normalize_language_hint("not-a-language", provider="qwen") == LanguageNormalization(
        effective_hint=None, fallback=False)
