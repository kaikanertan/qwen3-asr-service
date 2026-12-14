"""语言码归一（中立工具层，api 兼容层与 runtime 原生端点共用）。

放在 app/utils 而非 api/compat，避免 app/runtime 反向依赖 app/api：原生实时/离线
端点同样需要把上游 language 归一成引擎规范名，否则非法 hint 会击穿到引擎抛
`Unsupported language: ...`（引擎内部 validate_language 会把 zh 归成 Zh 再校验，必挂）。
"""
from __future__ import annotations

from dataclasses import dataclass

# 上游 ISO-639-1 → Qwen3-ASR 规范名
_ISO_TO_QWEN = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ar": "Arabic",
    "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese",
    "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian",
    "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish",
    "hi": "Hindi", "ms": "Malay", "nl": "Dutch", "sv": "Swedish",
    "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "fil": "Filipino", "tl": "Filipino", "fa": "Persian", "el": "Greek",
    "ro": "Romanian", "hu": "Hungarian", "mk": "Macedonian",
}
_QWEN_CANONICAL = {v.lower(): v for v in _ISO_TO_QWEN.values()}
COHERE_LANGUAGES = frozenset({
    "ar", "de", "el", "en", "es", "fr", "it",
    "ja", "ko", "nl", "pl", "pt", "vi", "zh",
})


@dataclass(frozen=True)
class LanguageNormalization:
    """归一后的有效语言提示，以及是否因 Cohere 不支持而降级。"""

    effective_hint: str | None
    fallback: bool


def normalize_language_hint(
        code: str | None, provider: str = "qwen") -> LanguageNormalization:
    """归一语言提示，并显式标记 Cohere 的不支持提示降级。"""
    effective_hint = None
    if code is not None:
        s = str(code).strip()
        if s:
            key = s.lower()
            primary = key.replace("_", "-").split("-", 1)[0]
            if provider == "cohere":
                effective_hint = primary if primary in COHERE_LANGUAGES else None
            elif key in _QWEN_CANONICAL:               # 已是规范名（Chinese/english…）
                effective_hint = _QWEN_CANONICAL[key]
            elif key in _ISO_TO_QWEN:                  # 纯 ISO 码（zh/en…）
                effective_hint = _ISO_TO_QWEN[key]
            else:
                effective_hint = _ISO_TO_QWEN.get(primary)
    return LanguageNormalization(
        effective_hint=effective_hint,
        fallback=provider == "cohere" and bool(code) and effective_hint is None,
    )


def to_engine_language(code: str | None, provider: str = "qwen") -> str | None:
    """按 ASR 提供方归一语言提示；空值或不受支持的提示返回 None（自动检测）。

    Qwen 保持既有规范名契约；Cohere 仅接受其 14 个 ISO 语言码，地区子标签
    统一归一到主语言码。None 不表示检测出的语言，只是未提供有效语言提示。
    """
    return normalize_language_hint(code, provider=provider).effective_hint
