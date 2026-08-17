from __future__ import annotations
import re
import unicodedata

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
MENTION_RE = re.compile(r"@[\w\-\u4e00-\u9fff]+")
HASHTAG_RE = re.compile(r"#[^#\s]+#|#[\w\-\u4e00-\u9fff]+")
RESERVED_RE = re.compile(r"^(?:转发微博|网页链接)$")


def jieba_tokens(text: str) -> list[str]:
    import jieba
    return [t.strip() for t in jieba.lcut(text) if t.strip()]


def token_set_jaccard(a: str, b: str) -> float:
    sa, sb = set(jieba_tokens(a)), set(jieba_tokens(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def is_punctuation(token: str) -> bool:
    return bool(token) and all(unicodedata.category(ch).startswith("P") for ch in token)


def is_numeric(token: str) -> bool:
    return bool(token) and all(ch.isdigit() or unicodedata.category(ch).startswith("N") for ch in token)


def is_structural_token(token: str) -> bool:
    return bool(URL_RE.fullmatch(token) or MENTION_RE.fullmatch(token) or HASHTAG_RE.fullmatch(token) or RESERVED_RE.fullmatch(token))


def contains_only_url_or_emoji(text: str) -> bool:
    stripped = URL_RE.sub("", text).strip()
    if not stripped:
        return True
    try:
        import emoji
        stripped = emoji.replace_emoji(stripped, replace="").strip()
    except Exception:
        pass
    return not stripped
