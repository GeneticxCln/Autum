"""Logging with sensitive-data filtering (WP3 / plan §5.3).

Ensures passwords, API keys, bearer tokens, private key blocks, and large
base64 payloads (such as encoded audio) are never written to logs.
"""

from __future__ import annotations

from collections.abc import Mapping
import logging
import re
import sys
from typing import Any

_SECRET_KEY = (
    r"[A-Za-z0-9_-]*(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token|"
    r"refresh[_-]?token|auth[_-]?token|private[_-]?key)"
)
_SECRET_FIELD_KEY_RE = re.compile(rf"(?i)^(?:{_SECRET_KEY}|authorization)$")

_LOG_LEVELS: dict[str, int] = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
    "NOTSET": logging.NOTSET,
}

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Private key blocks
    (
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
        "[REDACTED_PRIVATE_KEY]",
    ),
    # URL credentials: https://user:pass@host, postgres://admin:secret@db/app (exclude ?/# query/fragment)
    (
        re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://[^/\s?#:@]+:)([^/\s?#@]+)(@)"),
        r"\1[REDACTED]\3",
    ),
    # JSON / dict Authorization headers (double-quoted, single-quoted, JSON-escaped)
    (
        re.compile(r'(?i)(\\"authorization\\"\s*:\s*\\"(?:bearer|basic|token)\s+)([^"\\]+)(\\")'),
        r"\1[REDACTED]\3",
    ),
    (
        re.compile(r'(?i)(["\']authorization["\']\s*:\s*"(?:bearer|basic|token)\s+)([^"\\]+)(")'),
        r"\1[REDACTED]\3",
    ),
    (
        re.compile(r"(?i)([\"']authorization[\"']\s*:\s*'(?:bearer|basic|token)\s+)([^'\\]+)(')"),
        r"\1[REDACTED]\3",
    ),
    # Authorization / Bearer tokens (JSON-escaped quoted, quoted, and unquoted)
    (
        re.compile(r'(?i)(authorization\s*[:=]\s*(?:bearer|basic|token)\s+\\")[^"\\]+(\\")'),
        r"\1[REDACTED]\2",
    ),
    (
        re.compile(r'(?i)(authorization\s*[:=]\s*(?:bearer|basic|token)\s+")[^"]+(")'),
        r"\1[REDACTED]\2",
    ),
    (
        re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer|basic|token)\s+')[^']+(')"),
        r"\1[REDACTED]\2",
    ),
    (
        re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer|basic|token)\s+)[^\s,;\"'\\}{]+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r'(?i)\b(bearer\s+\\")[^"\\]+(\\")'),
        r"\1[REDACTED]\2",
    ),
    (
        re.compile(r'(?i)\b(bearer\s+")[^"]+(")'),
        r"\1[REDACTED]\2",
    ),
    (
        re.compile(r"(?i)\b(bearer\s+')[A-Za-z0-9._\-~+/= ]+(')"),
        r"\1[REDACTED]\2",
    ),
    (
        re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-~+/]+=*"),
        r"\1[REDACTED]",
    ),
    # JWTs (header.payload.signature)
    (
        re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"),
        "[REDACTED_TOKEN]",
    ),
    # Common key prefixes (OpenAI, Anthropic, GitHub classic & fine-grained PAT, AWS, Google, Slack)
    (
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_\-]{12,}|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{16,}|"
            r"AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{20,}|xox[baprs]-[A-Za-z0-9\-]{10,})\b"
        ),
        "[REDACTED_KEY]",
    ),
    # JSON / Python dict key-value secrets: {"password": "supersecret"}, {'password': 'abc'}
    (
        re.compile(rf'(?i)(["\']{_SECRET_KEY}["\']\s*:\s*")([^"\\]*(?:\\.[^"\\]*)*)(")'),
        r"\1[REDACTED]\3",
    ),
    (
        re.compile(rf"(?i)([\"']{_SECRET_KEY}[\"']\s*:\s*')([^'\\]*(?:\\.[^'\\]*)*)(')"),
        r"\1[REDACTED]\3",
    ),
    # JSON-escaped quoted assignments inside JSON strings: password=\"supersecret\"
    (
        re.compile(rf'(?i)(\b{_SECRET_KEY}\b\s*[:=]\s*\\")([^"\\]+)(\\")'),
        r"\1[REDACTED]\3",
    ),
    # Double-quoted assignments: password="my secret phrase"
    (
        re.compile(rf'(?i)(\b{_SECRET_KEY}\b\s*[:=]\s*")([^"]+)(")'),
        r"\1[REDACTED]\3",
    ),
    # Single-quoted assignments: password='my secret phrase'
    (
        re.compile(rf"(?i)(\b{_SECRET_KEY}\b\s*[:=]\s*')([^']+)(')"),
        r"\1[REDACTED]\3",
    ),
    # Unquoted key-value assignments: password=secret123
    (
        re.compile(rf"(?i)(\b{_SECRET_KEY}\b\s*[:=]\s*)([^'\"\\\s,;}}{{]+)"),
        r"\1[REDACTED]",
    ),
    # Long base64 blobs (e.g. raw input_audio WAV payloads)
    (
        re.compile(r"[A-Za-z0-9+/]{128,}={0,2}"),
        "[REDACTED_BLOB]",
    ),
)


def redact_sensitive(text: str) -> str:
    """Return text with known secret patterns and large base64 blobs masked."""
    out = text
    for pattern, replacement in _PATTERNS:
        out = pattern.sub(replacement, out)
    return out


def redact_data(value: Any, *, _redact_leaves: bool = False) -> Any:
    """Recursively redact sensitive fields and string values inside Python data structures.

    Unlike regex-redacting serialized JSON text, this preserves JSON structure
    even when string values contain quotes, colons, or words like 'password:'.
    """
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            safe_key = redact_sensitive(key_str)
            is_secret_key = _redact_leaves or bool(_SECRET_FIELD_KEY_RE.fullmatch(key_str))
            if is_secret_key:
                if isinstance(v, (Mapping, list, tuple)):
                    out[safe_key] = redact_data(v, _redact_leaves=True)
                elif v is None or v == "":
                    out[safe_key] = v
                else:
                    out[safe_key] = "[REDACTED]"
            else:
                out[safe_key] = redact_data(v, _redact_leaves=False)
        return out
    if isinstance(value, (list, tuple)):
        return [redact_data(item, _redact_leaves=_redact_leaves) for item in value]
    if _redact_leaves:
        if value is None or value == "":
            return value
        return "[REDACTED]"
    if isinstance(value, str):
        return redact_sensitive(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return redact_sensitive(str(value))


class SensitiveDataFilter(logging.Filter):
    """Redacts sensitive values from every LogRecord message, args, and traceback."""

    _exc_formatter = logging.Formatter()

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = redact_sensitive(rendered)
        record.args = ()
        if record.exc_info and not record.exc_text:
            record.exc_text = self._exc_formatter.formatException(record.exc_info)
            record.exc_info = None
        if record.exc_text:
            record.exc_text = redact_sensitive(record.exc_text)
        if record.stack_info:
            record.stack_info = redact_sensitive(record.stack_info)
        return True


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Attach a filtered stderr handler to the `autum` logger hierarchy."""
    logger = logging.getLogger("autum")
    resolved = _LOG_LEVELS.get(level.upper(), logging.INFO) if isinstance(level, str) else logging.INFO
    logger.setLevel(resolved)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("autum: %(message)s"))
        handler.addFilter(SensitiveDataFilter())
        logger.addHandler(handler)
    else:
        for handler in logger.handlers:
            if not any(isinstance(f, SensitiveDataFilter) for f in handler.filters):
                handler.addFilter(SensitiveDataFilter())
    return logger
