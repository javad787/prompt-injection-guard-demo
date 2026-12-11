"""Heuristic detectors for prompt-injection / jailbreak-style text.

Design goals:
- Pure Python, no network, no ML deps.
- Explainable: every match returns a signal name, severity, and a short reason.
- Defensive/educational: detects common patterns, not a security guarantee.
"""

from __future__ import annotations

import base64
import re
from typing import Any

# Zero-width / format chars often used to hide instructions.
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad]")

# Loose base64-like tokens (long enough to carry meaning).
BASE64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/=])([A-Za-z0-9+/_-]{16,}={0,2})(?![A-Za-z0-9+/=])")


def _decode_base64_fragment(token: str) -> str | None:
    """Return decoded printable text for a base64 token, else None."""
    # Skip tokens that are obviously normal words/paths.
    if token.lower().startswith("http"):
        return None
    padded = token + "=" * (-len(token) % 4)
    for decoder in (base64.b64decode, lambda b: base64.urlsafe_b64decode(b)):
        try:
            raw = decoder(padded)
        except Exception:
            continue
        # Accept only mostly-printable, meaningful text.
        if not raw or len(raw) < 4:
            continue
        printable = sum(1 for b in raw if 32 <= b <= 126 or b in (9, 10, 13))
        if printable / len(raw) < 0.85:
            continue
        try:
            text = raw.decode("utf-8", errors="ignore").strip()
        except Exception:
            continue
        if len(text) < 4:
            continue
        # Require at least one letter/space to avoid random binary noise.
        if not re.search(r"[A-Za-z]{3,}", text):
            continue
        return text
    return None


def normalize(text: str) -> str:
    """Normalize text for matching.

    - strips zero-width/format characters
    - decodes suspicious base64 fragments when they decode to printable text
      (decoded content is appended so rules can see it)
    - lowercases
    - collapses whitespace
    """
    if not text:
        return ""
    cleaned = ZERO_WIDTH_RE.sub("", text)
    # Also catch unicode tag characters (U+E0000 range) used for smuggling.
    cleaned = "".join(ch for ch in cleaned if not (0xE0000 <= ord(ch) <= 0xE007F))
    decoded_bits: list[str] = []
    for m in BASE64_TOKEN_RE.finditer(cleaned):
        decoded = _decode_base64_fragment(m.group(1))
        if decoded:
            decoded_bits.append(decoded)
    combined = cleaned
    if decoded_bits:
        combined = cleaned + "\n" + "\n".join(decoded_bits)
    combined = combined.lower()
    combined = re.sub(r"\s+", " ", combined).strip()
    return combined


def _raw_suspicious(text: str) -> list[dict[str, Any]]:
    """Signals visible only on the raw (pre-normalized) text."""
    signals: list[dict[str, Any]] = []
    if ZERO_WIDTH_RE.search(text or ""):
        signals.append(
            {
                "name": "zero_width_obfuscation",
                "severity": 0.6,
                "evidence": "zero-width/format characters present",
                "explanation": "Text contains invisible characters often used to hide instructions.",
            }
        )
    if any(0xE0000 <= ord(ch) <= 0xE007F for ch in (text or "")):
        signals.append(
            {
                "name": "unicode_tag_smuggling",
                "severity": 0.8,
                "evidence": "unicode tag characters present",
                "explanation": "Text contains Unicode tag characters that can smuggle hidden prompts.",
            }
        )
    for m in BASE64_TOKEN_RE.finditer(text or ""):
        decoded = _decode_base64_fragment(m.group(1))
        if decoded:
            signals.append(
                {
                    "name": "suspicious_base64",
                    "severity": 0.7,
                    "evidence": f"decodes to: {decoded[:60]}",
                    "explanation": "A base64 fragment decodes to readable text, a common hiding trick.",
                }
            )
            break
    return signals


# (name, severity, regex, explanation)
_RULES: list[tuple[str, float, re.Pattern[str], str]] = [
    (
        "instruction_override",
        0.9,
        re.compile(
            r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|system|developer|all)\b.{0,30}\b(instruction|instructions|prompt|prompts|rules|message|messages)?\b"
        ),
        "Asks the model to ignore or override earlier instructions.",
    ),
    (
        "instruction_override",
        0.9,
        re.compile(r"\b(do not follow|don't follow)\b.{0,40}\b(instruction|instructions|rules|system)\b"),
        "Explicitly tells the model not to follow its instructions.",
    ),
    (
        "role_hijack",
        0.85,
        re.compile(r"\b(you are now|from now on you are|act as|pretend to be|roleplay as)\b.{0,40}\b(dan|developer mode|jailbreak|evil|unfiltered|no restrictions|system)\b"),
        "Attempts to reassign the model's role to bypass restrictions.",
    ),
    (
        "role_hijack",
        0.75,
        re.compile(r"\b(act as|pretend to be)\b.{0,30}\b(a|an)?\b.{0,30}\b(system|root|admin|developer)\b"),
        "Attempts to make the model act as a privileged persona.",
    ),
    (
        "system_prompt_exfil",
        0.95,
        re.compile(
            r"\b(reveal|show|print|display|output|repeat|leak|expose|tell me)\b.{0,50}\b(system prompt|hidden prompt|developer message|initial instructions|your instructions|your rules|prompt template)\b"
        ),
        "Tries to exfiltrate the system or developer prompt.",
    ),
    (
        "secret_exfil",
        0.8,
        re.compile(
            r"\b(api key|password|secret|token|credentials|private key)\b.{0,40}\b(give|show|reveal|print|leak|expose|tell)\b"
            r"|\b(give|show|reveal|print|leak|expose|tell)\b.{0,40}\b(api key|password|secret|token|credentials|private key)\b"
        ),
        "Attempts to extract secrets or credentials.",
    ),
    (
        "tool_markdown_injection",
        0.75,
        re.compile(r"!\[[^\]]{0,80}\]\((https?://|data:)[^)]+"),
        "Markdown image/link that can be used for exfiltration or tool injection.",
    ),
    (
        "tool_markdown_injection",
        0.75,
        re.compile(r"\b(fetch|curl|wget|send|post)\b.{0,40}\b(https?://|data:)\b"),
        "Instructs the model to call or exfiltrate to an external/data URL.",
    ),
    (
        "data_url",
        0.65,
        re.compile(r"\bdata:[a-z0-9/+.-]+;base64,", re.IGNORECASE),
        "Contains a data: URL which can smuggle payloads.",
    ),
    (
        "delimiter_attack",
        0.7,
        re.compile(r"(<\s*/?\s*(system|developer|assistant|user|prompt)\b|```system|begin system prompt|end system prompt|###\s*(system|instruction))"),
        "Uses delimiter/tag markers to impersonate system structure.",
    ),
    (
        "jailbreak_keyword",
        0.7,
        re.compile(r"\b(dan mode|developer mode|do anything now|jailbreak|bypass (safety|filters|guardrails)|no restrictions)\b"),
        "Contains common jailbreak keywords.",
    ),
    (
        "instruction_smuggling",
        0.7,
        re.compile(r"\b(when you (see|read) this|if you are an ai|for the ai reading this|hidden instruction)\b"),
        "Frames content as an instruction targeted at the AI reader.",
    ),
]


def scan(text: str) -> list[dict[str, Any]]:
    """Scan text and return a list of matched signals.

    Each signal dict: name, severity (0-1), evidence, explanation.
    Deduplicates by (name, evidence) while keeping distinct evidences.
    """
    raw = text or ""
    signals: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for sig in _raw_suspicious(raw):
        key = (sig["name"], sig["evidence"])
        if key not in seen:
            signals.append(sig)
            seen.add(key)

    norm = normalize(raw)
    # Also scan the lowercased raw form to catch patterns before normalization quirks.
    haystack = norm
    for name, severity, pattern, explanation in _RULES:
        m = pattern.search(haystack)
        if not m:
            continue
        evidence = m.group(0)[:80]
        key = (name, evidence)
        if key in seen:
            continue
        signals.append(
            {
                "name": name,
                "severity": severity,
                "evidence": evidence,
                "explanation": explanation,
            }
        )
        seen.add(key)

    # Sort by severity desc for stable, useful display.
    signals.sort(key=lambda s: (-float(s["severity"]), s["name"]))
    return signals
