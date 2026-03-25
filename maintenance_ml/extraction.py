from __future__ import annotations

import re
from typing import Iterable, List, Optional, Tuple


RUPEE_PATTERN = re.compile(
    r"(?:rs\.?|inr|rupees?)\s*[:.]?\s*([0-9][0-9,]*(?:\.\d+)?)",
    flags=re.IGNORECASE,
)
MONTHLY_HINT_PATTERN = re.compile(
    r"\b(per month|monthly|p\.m\.|pm|each month)\b",
    flags=re.IGNORECASE,
)
LUMP_SUM_HINT_PATTERN = re.compile(
    r"\b(lump sum|one[- ]time|permanent alimony|final settlement)\b",
    flags=re.IGNORECASE,
)


def normalize_money(value: str) -> Optional[float]:
    try:
        return float(value.replace(",", "").strip())
    except ValueError:
        return None


def sentence_split(text: str) -> List[str]:
    return [
        chunk.strip()
        for chunk in re.split(r"(?<=[.!?])\s+", text.strip())
        if chunk.strip()
    ]


def extract_rupee_mentions(text: str) -> List[Tuple[float, str]]:
    mentions: List[Tuple[float, str]] = []
    for match in RUPEE_PATTERN.finditer(text):
        amount = normalize_money(match.group(1))
        if amount is None:
            continue
        start = max(0, match.start() - 120)
        end = min(len(text), match.end() + 120)
        excerpt = text[start:end].strip()
        mentions.append((amount, excerpt))
    return mentions


def detect_monthly_and_lump_sum_amounts(
    text: str,
) -> Tuple[Optional[float], Optional[float], Optional[str]]:
    monthly_amount: Optional[float] = None
    lump_sum_amount: Optional[float] = None
    amount_excerpt: Optional[str] = None
    monthly_candidates: List[Tuple[float, str, int]] = []
    lump_sum_candidates: List[Tuple[float, str, int]] = []

    for amount, sentence in extract_rupee_mentions(text):
        monthly_hint = bool(MONTHLY_HINT_PATTERN.search(sentence))
        lump_sum_hint = bool(LUMP_SUM_HINT_PATTERN.search(sentence))
        maintenance_context = int(
            any(
                term in sentence.lower()
                for term in [
                    "maintenance",
                    "alimony",
                    "directed to pay",
                    "shall pay",
                    "awarded",
                ]
            )
        )

        if monthly_hint:
            monthly_candidates.append((amount, sentence, maintenance_context))
        if lump_sum_hint:
            lump_sum_candidates.append((amount, sentence, maintenance_context))

    if monthly_candidates:
        monthly_candidates.sort(key=lambda item: (item[2], text.rfind(str(int(item[0])))))
        monthly_amount, amount_excerpt, _ = monthly_candidates[-1]
    if lump_sum_candidates:
        lump_sum_candidates.sort(key=lambda item: (item[2], text.rfind(str(int(item[0])))))
        lump_sum_amount, amount_excerpt, _ = lump_sum_candidates[-1]

    return monthly_amount, lump_sum_amount, amount_excerpt


def detect_law_basis(text: str) -> Optional[str]:
    lowered = text.lower()
    matches: List[str] = []
    if "section 125 crpc" in lowered or "125 crpc" in lowered:
        matches.append("Section 125 CrPC")
    if "hindu marriage act section 24" in lowered or "section 24 of the hindu marriage act" in lowered:
        matches.append("HMA 24")
    if "hindu marriage act section 25" in lowered or "section 25 of the hindu marriage act" in lowered:
        matches.append("HMA 25")
    if "domestic violence act" in lowered or "protection of women from domestic violence act" in lowered:
        matches.append("DV Act")
    if not matches:
        return None
    return matches[0] if len(matches) == 1 else "mixed"


def detect_order_stage(text: str) -> Optional[str]:
    lowered = text.lower()
    if "interim maintenance" in lowered or "interim application" in lowered:
        return "interim"
    if "final maintenance" in lowered or "permanent alimony" in lowered or "final order" in lowered:
        return "final"
    return None


def detect_recipient_type(text: str) -> Optional[str]:
    lowered = text.lower()
    wife_terms = any(term in lowered for term in ["wife", "spouse", "petitioner wife"])
    child_terms = any(term in lowered for term in ["child", "children", "minor daughter", "minor son"])
    if wife_terms and child_terms:
        return "wife_and_child"
    if wife_terms:
        return "wife"
    if child_terms:
        return "child"
    return "other" if "maintenance" in lowered else None


def detect_maintenance_granted(text: str) -> Optional[int]:
    lowered = text.lower()
    positive_phrases = [
        "maintenance is granted",
        "maintenance awarded",
        "directed to pay",
        "shall pay maintenance",
        "application is allowed",
    ]
    negative_phrases = [
        "maintenance is rejected",
        "application is dismissed",
        "not entitled to maintenance",
        "maintenance denied",
    ]
    if any(phrase in lowered for phrase in positive_phrases):
        return 1
    if any(phrase in lowered for phrase in negative_phrases):
        return 0
    return None


def flag_from_keywords(text: str, keywords: Iterable[str]) -> int:
    lowered = text.lower()
    return int(any(keyword in lowered for keyword in keywords))


def extract_numeric_feature(
    text: str,
    label_keywords: Iterable[str],
    context_window: int = 80,
) -> Optional[float]:
    lowered = text.lower()
    for keyword in label_keywords:
        index = lowered.find(keyword.lower())
        if index == -1:
            continue
        window = text[max(0, index - context_window): index + context_window]
        amounts = extract_rupee_mentions(window)
        if amounts:
            return amounts[0][0]
    return None


def extract_count_feature(text: str, label_keywords: Iterable[str]) -> Optional[int]:
    lowered = text.lower()
    for keyword in label_keywords:
        pattern = re.compile(rf"(\d+)\s+{re.escape(keyword)}", flags=re.IGNORECASE)
        match = pattern.search(text)
        if match:
            return int(match.group(1))
        if keyword.lower() in lowered:
            spelled = re.search(r"\b(one|two|three|four|five|six)\s+" + re.escape(keyword), lowered)
            if spelled:
                mapping = {
                    "one": 1,
                    "two": 2,
                    "three": 3,
                    "four": 4,
                    "five": 5,
                    "six": 6,
                }
                return mapping[spelled.group(1)]
    return None


def extract_year_feature(text: str, keywords: Iterable[str]) -> Optional[float]:
    for keyword in keywords:
        pattern = re.compile(
            rf"(\d+(?:\.\d+)?)\s+years?\s+[^.]*{re.escape(keyword)}|{re.escape(keyword)}[^.]*(\d+(?:\.\d+)?)\s+years?",
            flags=re.IGNORECASE,
        )
        match = pattern.search(text)
        if match:
            value = match.group(1) or match.group(2)
            return float(value)
    return None


def extract_reasoning_excerpt(text: str) -> str:
    candidate_sentences = []
    for sentence in sentence_split(text):
        lowered = sentence.lower()
        if any(
            phrase in lowered
            for phrase in [
                "considering",
                "having regard to",
                "income",
                "standard of living",
                "domestic violence",
                "child",
                "liability",
                "earning",
            ]
        ):
            candidate_sentences.append(sentence)
    return " ".join(candidate_sentences[:5]) or text[:500]
