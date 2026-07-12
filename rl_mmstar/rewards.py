import re
import string
from dataclasses import dataclass


ANSWER_RE = re.compile(
    r"(?:^|\b)(?:answer\s*(?:is|:)?\s*)?[\(\[]?\s*([ABCD])\s*[\)\].,:]?",
    re.IGNORECASE,
)


@dataclass
class RewardResult:
    reward: float
    pred: str | None
    correct: bool
    reason: str


def extract_choice(text: str) -> str | None:
    """Extract an A/B/C/D answer from model text."""
    if not text:
        return None

    text = text.strip()
    match = ANSWER_RE.search(text)
    if match:
        return match.group(1).upper()

    # Common compact generations: "A", "(B)", "C."
    stripped = text.upper().strip(" \n\t.。,:：()[]")
    if stripped in {"A", "B", "C", "D"}:
        return stripped

    return None


def multiple_choice_reward(
    text: str,
    answer: str,
    unparseable_reward: float = -0.25,
    length_penalty_after: int = 16,
    length_penalty: float = 0.02,
) -> RewardResult:
    """Rule-based reward for MMStar-style multiple-choice answers."""
    gold = answer.strip().upper()[0]
    pred = extract_choice(text)

    if pred is None:
        base = unparseable_reward
        correct = False
        reason = "unparseable"
    elif pred == gold:
        base = 1.0
        correct = True
        reason = "correct"
    else:
        base = 0.0
        correct = False
        reason = "wrong"

    # Encourage concise answer formats for multiple-choice RL.
    token_count = len(text.strip().split())
    if token_count > length_penalty_after:
        base -= length_penalty * (token_count - length_penalty_after)

    return RewardResult(reward=float(base), pred=pred, correct=correct, reason=reason)


def normalize_short_answer(text: str) -> str:
    text = text.lower().strip()
    text = text.splitlines()[0] if text else ""
    text = text.removeprefix("answer:")
    text = text.removeprefix("the answer is")
    text = text.strip()
    return text.strip(string.whitespace + string.punctuation)


def extract_number(text: str) -> float | None:
    match = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    if match is None:
        return None
    return float(match.group(0))


def short_answer_reward(
    text: str,
    answer: str,
    length_penalty_after: int = 16,
    length_penalty: float = 0.02,
) -> RewardResult:
    """Rule-based reward for short text or numeric VQA answers."""
    pred_norm = normalize_short_answer(text)
    gold_norm = normalize_short_answer(str(answer))

    pred_num = extract_number(pred_norm)
    gold_num = extract_number(gold_norm)

    if pred_num is not None and gold_num is not None:
        tolerance = max(1e-3, abs(gold_num) * 1e-3)
        correct = abs(pred_num - gold_num) <= tolerance
    elif gold_norm in {"yes", "no"}:
        correct = pred_norm.startswith(gold_norm)
    elif len(gold_norm.split()) == 1:
        correct = gold_norm == pred_norm or gold_norm in pred_norm.split()
    else:
        correct = pred_norm == gold_norm

    base = 1.0 if correct else 0.0
    token_count = len(text.strip().split())
    if token_count > length_penalty_after:
        base -= length_penalty * (token_count - length_penalty_after)

    return RewardResult(
        reward=float(base),
        pred=pred_norm or None,
        correct=correct,
        reason="correct" if correct else "wrong",
    )


def compute_reward(text: str, sample: dict, **kwargs) -> RewardResult:
    task_type = sample.get("task_type", "multi_choice")
    if task_type == "short_answer":
        return short_answer_reward(
            text,
            sample["answer"],
            kwargs.get("length_penalty_after", 16),
            kwargs.get("length_penalty", 0.02),
        )
    return multiple_choice_reward(
        text,
        sample["answer"],
        kwargs.get("unparseable_reward", -0.25),
        kwargs.get("length_penalty_after", 16),
        kwargs.get("length_penalty", 0.02),
    )
