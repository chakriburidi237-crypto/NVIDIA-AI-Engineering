"""NVIDIA AI Engineering - Module 02, Lesson 09: LLM Generation Parameters.

This beginner-friendly script teaches the key parameters used to control
Large Language Model (LLM) text generation:
  1. Temperature
  2. Top-K sampling
  3. Top-P (nucleus) sampling
  4. Max tokens
  5. Stop sequences
  6. Repetition penalty
  7. Context window budget
  8. Combined LLMGenerationConfig validation

IMPORTANT DISCLAIMER:
All examples and simulations in this lesson run completely offline using
Python's standard library. They do NOT call any live LLM or external API.
"""

from dataclasses import dataclass, FrozenInstanceError
import math
from math import fsum
import sys


# ============================================================
# Section 1: Reusable Validation Helpers
# ============================================================


def validate_finite_float(
    value: object,
    name: str,
    min_val: float | None = None,
    max_val: float | None = None,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
) -> float:
    """Validate that value is a finite int/float within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float (not bool or text).")
    try:
        num = float(value)
    except OverflowError as err:
        raise ValueError(f"{name} is too large to represent as a finite float.") from err
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite (NaN and infinity are not allowed).")

    if min_val is not None:
        if (min_inclusive and num < min_val) or (not min_inclusive and num <= min_val):
            op = ">=" if min_inclusive else ">"
            raise ValueError(f"{name} must be {op} {min_val}.")
    if max_val is not None:
        if (max_inclusive and num > max_val) or (not max_inclusive and num >= max_val):
            op = "<=" if max_inclusive else "<"
            raise ValueError(f"{name} must be {op} {max_val}.")
    return num


def validate_int(value: object, name: str, min_val: int = 0) -> int:
    """Validate that value is an integer >= min_val (rejecting bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool).")
    if value < min_val:
        raise ValueError(f"{name} must be >= {min_val}.")
    return value


def validate_logits(
    tokens: object,
    logits: object,
) -> tuple[list[str], list[float]]:
    """Validate non-empty matching token strings and finite numeric logits."""
    if not isinstance(tokens, (list, tuple)):
        raise TypeError("tokens must be a list or tuple of strings.")
    if len(tokens) == 0:
        raise ValueError("tokens cannot be empty.")

    clean_tokens: list[str] = []
    for idx, tok in enumerate(tokens):
        if not isinstance(tok, str):
            raise TypeError(f"tokens[{idx}] must be a string.")
        if not tok.strip():
            raise ValueError(f"tokens[{idx}] cannot be empty or blank.")
        clean_tokens.append(tok)

    if not isinstance(logits, (list, tuple)):
        raise TypeError("logits must be a list or tuple of numbers.")
    if len(logits) != len(clean_tokens):
        raise ValueError(
            f"tokens and logits lengths must match ({len(clean_tokens)} != {len(logits)})."
        )

    clean_logits = [
        validate_finite_float(val, f"logits[{idx}]")
        for idx, val in enumerate(logits)
    ]
    return clean_tokens, clean_logits


def validate_probabilities(
    tokens: object,
    probs: object,
) -> tuple[list[str], list[float]]:
    """Validate matching tokens and a normalized probability distribution."""
    clean_tokens, clean_probs = validate_logits(tokens, probs)
    for idx, p in enumerate(clean_probs):
        if p < 0.0 or p > 1.0:
            raise ValueError(f"probs[{idx}] must be between 0.0 and 1.0.")
    total = fsum(clean_probs)
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Probabilities must sum to ~1.0 (got {total:.6f}).")
    return clean_tokens, clean_probs


def validate_stop_sequences(stop_sequences: object) -> tuple[str, ...]:
    """Validate stop sequences as a list/tuple of non-empty strings."""
    if stop_sequences is None:
        return ()
    if not isinstance(stop_sequences, (list, tuple)):
        raise TypeError("stop_sequences must be a list or tuple of strings.")

    cleaned: list[str] = []
    for idx, seq in enumerate(stop_sequences):
        if not isinstance(seq, str):
            raise TypeError(f"stop_sequences[{idx}] must be a string.")
        if seq == "":
            raise ValueError(f"stop_sequences[{idx}] cannot be an empty string.")
        cleaned.append(seq)
    return tuple(cleaned)


def validate_float_sequence(values: object, name: str) -> list[float]:
    """Validate that values is a non-empty list or tuple of finite numbers."""
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of numbers.")
    if len(values) == 0:
        raise ValueError(f"{name} cannot be empty.")
    return [
        validate_finite_float(val, f"{name}[{idx}]")
        for idx, val in enumerate(values)
    ]


def normalize_probabilities(probs: object) -> list[float]:
    """Normalize non-negative finite weights (with >=1 positive) to sum to 1.0."""
    if not isinstance(probs, (list, tuple)):
        raise TypeError("probs must be a list or tuple of numbers.")
    if len(probs) == 0:
        raise ValueError("probs cannot be empty.")

    weights = [
        validate_finite_float(val, f"probs[{idx}]", min_val=0.0)
        for idx, val in enumerate(probs)
    ]
    if not any(w > 0.0 for w in weights):
        raise ValueError("probs must contain at least one positive weight (> 0).")

    try:
        total = fsum(weights)
    except OverflowError as err:
        raise ValueError("Weight summation overflowed to infinity.") from err

    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("Probability sum must be finite and greater than 0.")
    return [w / total for w in weights]


def softmax(logits: object) -> list[float]:
    """Compute numerically stable softmax probabilities from finite logits."""
    vals = validate_float_sequence(logits, "logits")
    max_val = max(vals)
    exps = [math.exp(val - max_val) for val in vals]
    return normalize_probabilities(exps)


# ============================================================
# Section 2: Introduction
# ============================================================


def explain_parameters_intro() -> None:
    """Print lesson overview and learning objectives."""
    print("--- Section 1: Introduction to LLM Generation Parameters ---")
    print("When an LLM generates text, API parameters control how tokens are")
    print("selected, how long the output can be, and when generation stops.")
    print("Note: All examples below are offline educational simulations.\n")


# ============================================================
# Section 3: Temperature
# ============================================================


def compute_temperature_probabilities(
    tokens: object,
    logits: object,
    temperature: object,
) -> list[float]:
    """Convert logits to probabilities using temperature (>= 0.0).

    - temperature == 0.0 : greedy/argmax distribution (1.0 on highest logit).
    - 0.0 < temperature < 1.0 : sharper distribution (more focused).
    - temperature > 1.0 : flatter distribution (more varied).
    """
    _, valid_logits = validate_logits(tokens, logits)
    temp = validate_finite_float(temperature, "temperature", min_val=0.0)

    if temp == 0.0:
        best_idx = max(range(len(valid_logits)), key=lambda idx: valid_logits[idx])
        return [1.0 if idx == best_idx else 0.0 for idx in range(len(valid_logits))]

    scaled: list[float] = []
    for val in valid_logits:
        try:
            scaled_val = val / temp
        except OverflowError as err:
            raise ValueError("Temperature scaling overflowed.") from err
        if not math.isfinite(scaled_val):
            raise ValueError("Temperature scaling overflowed to infinity.")
        scaled.append(scaled_val)
    return softmax(scaled)


def demonstrate_temperature() -> None:
    """Demonstrate low, medium, and high temperature on sample logits."""
    print("--- Section 2: Temperature ---")
    tokens = ["python", "java", "rust", "banana"]
    logits = [2.8, 1.5, 1.2, -0.5]

    for label, temp in (("Greedy (0.0)", 0.0), ("Low (0.3)", 0.3), ("Medium (1.0)", 1.0), ("High (1.8)", 1.8)):
        probs = compute_temperature_probabilities(tokens, logits, temp)
        print(f"  {label:<14} -> {dict(zip(tokens, [round(p, 3) for p in probs]))}")

    print(
        "Note: Even at temperature=0, real GPU models may still vary slightly across\n"
        "runs due to floating-point non-associativity, batching, or MoE routing.\n"
    )


# ============================================================
# Section 4: Top-K Sampling
# ============================================================


def top_k_filter(
    tokens: object,
    probs: object,
    k: object,
) -> tuple[list[str], list[float]]:
    """Restrict candidates to the K highest-probability tokens and normalize."""
    valid_tokens, valid_probs = validate_probabilities(tokens, probs)
    k_val = validate_int(k, "top_k", min_val=1)
    if k_val > len(valid_tokens):
        raise ValueError(
            f"top_k ({k_val}) cannot exceed vocabulary size ({len(valid_tokens)})."
        )

    ranked = sorted(range(len(valid_probs)), key=lambda i: (-valid_probs[i], i))[:k_val]
    kept_tokens = [valid_tokens[i] for i in ranked]
    kept_probs = [valid_probs[i] for i in ranked]
    return kept_tokens, normalize_probabilities(kept_probs)


def demonstrate_top_k() -> None:
    """Demonstrate Top-K filtering on sample token probabilities."""
    print("--- Section 3: Top-K Sampling ---")
    tokens = ["rag", "embeddings", "vectors", "pizza", "clouds"]
    probs = [0.45, 0.30, 0.15, 0.06, 0.04]
    kept_tokens, kept_probs = top_k_filter(tokens, probs, k=3)
    print(f"  Original (5): {dict(zip(tokens, probs))}")
    print(f"  Top-K (K=3):  {dict(zip(kept_tokens, [round(p, 3) for p in kept_probs]))}\n")


# ============================================================
# Section 5: Top-P (Nucleus) Sampling
# ============================================================


def top_p_filter(
    tokens: object,
    probs: object,
    p: object,
) -> tuple[list[str], list[float]]:
    """Keep the smallest sorted candidate set whose cumulative prob >= p in (0, 1]."""
    valid_tokens, valid_probs = validate_probabilities(tokens, probs)
    p_val = validate_finite_float(
        p, "top_p", min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=True
    )

    ranked = sorted(range(len(valid_probs)), key=lambda i: (-valid_probs[i], i))
    kept_tokens: list[str] = []
    kept_probs: list[float] = []
    for idx in ranked:
        if valid_probs[idx] == 0.0 and len(kept_tokens) > 0:
            break
        kept_tokens.append(valid_tokens[idx])
        kept_probs.append(valid_probs[idx])
        if fsum(kept_probs) >= p_val:
            break
    return kept_tokens, normalize_probabilities(kept_probs)


def demonstrate_top_p() -> None:
    """Demonstrate nucleus sampling with Top-P."""
    print("--- Section 4: Top-P (Nucleus) Sampling ---")
    tokens = ["token", "word", "phrase", "banana", "chair"]
    probs = [0.60, 0.25, 0.10, 0.03, 0.02]
    kept_tokens, kept_probs = top_p_filter(tokens, probs, p=0.80)
    print(f"  Original:     {dict(zip(tokens, probs))}")
    print(f"  Top-P (0.80): {dict(zip(kept_tokens, [round(p, 3) for p in kept_probs]))}\n")


# ============================================================
# Section 6: Max Tokens
# ============================================================


def apply_max_tokens(generated_tokens: object, max_tokens: object) -> list[str]:
    """Truncate a simulated generated token list to max_tokens (>= 0)."""
    if not isinstance(generated_tokens, (list, tuple)):
        raise TypeError("generated_tokens must be a list or tuple of strings.")
    for idx, tok in enumerate(generated_tokens):
        if not isinstance(tok, str):
            raise TypeError(f"generated_tokens[{idx}] must be a string.")
    limit = validate_int(max_tokens, "max_tokens", min_val=0)
    return list(generated_tokens[:limit])


def demonstrate_max_tokens() -> None:
    """Demonstrate truncating simulated output with max_tokens."""
    print("--- Section 5: Max Tokens ---")
    sample_output = ["LLMs", "predict", "one", "token", "at", "a", "time"]
    truncated = apply_max_tokens(sample_output, max_tokens=4)
    print(f"  Full sequence (7):      {sample_output}")
    print(f"  max_tokens=4 truncated: {truncated}\n")


# ============================================================
# Section 7: Stop Sequences
# ============================================================


def apply_stop_sequences(
    text: object,
    stop_sequences: object,
) -> tuple[str, str | None]:
    """Stop text at the earliest occurrence of any configured stop sequence."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    valid_stops = validate_stop_sequences(stop_sequences)
    if not valid_stops:
        return text, None

    earliest_pos: int | None = None
    matched_stop: str | None = None
    for stop_seq in valid_stops:
        pos = text.find(stop_seq)
        if pos != -1 and (earliest_pos is None or pos < earliest_pos):
            earliest_pos = pos
            matched_stop = stop_seq

    if earliest_pos is None:
        return text, None
    return text[:earliest_pos], matched_stop


def demonstrate_stop_sequences() -> None:
    """Demonstrate stopping generation at a configured delimiter."""
    print("--- Section 6: Stop Sequences ---")
    raw_text = "Answer: RAG improves grounding.\nUser: Next question"
    stopped_text, matched = apply_stop_sequences(raw_text, ["\nUser:", "END"])
    print(f"  Raw text:     {raw_text!r}")
    print(f"  Stopped at {matched!r}: {stopped_text!r}\n")


# ============================================================
# Section 8: Repetition Penalty
# ============================================================


def apply_repetition_penalty(
    tokens: object,
    logits: object,
    repeated_tokens: object,
    penalty: object = 1.2,
) -> list[float]:
    """Apply an educational repetition penalty (> 0) to previously seen tokens.

    - Positive logits are divided by penalty (reducing probability when > 1).
    - Negative logits are multiplied by penalty (making them more negative).
    Note: Real LLM frameworks may apply repetition, frequency, or presence
    penalties using different formulas.
    """
    valid_tokens, valid_logits = validate_logits(tokens, logits)
    penalty_val = validate_finite_float(
        penalty, "repetition_penalty", min_val=0.0, min_inclusive=False
    )
    if not isinstance(repeated_tokens, (list, tuple, set)):
        raise TypeError("repeated_tokens must be a list, tuple, or set of strings.")
    for item in repeated_tokens:
        if not isinstance(item, str):
            raise TypeError("All entries in repeated_tokens must be strings.")

    seen = set(repeated_tokens)
    adjusted: list[float] = []
    for tok, logit in zip(valid_tokens, valid_logits):
        if tok in seen:
            try:
                new_logit = logit / penalty_val if logit > 0.0 else logit * penalty_val
            except OverflowError as err:
                raise ValueError("Repetition penalty calculation overflowed.") from err
            if not math.isfinite(new_logit):
                raise ValueError("Repetition penalty produced a non-finite logit.")
            adjusted.append(new_logit)
        else:
            adjusted.append(logit)
    return adjusted


def demonstrate_repetition_penalty() -> None:
    """Demonstrate discouraging repeated tokens with repetition_penalty."""
    print("--- Section 7: Repetition Penalty ---")
    tokens = ["the", "model", "learns"]
    logits = [2.4, 2.0, 1.8]
    adjusted = apply_repetition_penalty(tokens, logits, repeated_tokens={"the"}, penalty=1.5)
    print(f"  Before penalty: {dict(zip(tokens, logits))}")
    print(f"  After penalty ('the' seen, 1.5): {dict(zip(tokens, [round(x, 3) for x in adjusted]))}\n")


# ============================================================
# Section 9: Context Window Budget
# ============================================================


def check_context_window(
    prompt_tokens: object,
    max_output_tokens: object,
    context_window: object,
) -> dict[str, object]:
    """Check whether prompt_tokens + max_output_tokens fits inside context_window."""
    p_toks = validate_int(prompt_tokens, "prompt_tokens", min_val=0)
    out_toks = validate_int(max_output_tokens, "max_output_tokens", min_val=0)
    ctx_win = validate_int(context_window, "context_window", min_val=1)

    total_requested = p_toks + out_toks
    fits = total_requested <= ctx_win
    return {
        "prompt_tokens": p_toks,
        "max_output_tokens": out_toks,
        "context_window": ctx_win,
        "total_requested": total_requested,
        "fits": fits,
        "remaining_tokens": ctx_win - total_requested,
    }


def demonstrate_context_window() -> None:
    """Demonstrate checking prompt + output token budgets."""
    print("--- Section 8: Context Window Budget ---")
    fit_check = check_context_window(prompt_tokens=1500, max_output_tokens=500, context_window=4096)
    overflow_check = check_context_window(prompt_tokens=3800, max_output_tokens=500, context_window=4096)
    print(f"  Fits example:     {fit_check}")
    print(f"  Overflow example: {overflow_check}\n")


# ============================================================
# Section 10: Combined LLMGenerationConfig
# ============================================================


@dataclass(frozen=True)
class LLMGenerationConfig:
    """Immutable, validated configuration for LLM generation parameters."""

    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    max_tokens: int = 256
    stop_sequences: tuple[str, ...] = ()
    repetition_penalty: float = 1.1
    context_window: int = 4096

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "temperature",
            validate_finite_float(self.temperature, "temperature", min_val=0.0),
        )
        object.__setattr__(self, "top_k", validate_int(self.top_k, "top_k", min_val=1))
        object.__setattr__(
            self,
            "top_p",
            validate_finite_float(
                self.top_p,
                "top_p",
                min_val=0.0,
                max_val=1.0,
                min_inclusive=False,
                max_inclusive=True,
            ),
        )
        object.__setattr__(
            self, "max_tokens", validate_int(self.max_tokens, "max_tokens", min_val=0)
        )
        object.__setattr__(
            self, "stop_sequences", validate_stop_sequences(self.stop_sequences)
        )
        object.__setattr__(
            self,
            "repetition_penalty",
            validate_finite_float(
                self.repetition_penalty,
                "repetition_penalty",
                min_val=0.0,
                min_inclusive=False,
            ),
        )
        object.__setattr__(
            self,
            "context_window",
            validate_int(self.context_window, "context_window", min_val=1),
        )
        if self.max_tokens > self.context_window:
            raise ValueError(
                f"max_tokens ({self.max_tokens}) cannot exceed context_window ({self.context_window})."
            )


def demonstrate_combined_config() -> None:
    """Demonstrate creating and inspecting an LLMGenerationConfig."""
    print("--- Section 9: Combined LLMGenerationConfig ---")
    config = LLMGenerationConfig(
        temperature=0.2,
        top_k=20,
        top_p=0.85,
        max_tokens=150,
        stop_sequences=("END",),
        repetition_penalty=1.15,
        context_window=8192,
    )
    print(f"  Validated config: {config}\n")


# ============================================================
# Section 11: Best Practices & NVIDIA NIM Connection
# ============================================================


def explain_best_practices_and_nvidia_nim() -> None:
    """Summarize common mistakes, best practices, and NVIDIA NIM parameter usage."""
    print("--- Section 10 & 11: Best Practices & NVIDIA NIM ---")
    print("Common mistakes to avoid:")
    print("  - Setting high temperature AND high top_p when you want strict JSON.")
    print("  - Forgetting max_tokens or stop_sequences, causing slow or rambling output.")
    print("  - Exceeding context_window with large RAG chunks + long chat history.")
    print("NVIDIA NIM connection (conceptual, offline):")
    print("  - Hosted NIM API endpoints and self-hosted NVIDIA NIM software are")
    print("    different deployment options, both exposing OpenAI-compatible JSON")
    print("    fields such as temperature, top_p, max_tokens, and stop.\n")


# ============================================================
# Section 12: Built-in Regression Tests
# ============================================================


def run_verification_tests() -> bool:
    """Run >= 35 offline regression tests and return True if all pass."""
    print("--- Section 12: Built-in Regression Tests ---")
    passed = 0
    failed = 0

    def check(label: str, condition: bool) -> None:
        nonlocal passed, failed
        if condition:
            passed += 1
            print(f"  [PASS] {label}")
        else:
            failed += 1
            print(f"  [FAIL] {label}")

    def check_raises(label: str, expected_exc: type[Exception], fn: object) -> None:
        nonlocal passed, failed
        try:
            fn()  # type: ignore[operator]
        except expected_exc as err:
            passed += 1
            print(f"  [PASS] {label:<28} -> {type(err).__name__}: {err}")
        except Exception as err:
            failed += 1
            print(
                f"  [FAIL] {label:<28} -> Expected {expected_exc.__name__}, "
                f"got {type(err).__name__}: {err}"
            )
        else:
            failed += 1
            print(f"  [FAIL] {label:<28} -> Did not raise {expected_exc.__name__}")

    # Temperature tests
    p_greedy = compute_temperature_probabilities(["a", "b"], [1.0, 3.0], 0.0)
    check("Temp=0.0 greedy one-hot", p_greedy == [0.0, 1.0])
    p_low = compute_temperature_probabilities(["a", "b"], [1.0, 3.0], 0.5)
    p_high = compute_temperature_probabilities(["a", "b"], [1.0, 3.0], 2.0)
    check("Low temp sharper than high", p_low[1] > p_high[1] and math.isclose(fsum(p_low), 1.0))
    check_raises("Negative temperature", ValueError, lambda: compute_temperature_probabilities(["a"], [1.0], -0.1))
    check_raises("Bool temperature", TypeError, lambda: compute_temperature_probabilities(["a"], [1.0], True))
    check_raises("NaN temperature", ValueError, lambda: compute_temperature_probabilities(["a"], [1.0], float("nan")))
    check_raises("Inf temperature", ValueError, lambda: compute_temperature_probabilities(["a"], [1.0], float("inf")))

    # normalize_probabilities tests
    norm_ok = normalize_probabilities([1.0, 2.0, 3.0])
    check("Normalize [1, 2, 3]", math.isclose(fsum(norm_ok), 1.0) and math.isclose(norm_ok[0], 1.0 / 6.0))
    check_raises("Normalize negative weight", ValueError, lambda: normalize_probabilities([1.0, -0.5]))
    check_raises("Normalize all negative", ValueError, lambda: normalize_probabilities([-1.0, -2.0]))
    check_raises("Normalize all zeros", ValueError, lambda: normalize_probabilities([0.0, 0.0]))
    check_raises("Normalize bool weight", TypeError, lambda: normalize_probabilities([True, 1.0]))
    check_raises("Normalize NaN weight", ValueError, lambda: normalize_probabilities([1.0, float("nan")]))
    check_raises("Normalize Inf weight", ValueError, lambda: normalize_probabilities([1.0, float("inf")]))
    check_raises("Normalize huge int", ValueError, lambda: normalize_probabilities([10**400, 1]))
    check_raises("Normalize sum overflow", ValueError, lambda: normalize_probabilities([1e308, 1e308]))
    check_raises("Normalize empty", ValueError, lambda: normalize_probabilities([]))
    check_raises("Normalize bad container", TypeError, lambda: normalize_probabilities("123"))

    # softmax tests
    sm_ok = softmax([1.0, 2.0, 3.0])
    check("Softmax [1, 2, 3]", math.isclose(fsum(sm_ok), 1.0) and sm_ok[2] > sm_ok[1] > sm_ok[0])
    sm_large = softmax([1e308, 1e308 - 1.0])
    check("Softmax large finite logits", math.isclose(fsum(sm_large), 1.0) and all(0.0 <= p <= 1.0 for p in sm_large))
    check_raises("Softmax bools", TypeError, lambda: softmax([True, False]))
    check_raises("Softmax empty", ValueError, lambda: softmax([]))
    check_raises("Softmax string container", TypeError, lambda: softmax("123"))
    check_raises("Softmax string element", TypeError, lambda: softmax([1.0, "2.0"]))
    check_raises("Softmax NaN", ValueError, lambda: softmax([float("nan"), 1.0]))
    check_raises("Softmax +inf", ValueError, lambda: softmax([float("inf"), 1.0]))
    check_raises("Softmax -inf", ValueError, lambda: softmax([float("-inf"), 1.0]))
    check_raises("Softmax huge int", ValueError, lambda: softmax([10**400, 1]))

    # Top-K tests
    tk_toks, tk_probs = top_k_filter(["a", "b", "c"], [0.2, 0.5, 0.3], 2)
    check("Top-K filtering & norm", tk_toks == ["b", "c"] and math.isclose(fsum(tk_probs), 1.0))
    tk_tie, _ = top_k_filter(["first", "second", "third"], [0.4, 0.4, 0.2], 1)
    check("Top-K tie keeps first", tk_tie == ["first"])
    check_raises("Top-K zero", ValueError, lambda: top_k_filter(["a"], [1.0], 0))
    check_raises("Top-K negative", ValueError, lambda: top_k_filter(["a"], [1.0], -1))
    check_raises("Top-K bool", TypeError, lambda: top_k_filter(["a"], [1.0], True))
    check_raises("Top-K > vocab", ValueError, lambda: top_k_filter(["a"], [1.0], 2))

    # Top-P tests
    tp_toks, tp_probs = top_p_filter(["a", "b", "c"], [0.1, 0.6, 0.3], 0.7)
    check("Top-P cumulative & norm", tp_toks == ["b", "c"] and math.isclose(fsum(tp_probs), 1.0))
    tp_one, _ = top_p_filter(["a", "b", "c"], [0.7, 0.3, 0.0], 1.0)
    check("Top-P=1.0 skips 0-prob", tp_one == ["a", "b"])
    tp_tie, _ = top_p_filter(["first", "second", "third"], [0.4, 0.4, 0.2], 0.5)
    check("Top-P tie order", tp_tie == ["first", "second"])
    tp_small, tp_small_p = top_p_filter(["a", "b"], [0.8, 0.2], 1e-6)
    check("Top-P small P >= 1 tok", tp_small == ["a"] and math.isclose(tp_small_p[0], 1.0))
    check_raises("Top-P zero", ValueError, lambda: top_p_filter(["a"], [1.0], 0.0))
    check_raises("Top-P > 1.0", ValueError, lambda: top_p_filter(["a"], [1.0], 1.2))
    check_raises("Top-P NaN", ValueError, lambda: top_p_filter(["a"], [1.0], float("nan")))
    check_raises("Top-P bool", TypeError, lambda: top_p_filter(["a"], [1.0], False))

    # Max tokens tests
    check("Max tokens truncates", apply_max_tokens(["a", "b", "c"], 2) == ["a", "b"])
    check("Max tokens=0 -> empty", apply_max_tokens(["a", "b"], 0) == [])
    check_raises("Max tokens negative", ValueError, lambda: apply_max_tokens(["a"], -1))
    check_raises("Max tokens bool", TypeError, lambda: apply_max_tokens(["a"], True))
    check_raises("Max tokens non-seq", TypeError, lambda: apply_max_tokens("abc", 2))

    # Stop sequences tests
    stopped, match = apply_stop_sequences("Hello END world", ["END", "STOP"])
    check("Stop sequence truncates", stopped == "Hello " and match == "END")
    rev_stopped, rev_match = apply_stop_sequences("First STOP then END", ["END", "STOP"])
    check("Stop reverse order earliest", rev_stopped == "First " and rev_match == "STOP")
    same_stopped, same_match = apply_stop_sequences("Say STOP!", ["STOP!", "STOP"])
    check("Stop same pos keeps first", same_stopped == "Say " and same_match == "STOP!")
    no_stop, no_match = apply_stop_sequences("Hello world", [])
    check("Empty stop_sequences safe", no_stop == "Hello world" and no_match is None)
    check_raises("Stop sequence empty str", ValueError, lambda: apply_stop_sequences("hi", [""]))
    check_raises("Stop sequence bad type", TypeError, lambda: apply_stop_sequences("hi", "END"))

    # Repetition penalty tests
    rep_out = apply_repetition_penalty(["a", "b"], [2.0, -2.0], {"a", "b"}, penalty=2.0)
    check("Repetition penalty math", rep_out == [1.0, -4.0])
    check_raises("Repetition penalty=0", ValueError, lambda: apply_repetition_penalty(["a"], [1.0], {"a"}, 0.0))
    check_raises("Repetition penalty < 0", ValueError, lambda: apply_repetition_penalty(["a"], [1.0], {"a"}, -1.0))
    check_raises("Repetition penalty inf", ValueError, lambda: apply_repetition_penalty(["a"], [1.0], {"a"}, float("inf")))
    check_raises("Repetition penalty bool", TypeError, lambda: apply_repetition_penalty(["a"], [1.0], {"a"}, True))

    # Context window tests
    ctx_ok = check_context_window(100, 50, 200)
    ctx_over = check_context_window(180, 50, 200)
    ctx_huge = check_context_window(10**12, 10**12, 10**13)
    check("Context window fits", ctx_ok["fits"] is True and ctx_ok["remaining_tokens"] == 50)
    check("Context window overflow", ctx_over["fits"] is False and ctx_over["remaining_tokens"] == -30)
    check("Context large token counts", ctx_huge["fits"] is True and ctx_huge["remaining_tokens"] == 8 * 10**12)
    check_raises("Context window=0", ValueError, lambda: check_context_window(0, 0, 0))
    check_raises("Context prompt bool", TypeError, lambda: check_context_window(True, 10, 100))

    # LLMGenerationConfig tests
    cfg = LLMGenerationConfig()
    check("Default config valid", cfg.temperature == 0.7 and cfg.context_window == 4096)
    check_raises("Config frozen mutation", FrozenInstanceError, lambda: setattr(cfg, "temperature", 0.1))
    check_raises("Config max > context", ValueError, lambda: LLMGenerationConfig(max_tokens=5000, context_window=4096))
    check_raises("Config huge float", ValueError, lambda: LLMGenerationConfig(temperature=10**400))
    check_raises("Config NaN top_p", ValueError, lambda: LLMGenerationConfig(top_p=float("nan")))
    check_raises("Config bad temp type", TypeError, lambda: LLMGenerationConfig(temperature="0.7"))  # type: ignore[arg-type]
    check_raises("Config bad stop item", TypeError, lambda: LLMGenerationConfig(stop_sequences=(123,)))  # type: ignore[arg-type]

    total = passed + failed
    print(f"\nRegression Test Summary: {passed} / {total} passed, {failed} failed.\n")
    return failed == 0


def main() -> int:
    """Run all Lesson 09 sections and return exit code (0=pass, 1=fail)."""
    print("============================================================")
    print("LESSON 09: LLM GENERATION PARAMETERS")
    print("============================================================\n")

    explain_parameters_intro()
    demonstrate_temperature()
    demonstrate_top_k()
    demonstrate_top_p()
    demonstrate_max_tokens()
    demonstrate_stop_sequences()
    demonstrate_repetition_penalty()
    demonstrate_context_window()
    demonstrate_combined_config()
    explain_best_practices_and_nvidia_nim()

    tests_ok = run_verification_tests()
    return 0 if tests_ok else 1


if __name__ == "__main__":
    sys.exit(main())
