"""NVIDIA AI Engineering - Module 02, Lesson 10: Offline LLM Playground.

Capstone mini-project for Module 02 combining:
  - Prompt validation & educational tokenization
  - Generation parameter configuration (GenerationConfig dataclass)
  - Numerically stable softmax, greedy decoding, temperature, Top-K, Top-P
  - Context-window budget checks, max-token truncation, and stop sequences
  - Offline response simulation
  - Built-in deterministic regression test suite (run menu option 7 or `--test`)

IMPORTANT DISCLAIMER:
This is an offline educational simulator built with Python's standard library.
It does NOT load a real LLM and does NOT call NVIDIA NIM or any external API.
"""

from dataclasses import dataclass, FrozenInstanceError
import math
from math import fsum
import random
import re
import sys


MAX_PROMPT_CHARS = 2000
MAX_CONTEXT_WINDOW = 1_000_000
MAX_OUTPUT_TOKENS = 1_000_000
MAX_TOP_K = 100_000
MAX_STOP_SEQUENCE_LENGTH = 1000


# ============================================================
# Section 1: Validation & Numerical Helpers
# ============================================================


def validate_finite_float(
    value: object,
    name: str,
    min_val: float | None = None,
    max_val: float | None = None,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
) -> float:
    """Validate that value is a finite int or float within optional bounds."""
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


def validate_int(
    value: object,
    name: str,
    min_val: int = 0,
    max_val: int | None = None,
) -> int:
    """Validate that value is an int within [min_val, max_val], rejecting bool."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer (not bool).")
    if value < min_val:
        raise ValueError(f"{name} must be >= {min_val}.")
    if max_val is not None and value > max_val:
        raise ValueError(f"{name} must be <= {max_val}.")
    return value


def validate_prompt(prompt: object, max_chars: object = MAX_PROMPT_CHARS) -> str:
    """Validate non-empty prompt text within a positive integer char limit."""
    valid_max_chars = validate_int(max_chars, "max_chars", min_val=1)
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string.")
    cleaned = prompt.strip()
    if not cleaned:
        raise ValueError("prompt cannot be empty or whitespace-only.")
    if len(cleaned) > valid_max_chars:
        raise ValueError(
            f"prompt length ({len(cleaned)}) exceeds limit of {valid_max_chars} characters."
        )
    return cleaned


def validate_stop_sequences(stop_sequences: object) -> tuple[str, ...]:
    """Validate stop sequences as a list or tuple of non-empty strings.

    Each stop sequence must be between 1 and MAX_STOP_SEQUENCE_LENGTH (1000)
    characters long to prevent unbounded suffix retention and repeated scanning.
    """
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
        if len(seq) > MAX_STOP_SEQUENCE_LENGTH:
            raise ValueError(
                f"stop_sequences[{idx}] length ({len(seq)}) exceeds maximum "
                f"allowed length of {MAX_STOP_SEQUENCE_LENGTH} characters."
            )
        cleaned.append(seq)
    return tuple(cleaned)


def validate_float_sequence(values: object, name: str) -> list[float]:
    """Validate that values is a non-empty list or tuple of finite numbers."""
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of numbers.")
    if len(values) == 0:
        raise ValueError(f"{name} cannot be empty.")
    return [validate_finite_float(v, f"{name}[{idx}]") for idx, v in enumerate(values)]


def validate_tokens_and_scores(
    tokens: object,
    scores: object,
) -> tuple[list[str], list[float]]:
    """Validate matching non-empty token strings and finite numeric scores."""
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

    clean_scores = validate_float_sequence(scores, "scores")
    if len(clean_tokens) != len(clean_scores):
        raise ValueError(
            f"tokens and scores lengths must match ({len(clean_tokens)} != {len(clean_scores)})."
        )
    return clean_tokens, clean_scores


def normalize_probabilities(weights: object) -> list[float]:
    """Normalize non-negative finite weights (with >= 1 positive) to sum to 1.0."""
    if not isinstance(weights, (list, tuple)):
        raise TypeError("weights must be a list or tuple of numbers.")
    if len(weights) == 0:
        raise ValueError("weights cannot be empty.")

    clean_weights = [
        validate_finite_float(val, f"weights[{idx}]", min_val=0.0)
        for idx, val in enumerate(weights)
    ]
    if not any(w > 0.0 for w in clean_weights):
        raise ValueError("weights must contain at least one positive value (> 0).")

    try:
        total = fsum(clean_weights)
    except OverflowError as err:
        raise ValueError("Weight summation overflowed to infinity.") from err

    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("Probability sum must be finite and greater than 0.")
    return [w / total for w in clean_weights]


def validate_probabilities(
    tokens: object,
    probs: object,
) -> tuple[list[str], list[float]]:
    """Validate matching tokens and a normalized probability distribution."""
    clean_tokens, clean_probs = validate_tokens_and_scores(tokens, probs)
    for idx, p in enumerate(clean_probs):
        if p < 0.0 or p > 1.0:
            raise ValueError(f"probs[{idx}] must be between 0.0 and 1.0.")
    total = fsum(clean_probs)
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Probabilities must sum to ~1.0 (got {total:.6f}).")
    return clean_tokens, clean_probs


def softmax(logits: object) -> list[float]:
    """Compute numerically stable softmax probabilities from finite logits."""
    vals = validate_float_sequence(logits, "logits")
    max_val = max(vals)
    exps = [math.exp(val - max_val) for val in vals]
    return normalize_probabilities(exps)


# ============================================================
# Section 2: Configuration Dataclass
# ============================================================


@dataclass(frozen=True)
class GenerationConfig:
    """Immutable, validated generation settings for the Offline LLM Playground.

    Each entry in stop_sequences must be a non-empty string no longer than
    MAX_STOP_SEQUENCE_LENGTH (1000) characters.
    """

    temperature: float = 0.7
    top_k: int = 4
    top_p: float = 0.9
    max_tokens: int = 12
    context_window: int = 256
    stop_sequences: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "temperature",
            validate_finite_float(
                self.temperature, "temperature", min_val=0.0, max_val=5.0
            ),
        )
        object.__setattr__(
            self,
            "top_k",
            validate_int(self.top_k, "top_k", min_val=1, max_val=MAX_TOP_K),
        )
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
            self,
            "max_tokens",
            validate_int(
                self.max_tokens, "max_tokens", min_val=0, max_val=MAX_OUTPUT_TOKENS
            ),
        )
        object.__setattr__(
            self,
            "context_window",
            validate_int(
                self.context_window,
                "context_window",
                min_val=1,
                max_val=MAX_CONTEXT_WINDOW,
            ),
        )
        object.__setattr__(
            self, "stop_sequences", validate_stop_sequences(self.stop_sequences)
        )
        if self.max_tokens > self.context_window:
            raise ValueError(
                f"max_tokens ({self.max_tokens}) cannot exceed "
                f"context_window ({self.context_window})."
            )


# ============================================================
# Section 3: Educational Tokenizer & Context Window Check
# ============================================================


def educational_tokenize(text: object) -> list[str]:
    """Split text into illustrative word and punctuation tokens.

    Note: This is a simple regex-based educational approximation, NOT a real
    production subword tokenizer such as Byte Pair Encoding (BPE).
    """
    valid_text = validate_prompt(text)
    return re.findall(r"\w+|[^\w\s]", valid_text)


def check_context_window(
    prompt_token_count: object,
    max_output_tokens: object,
    context_window: object,
) -> dict[str, object]:
    """Verify whether prompt + requested output tokens fit within context_window."""
    prompt_count = validate_int(prompt_token_count, "prompt_token_count", min_val=0)
    output_count = validate_int(max_output_tokens, "max_output_tokens", min_val=0)
    window_size = validate_int(context_window, "context_window", min_val=1)

    total_requested = prompt_count + output_count
    fits = total_requested <= window_size
    return {
        "prompt_tokens": prompt_count,
        "max_output_tokens": output_count,
        "context_window": window_size,
        "total_requested": total_requested,
        "fits": fits,
        "remaining_tokens": window_size - total_requested,
    }


# ============================================================
# Section 4: Decoding, Sampling & Offline Response Simulator
# ============================================================


def greedy_decode(tokens: object, scores: object) -> str:
    """Select the highest-scoring token (first occurrence on ties)."""
    clean_tokens, clean_scores = validate_tokens_and_scores(tokens, scores)
    best_idx = 0
    best_score = clean_scores[0]
    for idx in range(1, len(clean_scores)):
        if clean_scores[idx] > best_score:
            best_score = clean_scores[idx]
            best_idx = idx
    return clean_tokens[best_idx]


def apply_temperature(tokens: object, logits: object, temperature: object) -> list[float]:
    """Convert logits to probabilities using temperature (>= 0.0)."""
    _, clean_logits = validate_tokens_and_scores(tokens, logits)
    temp = validate_finite_float(temperature, "temperature", min_val=0.0)

    if temp == 0.0:
        best_idx = max(range(len(clean_logits)), key=lambda idx: clean_logits[idx])
        return [1.0 if idx == best_idx else 0.0 for idx in range(len(clean_logits))]

    scaled: list[float] = []
    for val in clean_logits:
        try:
            scaled_val = val / temp
        except OverflowError as err:
            raise ValueError("Temperature scaling overflowed.") from err
        if not math.isfinite(scaled_val):
            raise ValueError("Temperature scaling overflowed to infinity.")
        scaled.append(scaled_val)
    return softmax(scaled)


def top_k_filter(
    tokens: object,
    probs: object,
    k: object,
) -> tuple[list[str], list[float]]:
    """Keep the K highest-probability tokens (deterministic tie order) and normalize."""
    clean_tokens, clean_probs = validate_probabilities(tokens, probs)
    k_val = validate_int(k, "top_k", min_val=1)
    if k_val > len(clean_tokens):
        raise ValueError(
            f"top_k ({k_val}) cannot exceed candidate count ({len(clean_tokens)})."
        )

    ranked = sorted(range(len(clean_probs)), key=lambda idx: (-clean_probs[idx], idx))[:k_val]
    return [clean_tokens[i] for i in ranked], normalize_probabilities(
        [clean_probs[i] for i in ranked]
    )


def top_p_filter(
    tokens: object,
    probs: object,
    p: object,
) -> tuple[list[str], list[float]]:
    """Keep the smallest sorted candidate set whose cumulative prob >= p in (0, 1]."""
    clean_tokens, clean_probs = validate_probabilities(tokens, probs)
    p_val = validate_finite_float(
        p, "top_p", min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=True
    )

    ranked = sorted(range(len(clean_probs)), key=lambda idx: (-clean_probs[idx], idx))
    kept_tokens: list[str] = []
    kept_probs: list[float] = []
    for idx in ranked:
        if clean_probs[idx] == 0.0 and len(kept_tokens) > 0:
            break
        kept_tokens.append(clean_tokens[idx])
        kept_probs.append(clean_probs[idx])
        if fsum(kept_probs) >= p_val:
            break
    return kept_tokens, normalize_probabilities(kept_probs)


def sample_token(tokens: object, probs: object, rng: random.Random) -> str:
    """Sample one token according to the given probability distribution."""
    if not isinstance(rng, random.Random):
        raise TypeError("rng must be an instance of random.Random.")
    clean_tokens, clean_probs = validate_probabilities(tokens, probs)
    threshold = rng.random()
    for idx, token in enumerate(clean_tokens):
        if threshold < fsum(clean_probs[: idx + 1]):
            return token
    return clean_tokens[-1]


def apply_max_tokens(tokens: object, max_tokens: object) -> list[str]:
    """Truncate a sequence of string tokens to max_tokens (>= 0)."""
    if not isinstance(tokens, (list, tuple)):
        raise TypeError("tokens must be a list or tuple.")
    for idx, tok in enumerate(tokens):
        if not isinstance(tok, str):
            raise TypeError(f"tokens[{idx}] must be a string.")
    limit = validate_int(max_tokens, "max_tokens", min_val=0)
    return list(tokens[:limit])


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


TOY_VOCAB = ["RAG", "grounds", "LLM", "answers", "using", "retrieved", "notes", "."]
TOY_LOGIT_ROWS: dict[str, list[float]] = {
    "rag": [0.1, 3.1, 1.4, 0.5, 0.2, 0.1, 0.1, -0.5],
    "grounds": [0.2, 0.1, 3.0, 1.2, 0.6, 0.3, 0.2, -0.4],
    "llm": [0.2, 0.4, 0.1, 3.2, 1.1, 0.5, 0.4, -0.2],
    "answers": [0.1, 0.2, 0.2, 0.1, 3.0, 1.3, 0.8, 0.3],
    "using": [0.3, 0.1, 0.2, 0.2, 0.1, 3.1, 1.5, -0.3],
    "retrieved": [0.2, 0.1, 0.1, 0.3, 0.1, 0.1, 3.3, 1.2],
    "notes": [0.1, 0.1, 0.1, 0.2, 0.1, 0.1, 0.1, 3.5],
}
DEFAULT_TOY_LOGITS = [2.6, 1.8, 1.5, 1.2, 0.9, 0.7, 0.5, 0.2]


def simulate_offline_response(
    prompt: object,
    config: GenerationConfig,
    seed: int = 42,
) -> dict[str, object]:
    """Simulate a tiny offline response (NOT a real LLM or NVIDIA NIM API).

    Stop-sequence behavior:
    - Checks for stop sequences immediately after each generated token.
    - Stops generation immediately on match so no extra tokens are generated.
    - Includes the token that completed the stop sequence in `generated_tokens`.
    - Excludes the matched stop sequence and everything after it from `output_text`.
    """
    if not isinstance(config, GenerationConfig):
        raise TypeError("config must be a GenerationConfig instance.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")

    valid_prompt = validate_prompt(prompt)
    prompt_tokens = educational_tokenize(valid_prompt)
    budget = check_context_window(
        len(prompt_tokens), config.max_tokens, config.context_window
    )
    if not budget["fits"]:
        raise ValueError(
            f"Context window exceeded: prompt ({budget['prompt_tokens']}) + "
            f"max_tokens ({budget['max_output_tokens']}) = {budget['total_requested']} "
            f"> context_window ({budget['context_window']})."
        )

    rng = random.Random(seed)
    generated_tokens: list[str] = []
    stop_sequences = config.stop_sequences
    confirmed_chunks: list[str] = []
    pending_tail = ""
    retain_len = max((len(seq) for seq in stop_sequences), default=1) - 1
    matched_stop: str | None = None
    last_key = prompt_tokens[-1].lower()

    for _ in range(config.max_tokens):
        raw_logits = TOY_LOGIT_ROWS.get(last_key, DEFAULT_TOY_LOGITS)
        probs = apply_temperature(TOY_VOCAB, raw_logits, config.temperature)
        if config.temperature == 0.0:
            next_tok = greedy_decode(TOY_VOCAB, probs)
        else:
            effective_k = min(config.top_k, len(TOY_VOCAB))
            cand_toks, cand_probs = top_k_filter(TOY_VOCAB, probs, effective_k)
            cand_toks, cand_probs = top_p_filter(cand_toks, cand_probs, config.top_p)
            next_tok = sample_token(cand_toks, cand_probs, rng)

        generated_tokens.append(next_tok)
        if stop_sequences:
            # Incremental stop detection: append only the new token chunk and retain
            # at most (max_stop_len - 1) trailing chars to catch cross-token matches.
            if len(generated_tokens) == 1:
                chunk = next_tok
            elif next_tok == ".":
                chunk = "."
            else:
                chunk = f" {next_tok}"
            pending_tail += chunk

            stopped_text, matched_stop = apply_stop_sequences(
                pending_tail, stop_sequences
            )
            if matched_stop is not None:
                confirmed_chunks.append(stopped_text)
                pending_tail = ""
                break

            if retain_len == 0:
                confirmed_chunks.append(pending_tail)
                pending_tail = ""
            elif len(pending_tail) > retain_len:
                cutoff = len(pending_tail) - retain_len
                confirmed_chunks.append(pending_tail[:cutoff])
                pending_tail = pending_tail[cutoff:]

        last_key = next_tok.lower()

    if stop_sequences:
        if pending_tail:
            confirmed_chunks.append(pending_tail)
        final_text = "".join(confirmed_chunks)
    else:
        # Join once after generation when no stop sequences are configured
        final_text = " ".join(generated_tokens).replace(" .", ".")

    return {
        "prompt": valid_prompt,
        "prompt_tokens": prompt_tokens,
        "budget": budget,
        "generated_tokens": generated_tokens,
        "output_text": final_text,
        "matched_stop": matched_stop,
    }


# ============================================================
# Section 5: Interactive CLI Playground
# ============================================================


def prompt_user_text(message: str) -> str | None:
    """Read raw input safely, returning None on KeyboardInterrupt or EOFError."""
    try:
        return input(message)
    except (KeyboardInterrupt, EOFError):
        print("\nInput cancelled safely.")
        return None


def configure_parameters_interactively(current: GenerationConfig) -> GenerationConfig:
    """Prompt the user for updated generation settings with strict validation."""
    print("\n--- Configure Generation Parameters (press Enter to keep current) ---")
    fields: dict[str, object] = {
        "temperature": current.temperature,
        "top_k": current.top_k,
        "top_p": current.top_p,
        "max_tokens": current.max_tokens,
        "context_window": current.context_window,
        "stop_sequences": current.stop_sequences,
    }

    temp_in = prompt_user_text(f"Temperature [0.0-5.0] (current {current.temperature}): ")
    if temp_in is None:
        return current
    if temp_in.strip():
        try:
            fields["temperature"] = float(temp_in.strip())
        except ValueError:
            print("Invalid temperature. Keeping existing configuration.")
            return current

    for int_key, label in (
        ("top_k", "Top-K (>= 1)"),
        ("max_tokens", "Max output tokens (>= 0)"),
        ("context_window", "Context window (>= 1)"),
    ):
        raw = prompt_user_text(f"{label} (current {fields[int_key]}): ")
        if raw is None:
            return current
        if raw.strip():
            try:
                fields[int_key] = int(raw.strip())
            except ValueError:
                print(f"Invalid integer for {int_key}. Keeping existing configuration.")
                return current

    top_p_in = prompt_user_text(f"Top-P (0.0-1.0] (current {current.top_p}): ")
    if top_p_in is None:
        return current
    if top_p_in.strip():
        try:
            fields["top_p"] = float(top_p_in.strip())
        except ValueError:
            print("Invalid top_p. Keeping existing configuration.")
            return current

    stop_in = prompt_user_text(
        f"Comma-separated stop sequences, or 'none' (current {current.stop_sequences}): "
    )
    if stop_in is None:
        return current
    if stop_in.strip():
        if stop_in.strip().lower() == "none":
            fields["stop_sequences"] = ()
        else:
            fields["stop_sequences"] = tuple(
                part.strip() for part in stop_in.split(",") if part.strip()
            )

    try:
        updated = GenerationConfig(**fields)  # type: ignore[arg-type]
    except (TypeError, ValueError) as err:
        print(f"Configuration rejected: {err}")
        return current

    print("Configuration updated successfully.")
    return updated


def demonstrate_sampling_strategies(config: GenerationConfig) -> None:
    """Display greedy, temperature, Top-K, and Top-P effects on sample logits."""
    print("\n--- Sampling Strategies Demonstration (Offline Toy Example) ---")
    tokens = ["python", "rag", "vectors", "cache", "banana"]
    logits = [2.6, 2.2, 1.4, 0.8, -0.5]

    print(f"Sample tokens: {tokens}")
    print(f"Sample logits: {logits}")
    print(f"1. Greedy pick: {greedy_decode(tokens, logits)!r}")

    temp_probs = apply_temperature(tokens, logits, config.temperature)
    print(
        f"2. Temperature ({config.temperature}): "
        f"{dict(zip(tokens, [round(p, 3) for p in temp_probs]))}"
    )

    eff_k = min(config.top_k, len(tokens))
    k_toks, k_probs = top_k_filter(tokens, temp_probs, eff_k)
    print(f"3. Top-K (K={eff_k}): {dict(zip(k_toks, [round(p, 3) for p in k_probs]))}")

    p_toks, p_probs = top_p_filter(tokens, temp_probs, config.top_p)
    print(f"4. Top-P (P={config.top_p}): {dict(zip(p_toks, [round(p, 3) for p in p_probs]))}")
    print(
        "In real LLM inference, lower temperature/Top-K/Top-P focus on likely tokens,\n"
        "while higher values allow more varied continuations."
    )


def run_playground_menu() -> None:
    """Run the interactive Offline LLM Playground CLI."""
    current_prompt = "Explain how RAG grounds LLM answers."
    config = GenerationConfig()

    print("============================================================")
    print("OFFLINE LLM PLAYGROUND (EDUCATIONAL SIMULATOR - NO LIVE API)")
    print("============================================================")

    while True:
        print("\nMenu:")
        print("  1. Enter a prompt")
        print("  2. Configure generation parameters")
        print("  3. View tokenization and token count")
        print("  4. Demonstrate sampling strategies")
        print("  5. Run offline response simulation")
        print("  6. View current configuration and prompt")
        print("  7. Run built-in regression tests")
        print("  8. Exit")

        choice_raw = prompt_user_text("\nChoose an option (1-8): ")
        if choice_raw is None:
            break

        try:
            choice = int(choice_raw.strip())
        except ValueError:
            print("Invalid input. Please enter a number from 1 to 8.")
            continue

        if choice == 1:
            new_prompt = prompt_user_text("Enter your prompt: ")
            if new_prompt is None:
                continue
            try:
                current_prompt = validate_prompt(new_prompt)
                print(f"Prompt updated ({len(current_prompt)} chars).")
            except (TypeError, ValueError) as err:
                print(f"Invalid prompt: {err}")
        elif choice == 2:
            config = configure_parameters_interactively(config)
        elif choice == 3:
            tokens = educational_tokenize(current_prompt)
            print(f"\nPrompt: {current_prompt!r}")
            print(f"Educational tokens ({len(tokens)}): {tokens}")
            print(
                "Note: This is a regex approximation, NOT a real subword "
                "tokenizer like BPE."
            )
        elif choice == 4:
            demonstrate_sampling_strategies(config)
        elif choice == 5:
            try:
                result = simulate_offline_response(current_prompt, config, seed=42)
            except (TypeError, ValueError) as err:
                print(f"Simulation blocked: {err}")
                continue
            print("\n--- Offline Simulated Output (NOT from a real LLM or NVIDIA NIM) ---")
            print(f"Prompt tokens: {len(result['prompt_tokens'])}")  # type: ignore[arg-type]
            print(f"Budget check:  {result['budget']}")
            print(f"Output text:   {result['output_text']!r}")
            if result["matched_stop"] is not None:
                print(f"Stopped at:    {result['matched_stop']!r}")
        elif choice == 6:
            print(f"\nCurrent prompt: {current_prompt!r}")
            print(f"Current config: {config}")
        elif choice == 7:
            run_regression_tests()
        elif choice == 8:
            print("Exiting Offline LLM Playground. Goodbye!")
            break
        else:
            print("Invalid choice. Please enter a number between 1 and 8.")


# ============================================================
# Section 6: Built-in Regression Tests
# ============================================================


def run_regression_tests() -> bool:
    """Run deterministic offline regression tests and return True if all pass."""
    print("\n--- Built-in Regression Tests ---")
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
            print(f"  [PASS] {label:<30} -> {type(err).__name__}: {err}")
        except Exception as err:
            failed += 1
            print(
                f"  [FAIL] {label:<30} -> Expected {expected_exc.__name__}, "
                f"got {type(err).__name__}: {err}"
            )
        else:
            failed += 1
            print(f"  [FAIL] {label:<30} -> Did not raise {expected_exc.__name__}")

    # 1. Prompt validation & tokenization
    check("Valid prompt accepted", validate_prompt("  Hello AI! ") == "Hello AI!")
    check("Custom max_chars boundary", validate_prompt("abcde", max_chars=5) == "abcde")
    check_raises("Prompt > custom max_chars", ValueError, lambda: validate_prompt("abcdef", max_chars=5))
    check_raises("max_chars bool", TypeError, lambda: validate_prompt("a", True))
    check_raises("max_chars string", TypeError, lambda: validate_prompt("a", "10"))
    check_raises("max_chars float", TypeError, lambda: validate_prompt("a", 10.5))
    check_raises("max_chars None", TypeError, lambda: validate_prompt("a", None))
    check_raises("max_chars zero", ValueError, lambda: validate_prompt("a", 0))
    check_raises("max_chars negative", ValueError, lambda: validate_prompt("a", -5))
    check_raises("Empty prompt", ValueError, lambda: validate_prompt(""))
    check_raises("Blank prompt", ValueError, lambda: validate_prompt("   \n\t "))
    check_raises("Non-string prompt", TypeError, lambda: validate_prompt(123))
    check_raises("Prompt > max chars", ValueError, lambda: validate_prompt("a" * (MAX_PROMPT_CHARS + 1)))
    toks = educational_tokenize("Hello, NVIDIA!")
    check("Educational tokenization", toks == ["Hello", ",", "NVIDIA", "!"])

    # 2. Temperature, softmax & probability normalization
    check("Temp=0.0 greedy", apply_temperature(["a", "b"], [1.0, 4.0], 0.0) == [0.0, 1.0])
    t_probs = apply_temperature(["a", "b"], [1.0, 3.0], 0.5)
    check("Temp=0.5 normalized", math.isclose(fsum(t_probs), 1.0) and t_probs[1] > t_probs[0])
    sm_large = softmax([1e308, 9e307])
    check(
        "Softmax large distinguishable",
        math.isclose(fsum(sm_large), 1.0)
        and all(math.isfinite(p) for p in sm_large)
        and sm_large[0] > sm_large[1],
    )
    check_raises("Negative temp", ValueError, lambda: apply_temperature(["a"], [1.0], -1.0))
    check_raises("Bool temp", TypeError, lambda: apply_temperature(["a"], [1.0], True))
    check_raises("NaN temp", ValueError, lambda: apply_temperature(["a"], [1.0], float("nan")))
    check_raises("Inf temp", ValueError, lambda: apply_temperature(["a"], [1.0], float("inf")))

    norm = normalize_probabilities([1.0, 2.0, 3.0])
    check("Normalize weights", math.isclose(fsum(norm), 1.0) and math.isclose(norm[0], 1.0 / 6.0))
    check_raises("Normalize negative", ValueError, lambda: normalize_probabilities([1.0, -0.1]))
    check_raises("Normalize all zero", ValueError, lambda: normalize_probabilities([0.0, 0.0]))
    check_raises("Normalize bool", TypeError, lambda: normalize_probabilities([True, 1.0]))
    check_raises("Normalize huge int", ValueError, lambda: normalize_probabilities([10**400, 1]))
    check_raises("Normalize sum overflow", ValueError, lambda: normalize_probabilities([1e308, 1e308]))

    # 3. Greedy, Top-K, Top-P
    check("Greedy tie picks first", greedy_decode(["first", "second"], [2.0, 2.0]) == "first")
    k_toks, k_probs = top_k_filter(["a", "b", "c"], [0.2, 0.5, 0.3], 2)
    check("Top-K filter & norm", k_toks == ["b", "c"] and math.isclose(fsum(k_probs), 1.0))
    check_raises("Top-K bool", TypeError, lambda: top_k_filter(["a"], [1.0], True))
    check_raises("Top-K > candidates", ValueError, lambda: top_k_filter(["a"], [1.0], 2))

    p_toks, p_probs = top_p_filter(["a", "b", "c"], [0.1, 0.6, 0.3], 0.7)
    check("Top-P filter & norm", p_toks == ["b", "c"] and math.isclose(fsum(p_probs), 1.0))
    p_one, _ = top_p_filter(["a", "b", "c"], [0.7, 0.3, 0.0], 1.0)
    check("Top-P=1.0 skips 0-prob", p_one == ["a", "b"])
    check_raises("Top-P=0.0 rejected", ValueError, lambda: top_p_filter(["a"], [1.0], 0.0))
    check_raises("Top-P bool", TypeError, lambda: top_p_filter(["a"], [1.0], False))

    # 4. Stop sequences & max_tokens
    source_tokens = ["x", "y", "z"]
    check("Max tokens list truncation", apply_max_tokens(source_tokens, 2) == ["x", "y"])
    check("Max tokens does not mutate", source_tokens == ["x", "y", "z"])
    check("Max tokens tuple support", apply_max_tokens(("x", "y", "z"), 2) == ["x", "y"])
    check("Max tokens empty list", apply_max_tokens([], 2) == [])
    check_raises("Max tokens int element", TypeError, lambda: apply_max_tokens([1, 2], 1))
    check_raises("Max tokens bool element", TypeError, lambda: apply_max_tokens([True, "a"], 1))
    check_raises("Max tokens None element", TypeError, lambda: apply_max_tokens([None, "a"], 1))
    check_raises("Max tokens negative", ValueError, lambda: apply_max_tokens(["a"], -1))
    check_raises("Max tokens bool", TypeError, lambda: apply_max_tokens(["x"], True))
    stopped, matched = apply_stop_sequences("Answer: ok. END extra", ["END"])
    check("Stop sequence applied", stopped == "Answer: ok. " and matched == "END")
    check_raises("Empty stop str", ValueError, lambda: apply_stop_sequences("abc", [""]))
    max_len_stop = "!" * MAX_STOP_SEQUENCE_LENGTH
    check(
        "Stop seq length 1000 accepted",
        validate_stop_sequences([max_len_stop]) == (max_len_stop,),
    )
    check_raises(
        "Stop seq length 1001 rejected",
        ValueError,
        lambda: validate_stop_sequences(["!" * (MAX_STOP_SEQUENCE_LENGTH + 1)]),
    )
    check_raises(
        "Stop seq non-string rejected",
        TypeError,
        lambda: validate_stop_sequences([123]),  # type: ignore[list-item]
    )
    check(
        "Multiple valid stop seqs ok",
        validate_stop_sequences(["END", "STOP", "DONE"]) == ("END", "STOP", "DONE"),
    )

    # 5. Context window & offline simulator
    ok_ctx = check_context_window(10, 20, 50)
    over_ctx = check_context_window(40, 20, 50)
    check("Context window fits", ok_ctx["fits"] is True and ok_ctx["remaining_tokens"] == 20)
    check("Context window overflow", over_ctx["fits"] is False and over_ctx["remaining_tokens"] == -10)
    check_raises("Context bool", TypeError, lambda: check_context_window(True, 5, 100))

    sim1 = simulate_offline_response("Explain RAG", GenerationConfig(max_tokens=5), seed=42)
    sim2 = simulate_offline_response("Explain RAG", GenerationConfig(max_tokens=5), seed=42)
    check("Offline sim deterministic", sim1["output_text"] == sim2["output_text"])

    # Codex exact stop-sequence reproduction + boundary stop tests
    sim_codex = simulate_offline_response(
        "Explain RAG",
        GenerationConfig(temperature=0.0, max_tokens=3, stop_sequences=("LLM",)),
        seed=42,
    )
    check(
        "Sim stops immediately at LLM",
        sim_codex["generated_tokens"] == ["grounds", "LLM"]
        and "answers" not in sim_codex["generated_tokens"]  # type: ignore[operator]
        and sim_codex["output_text"] == "grounds "
        and sim_codex["matched_stop"] == "LLM",
    )
    sim_no_stop = simulate_offline_response(
        "Explain RAG",
        GenerationConfig(temperature=0.0, max_tokens=3, stop_sequences=("ZZZ",)),
        seed=42,
    )
    check(
        "Sim no stop reaches max_tokens",
        sim_no_stop["generated_tokens"] == ["grounds", "LLM", "answers"]
        and sim_no_stop["matched_stop"] is None,
    )
    sim_first = simulate_offline_response(
        "Explain RAG",
        GenerationConfig(temperature=0.0, max_tokens=3, stop_sequences=("grounds",)),
        seed=42,
    )
    check(
        "Sim stop on first token",
        sim_first["generated_tokens"] == ["grounds"]
        and sim_first["output_text"] == ""
        and sim_first["matched_stop"] == "grounds",
    )
    sim_final = simulate_offline_response(
        "Explain RAG",
        GenerationConfig(temperature=0.0, max_tokens=2, stop_sequences=("LLM",)),
        seed=42,
    )
    check(
        "Sim stop on final token",
        sim_final["generated_tokens"] == ["grounds", "LLM"]
        and sim_final["output_text"] == "grounds "
        and sim_final["matched_stop"] == "LLM",
    )
    sim_multi = simulate_offline_response(
        "Explain RAG",
        GenerationConfig(temperature=0.0, max_tokens=4, stop_sequences=("grounds LLM",)),
        seed=42,
    )
    check(
        "Sim multi-token stop sequence",
        sim_multi["generated_tokens"] == ["grounds", "LLM"]
        and sim_multi["output_text"] == ""
        and sim_multi["matched_stop"] == "grounds LLM",
    )
    sim_boundary = simulate_offline_response(
        "Explain RAG",
        GenerationConfig(temperature=0.0, max_tokens=5, stop_sequences=("nds LL",)),
        seed=42,
    )
    check(
        "Sim partial cross-token stop",
        sim_boundary["generated_tokens"] == ["grounds", "LLM"]
        and sim_boundary["output_text"] == "grou"
        and sim_boundary["matched_stop"] == "nds LL",
    )
    sim_multi_stops = simulate_offline_response(
        "Explain RAG",
        GenerationConfig(
            temperature=0.0,
            max_tokens=5,
            stop_sequences=("ZZZ", "answers", "LLM"),
        ),
        seed=42,
    )
    check(
        "Sim multiple stop sequences",
        sim_multi_stops["generated_tokens"] == ["grounds", "LLM"]
        and sim_multi_stops["output_text"] == "grounds "
        and sim_multi_stops["matched_stop"] == "LLM",
    )
    sim_empty_stops = simulate_offline_response(
        "Explain RAG",
        GenerationConfig(temperature=0.0, max_tokens=3, stop_sequences=()),
        seed=42,
    )
    check(
        "Sim empty stop_sequences",
        sim_empty_stops["generated_tokens"] == ["grounds", "LLM", "answers"]
        and sim_empty_stops["output_text"] == "grounds LLM answers"
        and sim_empty_stops["matched_stop"] is None,
    )
    sim_single_char = simulate_offline_response(
        "Explain RAG",
        GenerationConfig(temperature=0.0, max_tokens=10, stop_sequences=(".",)),
        seed=42,
    )
    check(
        "Sim single-char stop '.'",
        sim_single_char["matched_stop"] == "."
        and sim_single_char["generated_tokens"][-1] == "."  # type: ignore[index]
        and not str(sim_single_char["output_text"]).endswith("."),
    )
    sim_large_no_stop = simulate_offline_response(
        "Explain RAG",
        GenerationConfig(
            temperature=0.0,
            max_tokens=5000,
            context_window=10_000,
            stop_sequences=(),
        ),
        seed=42,
    )
    sim_large_with_stop = simulate_offline_response(
        "Explain RAG",
        GenerationConfig(
            temperature=0.0,
            max_tokens=5000,
            context_window=10_000,
            stop_sequences=("NEVER_MATCHES",),
        ),
        seed=42,
    )
    check(
        "Sim large 5000-tok matches",
        len(sim_large_no_stop["generated_tokens"]) == 5000  # type: ignore[arg-type]
        and len(sim_large_with_stop["generated_tokens"]) == 5000  # type: ignore[arg-type]
        and sim_large_no_stop["output_text"] == sim_large_with_stop["output_text"]
        and sim_large_with_stop["matched_stop"] is None,
    )
    sim_zero = simulate_offline_response(
        "Explain RAG",
        GenerationConfig(temperature=0.0, max_tokens=0, stop_sequences=("LLM",)),
        seed=42,
    )
    check(
        "Sim max_tokens=0 generates none",
        sim_zero["generated_tokens"] == []
        and sim_zero["output_text"] == ""
        and sim_zero["matched_stop"] is None,
    )

    check_raises(
        "Sim blocks ctx overflow",
        ValueError,
        lambda: simulate_offline_response("Explain RAG", GenerationConfig(max_tokens=4, context_window=4)),
    )

    # 6. GenerationConfig dataclass validation
    cfg = GenerationConfig()
    check("Default config valid", cfg.temperature == 0.7 and cfg.context_window == 256)
    check_raises("Config frozen", FrozenInstanceError, lambda: setattr(cfg, "top_k", 2))
    check_raises("Config max > context", ValueError, lambda: GenerationConfig(max_tokens=300, context_window=256))
    check_raises("Config huge int limit", ValueError, lambda: GenerationConfig(context_window=10**9))
    check_raises("Config NaN top_p", ValueError, lambda: GenerationConfig(top_p=float("nan")))
    check_raises("Config bad stop type", TypeError, lambda: GenerationConfig(stop_sequences="END"))  # type: ignore[arg-type]
    check_raises(
        "Config mixed valid+oversized stop",
        ValueError,
        lambda: GenerationConfig(stop_sequences=("END", "!" * (MAX_STOP_SEQUENCE_LENGTH + 1))),
    )

    total = passed + failed
    print(f"\nRegression Test Summary: {passed} passed, {failed} failed (total {total}).\n")
    return failed == 0


def main() -> int:
    """Entry point: supports `--test` for CI/verification or interactive menu."""
    if "--test" in sys.argv[1:]:
        return 0 if run_regression_tests() else 1
    run_playground_menu()
    return 0


if __name__ == "__main__":
    sys.exit(main())
