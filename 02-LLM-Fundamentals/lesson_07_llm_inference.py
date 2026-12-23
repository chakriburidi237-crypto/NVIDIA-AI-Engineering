"""NVIDIA AI Engineering - Module 02, Lesson 07: LLM Inference.

This beginner-friendly script teaches how Large Language Models (LLMs) generate
text during inference: forward propagation, autoregressive generation, greedy
decoding, temperature scaling, Top-K sampling, Top-P (nucleus) sampling,
KV caching, inference optimizations (batching, quantization, latency), and
NVIDIA inference technologies (TensorRT-LLM and NVIDIA NIM).

IMPORTANT DISCLAIMER:
Everything in this file is a small, standard-library educational simulator.
Manually defined vocabularies and logits are for learning only -- this script
does NOT load, run, or represent a real trained LLM.
"""

import math
from math import fsum
import random


# ============================================================
# Section 1: LLM Inference Overview (Training vs. Inference)
# ============================================================


def explain_inference_overview() -> None:
    """Explain what LLM inference is and how it differs from training."""
    print("--- Section 1: What Is LLM Inference? ---")
    print("1. Training vs. Inference:")
    print("   - Training  : Adjusts model weights using loss + backpropagation.")
    print("   - Inference : Freezes the trained weights and runs forward propagation")
    print("                 only to generate predictions for new prompts.")
    print("2. Autoregressive Generation:")
    print("   - The model reads the prompt -> produces logits for the next token")
    print("     -> selects 1 token -> appends it -> repeats one token at a time.")
    print("3. Optimization Concepts:")
    print("   - Latency      : Time to first token (TTFT) and time per output token.")
    print("   - Batching     : Grouping multiple requests together to use GPU cores well.")
    print("   - Quantization : Storing weights in lower precision (e.g., FP8/INT4)")
    print("                    to reduce VRAM usage and speed up memory bandwidth.")
    print("Note: All scores below are hand-crafted toy logits, NOT a real LLM.\n")


# ============================================================
# Section 2: Input Validation Helpers
# ============================================================


def validate_finite_number(value: object, name: str = "value") -> float:
    """Validate that value is a finite int or float (rejecting bool, NaN, inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float (not bool or text).")
    try:
        number = float(value)
    except OverflowError as err:
        raise ValueError(f"{name} is too large to represent as a finite float.") from err
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number (not NaN or infinity).")
    return number


def validate_positive_int(value: object, name: str = "value") -> int:
    """Validate that value is a strictly positive integer (rejecting bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer (not bool).")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer (> 0).")
    return value


def validate_vector(vector: object, name: str = "vector") -> list[float]:
    """Validate that vector is a non-empty sequence of finite numbers."""
    if not isinstance(vector, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of numbers.")
    if len(vector) == 0:
        raise ValueError(f"{name} cannot be empty.")
    return [validate_finite_number(item, f"{name}[{idx}]") for idx, item in enumerate(vector)]


def validate_logits(
    tokens: object,
    logits: object,
) -> tuple[list[str], list[float]]:
    """Validate matching non-empty token names and finite numeric scores."""
    if not isinstance(tokens, (list, tuple)):
        raise TypeError("tokens must be a list or tuple of strings.")
    if len(tokens) == 0:
        raise ValueError("tokens cannot be empty.")

    validated_tokens: list[str] = []
    for idx, token in enumerate(tokens):
        if not isinstance(token, str):
            raise TypeError(f"tokens[{idx}] must be a string.")
        if not token.strip():
            raise ValueError(f"tokens[{idx}] cannot be empty or blank.")
        validated_tokens.append(token)

    validated_logits = validate_vector(logits, "logits")
    if len(validated_tokens) != len(validated_logits):
        raise ValueError(
            f"tokens and logits must have the same length "
            f"({len(validated_tokens)} != {len(validated_logits)})."
        )
    return validated_tokens, validated_logits


def validate_probabilities(
    tokens: object,
    probs: object,
) -> tuple[list[str], list[float]]:
    """Validate matching tokens and a normalized probability distribution."""
    validated_tokens, validated_probs = validate_logits(tokens, probs)
    for idx, prob in enumerate(validated_probs):
        if prob < 0.0 or prob > 1.0:
            raise ValueError(f"probs[{idx}] must be between 0.0 and 1.0.")

    prob_sum = fsum(validated_probs)
    if not math.isclose(prob_sum, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(
            f"Probabilities must sum to approximately 1.0 (got {prob_sum:.6f})."
        )
    return validated_tokens, validated_probs


def normalize_probabilities(probs: list[float]) -> list[float]:
    """Normalize positive finite weights so they sum cleanly to 1.0."""
    total = fsum(probs)
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("Filtered probability sum must be finite and greater than 0.")
    return [p / total for p in probs]


# ============================================================
# Section 3: Numerically Stable Softmax & Decoding Strategies
# ============================================================


def softmax(logits: object) -> list[float]:
    """Convert finite logits into probabilities summing to 1.0 without overflow."""
    vals = validate_vector(logits, "logits")
    max_logit = max(vals)

    # Subtracting max_logit keeps exponents <= 0.0 so exp() never overflows.
    # Extreme negative shifts underflow safely to 0.0 via math.exp(-inf).
    exponentials = [math.exp(val - max_logit) for val in vals]
    total_exp = fsum(exponentials)
    if total_exp <= 0.0 or not math.isfinite(total_exp):
        raise ValueError("Softmax normalization failed due to invalid exponential sum.")

    probs = [exp_val / total_exp for exp_val in exponentials]
    for prob in probs:
        if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
            raise ValueError("Softmax produced an invalid probability.")
    return probs


def greedy_decode(tokens: object, scores: object) -> str:
    """Select the token with the highest score (first occurrence on ties)."""
    valid_tokens, valid_scores = validate_logits(tokens, scores)
    best_index = 0
    best_score = valid_scores[0]
    for idx in range(1, len(valid_scores)):
        # Strict '>' preserves the first occurrence when scores are tied
        if valid_scores[idx] > best_score:
            best_score = valid_scores[idx]
            best_index = idx
    return valid_tokens[best_index]


def apply_temperature(logits: object, temperature: object = 1.0) -> list[float]:
    """Scale logits by temperature (> 0).

    Lower temperature (< 1.0) sharpens differences so high-scoring tokens dominate
    (more focused outputs). Higher temperature (> 1.0) flattens differences
    (more varied outputs, without guaranteeing creativity or correctness).
    """
    vals = validate_vector(logits, "logits")
    temp = validate_finite_number(temperature, "temperature")
    if temp <= 0.0:
        raise ValueError("temperature must be strictly greater than 0.")

    scaled: list[float] = []
    for val in vals:
        try:
            scaled_val = val / temp
        except OverflowError as err:
            raise ValueError("Temperature scaling overflowed.") from err
        if not math.isfinite(scaled_val):
            raise ValueError("Temperature scaling overflowed to infinity.")
        scaled.append(scaled_val)
    return scaled


def top_k_filter(
    tokens: object,
    probs: object,
    k: object,
) -> tuple[list[str], list[float]]:
    """Keep the K highest-probability tokens (stable tie order) and normalize."""
    valid_tokens, valid_probs = validate_probabilities(tokens, probs)
    k_val = validate_positive_int(k, "k")
    if k_val > len(valid_tokens):
        raise ValueError(
            f"k ({k_val}) cannot exceed vocabulary size ({len(valid_tokens)})."
        )

    # Sort by (-probability, original_index) for deterministic tie handling
    ranked_indices = sorted(
        range(len(valid_probs)),
        key=lambda idx: (-valid_probs[idx], idx),
    )[:k_val]

    kept_tokens = [valid_tokens[idx] for idx in ranked_indices]
    kept_probs = [valid_probs[idx] for idx in ranked_indices]
    return kept_tokens, normalize_probabilities(kept_probs)


def top_p_filter(
    tokens: object,
    probs: object,
    p: object,
) -> tuple[list[str], list[float]]:
    """Keep the smallest set of top tokens whose cumulative prob reaches >= p.

    Difference from Top-K:
    - Top-K always keeps a fixed count K of tokens.
    - Top-P (nucleus sampling) adapts the count dynamically based on confidence:
      few tokens when one token is very likely, more tokens when uncertain.
    """
    valid_tokens, valid_probs = validate_probabilities(tokens, probs)
    p_val = validate_finite_number(p, "p")
    if p_val <= 0.0 or p_val > 1.0:
        raise ValueError("p must be in the interval (0, 1].")

    ranked_indices = sorted(
        range(len(valid_probs)),
        key=lambda idx: (-valid_probs[idx], idx),
    )

    kept_tokens: list[str] = []
    kept_probs: list[float] = []
    for idx in ranked_indices:
        # Exclude zero-probability candidates once at least one token is kept
        if valid_probs[idx] == 0.0 and len(kept_tokens) > 0:
            break
        kept_tokens.append(valid_tokens[idx])
        kept_probs.append(valid_probs[idx])
        # Always retain at least one token; stop once cumulative >= p
        if fsum(kept_probs) >= p_val:
            break

    return kept_tokens, normalize_probabilities(kept_probs)


def sample_token(
    tokens: object,
    probs: object,
    rng: random.Random,
) -> str:
    """Sample one token according to the given probability distribution."""
    if not isinstance(rng, random.Random):
        raise TypeError("rng must be an instance of random.Random.")
    valid_tokens, valid_probs = validate_probabilities(tokens, probs)

    threshold = rng.random()
    for idx, token in enumerate(valid_tokens):
        # Use math.fsum() for accurate cumulative probability prefixes
        if threshold < fsum(valid_probs[: idx + 1]):
            return token
    return valid_tokens[-1]


# ============================================================
# Section 4: Toy Autoregressive Token Generation Simulation
# ============================================================

TOY_VOCAB = ["ai", "models", "use", "attention", "efficiently", "."]

# Hand-crafted next-token logit rows keyed by the previous token (toy simulator only)
TOY_LOGIT_TABLE: dict[str, list[float]] = {
    "ai": [0.2, 3.2, 1.4, 0.8, 0.3, -1.0],
    "models": [0.1, 0.3, 3.0, 1.5, 0.9, -0.5],
    "use": [0.5, 0.4, 0.2, 3.1, 1.6, -0.8],
    "attention": [0.2, 0.3, 0.4, 0.1, 2.9, 1.8],
    "efficiently": [0.1, 0.2, 0.2, 0.3, 0.1, 3.4],
}
DEFAULT_LOGITS = [1.0, 1.2, 1.1, 1.3, 0.9, 0.8]


def generate_tokens(
    prompt_tokens: list[str],
    num_steps: int,
    strategy: str = "greedy",
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int = 42,
) -> list[str]:
    """Run a short toy autoregressive generation loop with fixed-seed control.

    Explicitly supplied sampling parameters (temperature, top_k, top_p) are
    always validated regardless of strategy. Valid top_k and top_p values are
    ignored when strategy='greedy'.
    """
    if not isinstance(prompt_tokens, (list, tuple)):
        raise TypeError("prompt_tokens must be a list or tuple of strings.")
    if len(prompt_tokens) == 0:
        raise ValueError("prompt_tokens cannot be empty.")
    for idx, tok in enumerate(prompt_tokens):
        if not isinstance(tok, str):
            raise TypeError(f"prompt_tokens[{idx}] must be a string.")
        if not tok.strip():
            raise ValueError(f"prompt_tokens[{idx}] cannot be empty or blank.")

    steps = validate_positive_int(num_steps, "num_steps")
    if strategy not in ("greedy", "sample"):
        raise ValueError("strategy must be 'greedy' or 'sample'.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")

    # Validate temperature, top_k, and top_p up front even in greedy mode
    temp_val = validate_finite_number(temperature, "temperature")
    if temp_val <= 0.0:
        raise ValueError("temperature must be strictly greater than 0.")

    if top_k is not None:
        k_val = validate_positive_int(top_k, "k")
        if k_val > len(TOY_VOCAB):
            raise ValueError(
                f"k ({k_val}) cannot exceed vocabulary size ({len(TOY_VOCAB)})."
            )

    if top_p is not None:
        p_val = validate_finite_number(top_p, "p")
        if p_val <= 0.0 or p_val > 1.0:
            raise ValueError("p must be in the interval (0, 1].")

    rng = random.Random(seed)
    sequence = list(prompt_tokens)

    for _ in range(steps):
        last_token = sequence[-1].lower()
        raw_logits = TOY_LOGIT_TABLE.get(last_token, DEFAULT_LOGITS)
        scaled_logits = apply_temperature(raw_logits, temperature=temp_val)
        probs = softmax(scaled_logits)

        candidate_tokens = list(TOY_VOCAB)
        candidate_probs = list(probs)

        if strategy == "greedy":
            next_token = greedy_decode(candidate_tokens, candidate_probs)
        else:
            if top_k is not None:
                candidate_tokens, candidate_probs = top_k_filter(
                    candidate_tokens, candidate_probs, top_k
                )
            if top_p is not None:
                candidate_tokens, candidate_probs = top_p_filter(
                    candidate_tokens, candidate_probs, top_p
                )
            next_token = sample_token(candidate_tokens, candidate_probs, rng)

        sequence.append(next_token)

    return sequence


def demonstrate_decoding_and_generation() -> None:
    """Demonstrate greedy, temperature, Top-K, Top-P, and autoregressive loops."""
    print("--- Section 2-7: Decoding Strategies & Toy Generation Simulator ---")
    print("Note: Uses a tiny 6-token toy table (NOT a real trained LLM).\n")

    sample_logits = [0.2, 3.0, 1.8, 0.9, 0.4, -0.5]
    base_probs = softmax(sample_logits)
    print(f"Vocabulary:   {TOY_VOCAB}")
    print(f"Raw logits:   {sample_logits}")
    print(f"Softmax (T=1):{[round(p, 4) for p in base_probs]}")
    print(f"Greedy pick:  '{greedy_decode(TOY_VOCAB, sample_logits)}'")

    low_temp_probs = softmax(apply_temperature(sample_logits, temperature=0.5))
    high_temp_probs = softmax(apply_temperature(sample_logits, temperature=1.8))
    print(f"Temp=0.5:     {[round(p, 4) for p in low_temp_probs]} (sharper)")
    print(f"Temp=1.8:     {[round(p, 4) for p in high_temp_probs]} (flatter)")

    k_tokens, k_probs = top_k_filter(TOY_VOCAB, base_probs, k=3)
    print(f"Top-K (K=3):  {list(zip(k_tokens, [round(p, 4) for p in k_probs]))}")

    p_tokens, p_probs = top_p_filter(TOY_VOCAB, base_probs, p=0.85)
    print(f"Top-P (P=.85):{list(zip(p_tokens, [round(x, 4) for x in p_probs]))}\n")

    prompt = ["ai"]
    print("Autoregressive toy sequences (5 generated tokens, seed=42):")
    print(f"  Greedy:          {generate_tokens(prompt, 5, strategy='greedy')}")
    print(f"  Temp=0.7:        {generate_tokens(prompt, 5, strategy='sample', temperature=0.7, seed=42)}")
    print(f"  Top-K (K=2):     {generate_tokens(prompt, 5, strategy='sample', top_k=2, seed=42)}")
    print(f"  Top-P (P=0.85):  {generate_tokens(prompt, 5, strategy='sample', top_p=0.85, seed=42)}\n")


# ============================================================
# Section 5: KV Cache Explanation & Illustrative Comparison
# ============================================================


def demonstrate_kv_cache() -> None:
    """Illustrate why KV caching avoids recomputing past Keys and Values."""
    print("--- Section 8: KV Cache Efficiency (Simplified Decode-Only Illustration) ---")
    print("Note: This is a simplified decode-only step counter (prompt prefill is")
    print("excluded). It counts K/V computation steps, NOT actual GPU operations,")
    print("execution time, or measured latency, and is NOT a real Transformer cache.\n")

    total_tokens = 5
    recomputed_ops = 0
    cached_ops = 0

    for step in range(1, total_tokens + 1):
        # Without KV cache: recompute K/V for all 'step' tokens at each decode step
        recomputed_ops += step
        # With KV cache: compute K/V only for the 1 newly generated token
        cached_ops += 1

    print(f"For {total_tokens} decoded token steps (excluding prefill):")
    print(f"  Without KV cache -> {recomputed_ops} K/V computation steps (grows ~N^2)")
    print(f"  With KV cache    -> {cached_ops} newly generated token K/V steps (grows ~N)")
    print("Real Transformer inference has additional paging, layout, and memory details.")
    print("Memory trade-off: KV cache saves compute, but stores past Keys/Values in VRAM.\n")


# ============================================================
# Section 6: NVIDIA Inference Technologies & NVIDIA NIM
# ============================================================


def explain_nvidia_inference() -> None:
    """Explain NVIDIA GPU inference, TensorRT-LLM, NVIDIA NIM, and APIs."""
    print("--- Section 9: NVIDIA Inference Technologies ---")
    print("1. NVIDIA GPU Inference:")
    print("   - Uses parallel Tensor Cores to run matrix math quickly.")
    print("2. TensorRT-LLM:")
    print("   - NVIDIA's open-source library for optimizing LLM inference with")
    print("     kernel fusion, in-flight batching, KV caching, and FP8/INT4 quantization.")
    print("3. NVIDIA NIM (NVIDIA Inference Microservices):")
    print("   - Packages optimized models as microservices exposing inference")
    print("     endpoints, including OpenAI-compatible API interfaces (e.g., /v1/chat/completions).")
    print("   - Hosted NIM services commonly require an API key or credentials, while")
    print("     self-hosted deployments may use authentication configured by your environment.")
    print("   - No network requests or API credentials are used in this offline lesson.\n")


# ============================================================
# Section 7: Built-in Verification Tests
# ============================================================


def run_verification_tests() -> None:
    """Run unit-style checks for all inference functions and edge cases."""
    print("--- Section 10: Verification Tests ---")
    passed = 0
    total = 0

    def check(label: str, condition: bool) -> None:
        nonlocal passed, total
        total += 1
        if condition:
            passed += 1
            print(f"  [PASS] {label}")
        else:
            print(f"  [FAIL] {label}")
            raise AssertionError(f"Verification failed: {label}")

    def check_raises(label: str, expected_exc: type[Exception], fn: object) -> None:
        nonlocal passed, total
        total += 1
        try:
            fn()  # type: ignore[operator]
        except expected_exc as err:
            passed += 1
            print(f"  [PASS] {label:<24} -> {type(err).__name__}: {err}")
        except Exception as err:
            print(
                f"  [FAIL] {label:<24} -> Expected {expected_exc.__name__}, "
                f"got {type(err).__name__}: {err}"
            )
            raise AssertionError(f"Wrong exception for {label}") from err
        else:
            print(f"  [FAIL] {label:<24} -> Did not raise {expected_exc.__name__}")
            raise AssertionError(f"No exception raised for {label}")

    # Normal & extreme softmax checks
    probs = softmax([1.0, 2.0, 3.0])
    check("Normal softmax sum ~= 1.0", math.isclose(fsum(probs), 1.0, rel_tol=1e-12))

    ext_probs = softmax([-1e308, 1e308])
    check(
        "Extreme logits [-1e308, 1e308]",
        math.isclose(fsum(ext_probs), 1.0, rel_tol=1e-12)
        and math.isclose(ext_probs[0], 0.0, abs_tol=1e-12)
        and math.isclose(ext_probs[1], 1.0, abs_tol=1e-12),
    )

    # Greedy decoding & tie handling
    check("Greedy decoding", greedy_decode(["a", "b", "c"], [0.1, 2.5, 1.2]) == "b")
    check("Greedy tie -> first token", greedy_decode(["first", "second"], [1.5, 1.5]) == "first")

    # Top-K filtering & normalization
    k_toks, k_probs = top_k_filter(["a", "b", "c"], [0.1, 0.6, 0.3], k=2)
    check(
        "Top-K (k=2) filter & norm",
        k_toks == ["b", "c"] and math.isclose(fsum(k_probs), 1.0, rel_tol=1e-12),
    )

    # Top-P filtering & normalization (including p=1.0, small P, ties, zeros)
    p_toks, p_probs = top_p_filter(["a", "b", "c"], [0.1, 0.6, 0.3], p=0.75)
    check(
        "Top-P (p=0.75) filter & norm",
        p_toks == ["b", "c"] and math.isclose(fsum(p_probs), 1.0, rel_tol=1e-12),
    )
    p1_toks, p1_probs = top_p_filter(["a", "b", "c"], [0.6, 0.4, 0.0], p=1.0)
    check(
        "Top-P (p=1.0) keeps positive",
        p1_toks == ["a", "b"] and math.isclose(fsum(p1_probs), 1.0, rel_tol=1e-12),
    )
    psmall_toks, psmall_probs = top_p_filter(["a", "b"], [0.8, 0.2], p=1e-6)
    check(
        "Top-P small P keeps >=1 token",
        psmall_toks == ["a"] and math.isclose(psmall_probs[0], 1.0, rel_tol=1e-12),
    )
    ptie_toks, ptie_probs = top_p_filter(["first", "second", "third"], [0.4, 0.4, 0.2], p=0.5)
    check(
        "Top-P equal-prob tie order",
        ptie_toks == ["first", "second"] and math.isclose(fsum(ptie_probs), 1.0, rel_tol=1e-12),
    )

    # Temperature small positive acceptance
    small_temp_scaled = apply_temperature([0.1, 0.2], temperature=1e-10)
    small_temp_probs = softmax(small_temp_scaled)
    check(
        "Small positive temp accepted",
        math.isclose(fsum(small_temp_probs), 1.0, rel_tol=1e-12),
    )

    # Greedy generation with valid sampling settings & determinism
    g1 = generate_tokens(["ai"], 4, strategy="greedy", top_k=2, top_p=0.8)
    g2 = generate_tokens(["ai"], 4, strategy="greedy", top_k=2, top_p=0.8)
    check("Greedy deterministic + valid args", g1 == g2 and len(g1) == 5)

    # Fixed-seed reproducibility, output length & input prob list non-mutation
    seq1 = generate_tokens(["ai"], 4, strategy="sample", temperature=0.9, top_k=3, seed=7)
    seq2 = generate_tokens(["ai"], 4, strategy="sample", temperature=0.9, top_k=3, seed=7)
    check("Fixed-seed reproducibility", seq1 == seq2)
    check("Autoregressive output length", len(seq1) == 5)

    original_probs = [0.2, 0.5, 0.3]
    snapshot_probs = list(original_probs)
    _ = sample_token(["x", "y", "z"], original_probs, random.Random(1))
    check("Input probs not mutated", original_probs == snapshot_probs)

    # Exact exception checks
    check_raises("Empty logits", ValueError, lambda: softmax([]))
    check_raises("Empty tokens", ValueError, lambda: greedy_decode([], [1.0]))
    check_raises("Blank token name", ValueError, lambda: greedy_decode(["  "], [1.0]))
    check_raises("Non-numeric logit", TypeError, lambda: softmax(["bad", 1.0]))
    check_raises("Bool in logits", TypeError, lambda: softmax([True, 1.0]))
    check_raises("NaN in logits", ValueError, lambda: softmax([float("nan"), 1.0]))
    check_raises("Inf in logits", ValueError, lambda: softmax([float("inf"), 1.0]))
    check_raises("Huge int in logits", ValueError, lambda: softmax([10**400, 1]))
    check_raises("Zero temperature", ValueError, lambda: apply_temperature([1.0], 0.0))
    check_raises("Bool temperature", TypeError, lambda: apply_temperature([1.0], True))
    check_raises("Temp overflow", ValueError, lambda: apply_temperature([1e308], 1e-10))
    check_raises("Bool K in top_k", TypeError, lambda: top_k_filter(["a"], [1.0], True))
    check_raises("K > vocab size", ValueError, lambda: top_k_filter(["a", "b"], [0.5, 0.5], 3))
    check_raises("Zero P in top_p", ValueError, lambda: top_p_filter(["a"], [1.0], 0.0))
    check_raises("P > 1 in top_p", ValueError, lambda: top_p_filter(["a"], [1.0], 1.5))
    check_raises("Greedy top_k=0", ValueError, lambda: generate_tokens(["ai"], 2, strategy="greedy", top_k=0))
    check_raises("Greedy top_p=0", ValueError, lambda: generate_tokens(["ai"], 2, strategy="greedy", top_p=0.0))
    check_raises("Greedy top_k=True", TypeError, lambda: generate_tokens(["ai"], 2, strategy="greedy", top_k=True))  # type: ignore[arg-type]
    check_raises("Prompt non-sequence", TypeError, lambda: generate_tokens("ai", 2))  # type: ignore[arg-type]
    check_raises("Prompt empty", ValueError, lambda: generate_tokens([], 2))
    check_raises("Prompt non-str tok", TypeError, lambda: generate_tokens([123], 2))  # type: ignore[list-item]
    check_raises("Prompt blank tok", ValueError, lambda: generate_tokens(["   "], 2))

    print(f"\nOverall Verification Summary: {passed} / {total} tests passed.\n")


def main() -> None:
    """Run all Lesson 07 LLM inference explanations, demos, and tests."""
    print("============================================================")
    print("LESSON 07: LLM INFERENCE")
    print("============================================================\n")

    explain_inference_overview()
    demonstrate_decoding_and_generation()
    demonstrate_kv_cache()
    explain_nvidia_inference()
    run_verification_tests()


if __name__ == "__main__":
    main()
