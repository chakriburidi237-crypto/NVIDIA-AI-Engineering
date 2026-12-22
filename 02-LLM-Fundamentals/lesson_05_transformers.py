# NVIDIA AI Engineering
# Module 02 - LLM Fundamentals
# Lesson 05: Transformer Architecture and Self-Attention

import math
from math import fsum


# ============================================================
# Section 1: Introduction to Transformers
# ============================================================
# A Transformer is a neural network architecture introduced in 2017
# ("Attention Is All You Need") that powers modern LLMs such as GPT,
# Llama, and Nemotron.
#
# Why were Transformers introduced?
# Older sequence models like RNNs (Recurrent Neural Networks) and LSTMs
# read text strictly one token at a time from left to right:
#   1. Sequential bottleneck: token 10 cannot be processed until token 9
#      finishes, making GPU parallelization slow.
#   2. Long-range dependencies: information from early words fades or
#      suffers from vanishing gradients over long paragraphs.
#
# How Transformers solve this:
#   - Parallel processing: all prompt tokens are processed together in
#     matrix operations (ideal for GPUs).
#   - Direct long-range links: self-attention lets any token directly
#     compare itself with earlier tokens in one step, regardless of distance.


def explain_transformers_intro() -> None:
    """Print an accessible comparison between RNNs/LSTMs and Transformers."""
    print("--- Section 1: Introduction to Transformers ---")
    print("1. RNNs/LSTMs process tokens one-by-one (sequential), which slows down")
    print("   training on GPUs and makes long-range context harder to preserve.")
    print("2. Transformers process all prompt tokens in parallel using self-attention.")
    print("3. Self-attention connects distant related words directly in one step.")
    print(
        "Note: All matrices, vectors, and attention heads in this lesson are small\n"
        "manual examples for learning -- they are NOT from a trained model.\n"
    )


# ============================================================
# Section 2: Transformer Architecture Overview
# ============================================================


def explain_transformer_architecture() -> None:
    """Explain encoder/decoder variants and GPT-style decoder-only blocks."""
    print("--- Section 2: Transformer Architecture ---")
    print("Three main Transformer families:")
    print("  1. Encoder-only (e.g., BERT): reads full text bidirectionally for")
    print("     classification, search embeddings, and understanding.")
    print("  2. Encoder-Decoder (e.g., T5): encoder reads input; decoder generates")
    print("     output (common in translation and summarization).")
    print("  3. Decoder-only (e.g., GPT, Llama, Nemotron): generates text one token")
    print("     at a time using causal self-attention.")
    print("\nInside a GPT-style Decoder-Only Block:")
    print("  - Causal Self-Attention : mixes context from earlier tokens.")
    print("  - Feed-Forward Network  : transforms each token vector independently.")
    print("  - Residual Connections  : 'x + sublayer(x)' shortcuts keep gradients healthy.")
    print("  - Layer Normalization   : stabilizes numbers across features in each layer.\n")


# ============================================================
# Section 3 & 4: Self-Attention Fundamentals & Python Implementation
# ============================================================
# Every token embedding is projected into three vectors:
#   - Query (Q): what information this token is looking for.
#   - Key   (K): what label/topic each token advertises.
#   - Value (V): the actual content passed forward when a key matches.
#
# Scaled Dot-Product Attention formula:
#   scores  = (Q @ K^T) / sqrt(d_k)
#   weights = softmax(scores)          (rows sum to 1.0)
#   output  = weights @ V              (weighted sum of Value vectors)
#
# Dividing by sqrt(d_k) prevents large dot products from pushing softmax
# into flat saturation regions where gradients become tiny.


def validate_finite_number(value: object, name: str = "value") -> float:
    """Validate that value is a finite int/float (rejecting bool, NaN, inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float (not bool or text).")
    try:
        number = float(value)
    except OverflowError as err:
        raise ValueError(f"{name} is too large to represent as a finite float.") from err
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number (not NaN or infinity).")
    return number


def validate_vector(vector: object, name: str = "vector") -> list[float]:
    """Validate that vector is a non-empty list/tuple of finite numbers."""
    if not isinstance(vector, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of numbers.")
    if len(vector) == 0:
        raise ValueError(f"{name} cannot be empty.")
    return [validate_finite_number(item, f"{name}[{idx}]") for idx, item in enumerate(vector)]


def validate_matrix(matrix: object, name: str = "matrix") -> list[list[float]]:
    """Validate that matrix is a non-empty rectangular 2D list/tuple of finite numbers."""
    if not isinstance(matrix, (list, tuple)):
        raise TypeError(f"{name} must be a 2D list or tuple.")
    if len(matrix) == 0:
        raise ValueError(f"{name} cannot be empty.")

    validated_rows: list[list[float]] = []
    expected_cols: int | None = None

    for row_idx, row in enumerate(matrix):
        validated_row = validate_vector(row, f"{name}[{row_idx}]")
        if expected_cols is None:
            expected_cols = len(validated_row)
        elif len(validated_row) != expected_cols:
            raise ValueError(
                f"{name} must be rectangular (row {row_idx} has {len(validated_row)} "
                f"columns, expected {expected_cols})."
            )
        validated_rows.append(validated_row)

    return validated_rows


def dot_product(vector_a: object, vector_b: object) -> float:
    """Compute the dot product of two equal-length vectors using math.fsum()."""
    vec_a = validate_vector(vector_a, "vector_a")
    vec_b = validate_vector(vector_b, "vector_b")

    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector lengths must match ({len(vec_a)} != {len(vec_b)})."
        )

    products: list[float] = []
    for a, b in zip(vec_a, vec_b):
        try:
            prod = a * b
        except OverflowError as err:
            raise ValueError("Dot product multiplication overflowed.") from err
        if not math.isfinite(prod):
            raise ValueError("Dot product multiplication overflowed to infinity.")
        products.append(prod)

    try:
        result = fsum(products)
    except OverflowError as err:
        raise ValueError("Dot product summation overflowed.") from err

    if not math.isfinite(result):
        raise ValueError("Dot product overflowed to infinity.")
    return result


def transpose_matrix(matrix: object) -> list[list[float]]:
    """Return the transpose of a valid 2D matrix (rows become columns)."""
    mat = validate_matrix(matrix, "matrix")
    num_rows = len(mat)
    num_cols = len(mat[0])
    return [[mat[row][col] for row in range(num_rows)] for col in range(num_cols)]


def softmax(scores: object) -> list[float]:
    """Compute numerically stable softmax probabilities that sum to 1.0.

    Subtracting max(scores) shifts the largest exponent to 0.0 so exp(shifted)
    is always in [0.0, 1.0] and never overflows even for huge finite inputs.
    """
    vals = validate_vector(scores, "scores")
    max_score = max(vals)

    exponentials: list[float] = []
    for score in vals:
        # score <= max_score, so shifted <= 0.0 (exp(shifted) is in [0.0, 1.0]).
        # If score - max_score underflows to -inf (e.g., -1e308 - 1e308),
        # math.exp(-inf) safely returns 0.0 without raising OverflowError.
        shifted = score - max_score
        exponentials.append(math.exp(shifted))

    total_exp = fsum(exponentials)
    if total_exp == 0.0 or not math.isfinite(total_exp):
        raise ValueError("Softmax normalization failed due to invalid exponential sum.")

    return [exp_val / total_exp for exp_val in exponentials]


def create_causal_mask(seq_len: int) -> list[list[bool]]:
    """Create a lower-triangular causal mask (True = allowed, False = future blocked)."""
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0:
        raise ValueError("seq_len must be a positive integer.")
    return [[col <= row for col in range(seq_len)] for row in range(seq_len)]


def scaled_dot_product_attention(
    queries: object,
    keys: object,
    values: object,
    mask: object = None,
) -> dict[str, list[list[float]]]:
    """Compute scaled dot-product attention with optional boolean mask.

    Args:
        queries: Matrix of shape (seq_len_q, d_k).
        keys:    Matrix of shape (seq_len_k, d_k).
        values:  Matrix of shape (seq_len_k, d_v).
        mask:    Optional 2D boolean matrix (seq_len_q, seq_len_k) where
                 True allows attention and False forces probability 0.0.

    Returns:
        Dictionary with 'scores', 'weights', and 'output' matrices.
    """
    q_mat = validate_matrix(queries, "queries")
    k_mat = validate_matrix(keys, "keys")
    v_mat = validate_matrix(values, "values")

    seq_len_q = len(q_mat)
    d_k = len(q_mat[0])
    seq_len_k = len(k_mat)
    d_k_keys = len(k_mat[0])
    seq_len_v = len(v_mat)
    d_v = len(v_mat[0])

    if d_k != d_k_keys:
        raise ValueError(
            f"Query and Key feature dimensions must match ({d_k} != {d_k_keys})."
        )
    if seq_len_k != seq_len_v:
        raise ValueError(
            f"Key and Value sequence lengths must match ({seq_len_k} != {seq_len_v})."
        )

    validated_mask: list[list[bool]] | None = None
    if mask is not None:
        if not isinstance(mask, (list, tuple)) or len(mask) != seq_len_q:
            raise ValueError(f"mask must have {seq_len_q} row(s).")
        validated_mask = []
        for row_idx, row in enumerate(mask):
            if not isinstance(row, (list, tuple)) or len(row) != seq_len_k:
                raise ValueError(f"mask[{row_idx}] must have {seq_len_k} column(s).")
            if not all(isinstance(cell, bool) for cell in row):
                raise TypeError("mask entries must be booleans (True or False).")
            if not any(row):
                raise ValueError(f"mask[{row_idx}] must allow at least one token (True).")
            validated_mask.append(list(row))

    # Transpose K -> K^T (d_k x seq_len_k) to show Q @ K^T clearly
    k_transposed = transpose_matrix(k_mat)
    scale_factor = math.sqrt(d_k)

    raw_scores_matrix: list[list[float]] = []
    weights_matrix: list[list[float]] = []

    for q_idx, q_vec in enumerate(q_mat):
        row_scores: list[float] = []
        for k_idx in range(seq_len_k):
            k_vec = [k_transposed[dim][k_idx] for dim in range(d_k)]
            row_scores.append(dot_product(q_vec, k_vec) / scale_factor)
        raw_scores_matrix.append(row_scores)

        if validated_mask is None:
            weights_matrix.append(softmax(row_scores))
        else:
            # Compute softmax only across unmasked positions; masked positions get exact 0.0
            allowed_indices = [idx for idx, allowed in enumerate(validated_mask[q_idx]) if allowed]
            allowed_scores = [row_scores[idx] for idx in allowed_indices]
            allowed_probs = softmax(allowed_scores)

            row_weights = [0.0] * seq_len_k
            for idx, prob in zip(allowed_indices, allowed_probs):
                row_weights[idx] = prob
            weights_matrix.append(row_weights)

    # Output = weights @ V (shape: seq_len_q x d_v)
    v_transposed = transpose_matrix(v_mat)
    output_matrix: list[list[float]] = []
    for row_weights in weights_matrix:
        out_row = [dot_product(row_weights, v_col) for v_col in v_transposed]
        output_matrix.append(out_row)

    return {
        "scores": raw_scores_matrix,
        "weights": weights_matrix,
        "output": output_matrix,
    }


def format_matrix(matrix: list[list[float]], precision: int = 4) -> list[str]:
    """Format a 2D float matrix into clean aligned strings."""
    return [
        "[" + ", ".join(f"{val:7.{precision}f}" for val in row) + "]"
        for row in matrix
    ]


# ============================================================
# Section 5 & 6: Practical Self-Attention & Causal Masking Demo
# ============================================================


def demonstrate_self_attention_and_causal_mask() -> None:
    """Demonstrate unmasked vs. causally masked self-attention on 3 tokens."""
    print("--- Section 5: Practical Self-Attention (3 Illustrative Tokens) ---")
    print("Tokens: ['AI', 'learns', 'fast'] (manual Q, K, V -- NOT a trained model)\n")

    tokens = ["AI", "learns", "fast"]
    q_mat = [
        [1.0, 0.2],   # 'AI'
        [0.4, 1.0],   # 'learns'
        [0.2, 0.9],   # 'fast'
    ]
    k_mat = [
        [1.0, 0.1],   # 'AI'
        [0.5, 1.0],   # 'learns'
        [0.1, 0.8],   # 'fast'
    ]
    v_mat = [
        [1.0, 0.0],   # 'AI' value
        [0.0, 1.0],   # 'learns' value
        [0.5, 0.5],   # 'fast' value
    ]

    unmasked = scaled_dot_product_attention(q_mat, k_mat, v_mat)

    print("1. Scaled Attention Score Matrix (Q @ K^T / sqrt(2)):")
    for tok, line in zip(tokens, format_matrix(unmasked["scores"])):
        print(f"   {tok:<7} -> {line}")

    print("\n2. Softmax Attention Weights (each row sums to 1.0):")
    for tok, line in zip(tokens, format_matrix(unmasked["weights"])):
        print(f"   {tok:<7} -> {line}")

    print("\n3. Final Attention Output (weights @ V):")
    for tok, line in zip(tokens, format_matrix(unmasked["output"])):
        print(f"   {tok:<7} -> {line}")

    print("\n--- Section 6: Causal Masking (Decoder-Only Generation) ---")
    print("Why mask future tokens? During next-token training/generation, position t")
    print("must only see tokens 0..t -- never future tokens t+1..n (no peeking ahead).\n")

    causal_mask = create_causal_mask(len(tokens))
    masked = scaled_dot_product_attention(q_mat, k_mat, v_mat, mask=causal_mask)

    print("Causally Masked Softmax Weights (upper triangle = 0.0000):")
    for tok, line in zip(tokens, format_matrix(masked["weights"])):
        print(f"   {tok:<7} -> {line}")
    print()


# ============================================================
# Section 7: Sinusoidal Positional Encoding
# ============================================================


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> list[list[float]]:
    """Generate sinusoidal positional encodings using math.sin() and math.cos().

    Args:
        seq_len: Number of token positions (> 0).
        d_model: Embedding dimension (positive even integer).
    """
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len <= 0:
        raise ValueError("seq_len must be a positive integer.")
    if (
        isinstance(d_model, bool)
        or not isinstance(d_model, int)
        or d_model <= 0
        or d_model % 2 != 0
    ):
        raise ValueError("d_model must be a positive even integer.")

    encodings: list[list[float]] = []
    for pos in range(seq_len):
        row: list[float] = []
        for i in range(0, d_model, 2):
            angle = pos / (10000.0 ** (i / d_model))
            row.append(math.sin(angle))
            row.append(math.cos(angle))
        encodings.append(row)
    return encodings


def demonstrate_positional_encoding() -> None:
    """Show why token order matters and print 4D sinusoidal position vectors."""
    print("--- Section 7: Positional Encoding ---")
    print("Self-attention alone treats tokens like an unordered set:")
    print("  'Dog bites man' vs. 'Man bites dog' have identical words but opposite meaning.")
    print("Positional encoding adds a unique position vector to each token embedding.\n")

    pe = sinusoidal_positional_encoding(seq_len=4, d_model=4)
    for pos, vec in enumerate(pe):
        print(f"  Position {pos} -> {[round(v, 4) for v in vec]}")
    print()


# ============================================================
# Section 8: Multi-Head Attention (Illustrative Concept)
# ============================================================


def demonstrate_multi_head_attention() -> None:
    """Illustrate how two attention heads can focus on different relationships."""
    print("--- Section 8: Multi-Head Attention (Illustrative) ---")
    print("Instead of one attention view, Multi-Head Attention runs several smaller")
    print("heads in parallel so each head can capture a different pattern:")
    print("  - Head 1 might track subject-verb links.")
    print("  - Head 2 might track adjective-noun or nearby word links.")
    print("Note: These two heads use fixed manual matrices (no training occurs).\n")

    tokens = ["AI", "learns", "fast"]
    v_mat = [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]

    # Head 1: focuses strongly on token 0 ('AI')
    head1_q = [[1.0, 0.0], [1.0, 0.0], [0.5, 0.2]]
    head1_k = [[2.0, 0.0], [0.2, 0.5], [0.1, 0.5]]

    # Head 2: focuses strongly on token 1 ('learns')
    head2_q = [[0.0, 1.0], [0.0, 1.0], [0.1, 1.2]]
    head2_k = [[0.1, 0.1], [0.0, 2.0], [0.2, 0.3]]

    out1 = scaled_dot_product_attention(head1_q, head1_k, v_mat)["output"]
    out2 = scaled_dot_product_attention(head2_q, head2_k, v_mat)["output"]

    # Conceptually, Multi-Head Attention concatenates head outputs per token
    concatenated = [r1 + r2 for r1, r2 in zip(out1, out2)]
    print("Concatenated Multi-Head Output ([Head1_out, Head2_out]):")
    for tok, vec in zip(tokens, concatenated):
        print(f"  {tok:<7} -> {[round(v, 4) for v in vec]}")
    print()


# ============================================================
# Section 9: Transformer Data Flow
# ============================================================


def explain_transformer_data_flow() -> None:
    """Print the end-to-end data flow inside a decoder-only Transformer."""
    print("--- Section 9: Transformer Data Flow ---")
    steps = [
        "1. Input tokens            -> Split text into subword token IDs",
        "2. Token embeddings        -> Look up a dense vector for each token ID",
        "3. Positional information  -> Add position signal so word order is preserved",
        "4. Self-attention (masked) -> Gather context from earlier tokens",
        "5. Feed-forward network    -> Refine each token representation",
        "6. Output representations  -> Final hidden vector for the last token",
        "7. Next-token prediction   -> Project to vocabulary logits + softmax",
    ]
    for step in steps:
        print(f"  {step}")
    print()


# ============================================================
# Section 10: Verification Tests & Beginner Exercises
# ============================================================


def run_verification_tests() -> None:
    """Verify math helpers, softmax stability, attention, masking, and errors."""
    print("--- Section 10: Verification Tests ---")

    # 1. Dot product
    assert math.isclose(dot_product([1, 2, 3], [4, 5, 6]), 32.0, abs_tol=1e-12)
    print("  [PASS] dot_product([1, 2, 3], [4, 5, 6]) == 32.0")

    # 2. Matrix transpose
    assert transpose_matrix([[1, 2, 3], [4, 5, 6]]) == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    print("  [PASS] transpose_matrix (2x3 -> 3x2)")

    # 3. Softmax sum and extreme finite stability
    probs = softmax([1.0, 2.0, 3.0])
    assert math.isclose(fsum(probs), 1.0, rel_tol=1e-12)
    extreme_probs = softmax([-1e308, 1e308])
    assert math.isclose(extreme_probs[0], 0.0, abs_tol=1e-12)
    assert math.isclose(extreme_probs[1], 1.0, abs_tol=1e-12)
    large_equal = softmax([1e308, 1e308])
    assert math.isclose(large_equal[0], 0.5, abs_tol=1e-12)
    print("  [PASS] softmax sums to 1.0 and handles extreme finite inputs")

    # 4. Attention output dimensions & causal mask upper-triangle zeros
    q = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    k = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    v = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    mask = create_causal_mask(3)
    attn = scaled_dot_product_attention(q, k, v, mask=mask)
    assert len(attn["output"]) == 3 and len(attn["output"][0]) == 3
    assert attn["weights"][0][1] == 0.0 and attn["weights"][0][2] == 0.0
    assert attn["weights"][1][2] == 0.0
    assert math.isclose(fsum(attn["weights"][2]), 1.0, rel_tol=1e-12)
    print("  [PASS] attention output shape (3x3) and causal mask zero probabilities")

    # 5. Positional encoding differences
    pe = sinusoidal_positional_encoding(3, 4)
    assert len(pe) == 3 and len(pe[0]) == 4 and pe[0] != pe[1] and pe[1] != pe[2]
    print("  [PASS] sinusoidal positional encoding generates distinct vectors")

    # 6. Invalid inputs and dimensions
    invalid_cases = [
        ("Bool in dot_product", lambda: dot_product([True], [1.0])),
        ("NaN in softmax", lambda: softmax([float("nan"), 1.0])),
        ("Inf in softmax", lambda: softmax([float("inf"), 1.0])),
        ("Huge int", lambda: dot_product([10**400], [1.0])),
        ("Ragged matrix", lambda: transpose_matrix([[1.0, 2.0], [3.0]])),
        ("Empty matrix", lambda: transpose_matrix([])),
        ("Q/K dim mismatch", lambda: scaled_dot_product_attention([[1, 2]], [[1]], [[1]])),
        ("K/V len mismatch", lambda: scaled_dot_product_attention([[1]], [[1], [2]], [[1]])),
        ("All-False mask row", lambda: scaled_dot_product_attention([[1]], [[1]], [[1]], [[False]])),
    ]
    for label, fn in invalid_cases:
        try:
            fn()
        except (TypeError, ValueError) as err:
            print(f"  [PASS] {label:<19} -> Caught {type(err).__name__}: {err}")
        else:
            raise AssertionError(f"Expected exception for {label}")
    print()


def print_beginner_exercises() -> None:
    """Print three beginner exercises with expected results."""
    print("--- Beginner Exercises ---")
    print("Exercise 1: Run dot_product([2, 3], [4, -1]).")
    print("  Expected result: 5.0")
    print("Exercise 2: Run softmax([0.0, 0.0, 0.0, 0.0]).")
    print("  Expected result: [0.25, 0.25, 0.25, 0.25]")
    print("Exercise 3: Call create_causal_mask(4) and inspect row 1 (index 1).")
    print("  Expected result: [True, True, False, False] (blocks tokens 2 and 3).\n")


def main() -> None:
    """Run all Transformer and self-attention lesson sections."""
    print("============================================================")
    print("LESSON 05: TRANSFORMER ARCHITECTURE AND SELF-ATTENTION")
    print("============================================================\n")

    explain_transformers_intro()
    explain_transformer_architecture()
    demonstrate_self_attention_and_causal_mask()
    demonstrate_positional_encoding()
    demonstrate_multi_head_attention()
    explain_transformer_data_flow()
    run_verification_tests()
    print_beginner_exercises()


if __name__ == "__main__":
    main()
