# NVIDIA AI Engineering
# Module 02 - LLM Fundamentals
# Lesson 01: Introduction to Large Language Models (LLMs)

import math
import re


# ============================================================
# Section 1: What Is a Large Language Model (LLM)?
# ============================================================
# An LLM is a neural network trained on massive amounts of text to
# understand patterns in language and generate useful responses.
# At its core, an LLM reads a sequence of tokens and predicts the
# most likely next token, one step at a time.


def explain_llm_basics():
    """Print a beginner-friendly introduction to Large Language Models."""
    print("--- Section 1: What Is an LLM? ---")
    print("1. A Large Language Model (LLM) is an AI model trained on vast text datasets.")
    print("2. Instead of memorizing fixed rules, it learns language patterns and context.")
    print("3. Core workflow: Text -> Tokens -> Embeddings -> Transformer -> Next Token.")
    print()


# ============================================================
# Section 2: Simple Text Tokenization (Illustrative Example)
# ============================================================
# Before an LLM can process text, it breaks text into smaller pieces
# called "tokens". Real LLM tokenizers (such as BPE or SentencePiece)
# split text into subwords, spaces, and punctuation mapped to integer IDs.
# Here we use a simple regex split just to illustrate the concept.


def simple_tokenize(text):
    """Split non-empty text into illustrative word and punctuation tokens."""
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")
    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("Input text cannot be empty.")

    # Separate words (\w+) and standalone punctuation ([^\w\s])
    return re.findall(r"\w+|[^\w\s]", cleaned_text)


def demonstrate_tokenization():
    """Show illustrative tokenization and validate invalid input safely."""
    print("--- Section 2: Simple Text Tokenization ---")
    sample_prompt = "Hello NVIDIA! Explain RAG and LLMs clearly."
    tokens = simple_tokenize(sample_prompt)

    print(f"Input text:  '{sample_prompt}'")
    print(f"Tokens:      {tokens}")
    print(f"Token count: {len(tokens)}")
    print(
        "Note: This is an illustrative word/punctuation split. Real LLM tokenizers "
        "(like BPE) often split long words into subwords and include spaces."
    )

    # Example of input validation with try/except
    try:
        simple_tokenize("   ")
    except ValueError as err:
        print(f"Validation check (empty text) -> Caught ValueError: {err}")
    print()


# ============================================================
# Section 3 & 4: Illustrative Embeddings & Cosine Similarity
# ============================================================
# An embedding represents text as a list of numbers (a vector).
# Texts with similar meanings sit closer together in vector space.
# Cosine similarity measures the angle between two vectors:
#   +1.0 -> identical direction (very similar)
#    0.0 -> perpendicular (unrelated)
#   -1.0 -> opposite direction
#
# IMPORTANT: The vectors below are small, manually defined examples
# for teaching only -- they are NOT actual trained model embeddings.


def validate_vector(vector, vector_name="vector"):
    """Validate that a vector is a non-empty list/tuple of finite numbers."""
    if not isinstance(vector, (list, tuple)):
        raise TypeError(f"{vector_name} must be a list or tuple of numbers.")
    if len(vector) == 0:
        raise ValueError(f"{vector_name} cannot be empty (zero dimensions).")

    validated = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{vector_name} must contain only numbers (no bool or text).")
        try:
            float_value = float(value)
        except OverflowError as err:
            raise ValueError(f"{vector_name} contains a number too large for float.") from err
        if not math.isfinite(float_value):
            raise ValueError(f"{vector_name} cannot contain NaN or infinity.")
        validated.append(float_value)

    return validated


def cosine_similarity(vector_a, vector_b):
    """Compute cosine similarity between two equal-dimension vectors safely.

    Each vector is scaled by its maximum absolute component before squaring
    and multiplying so very large (e.g., 1e308) or very small finite vectors
    cannot overflow or underflow intermediate sums.

    Note: Cosine similarity is mathematically undefined when either vector is
    the zero vector; this educational helper returns 0.0 as a safe fallback.
    """
    vec_a = validate_vector(vector_a, "vector_a")
    vec_b = validate_vector(vector_b, "vector_b")

    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector dimensions must match ({len(vec_a)} != {len(vec_b)})."
        )

    max_abs_a = max(abs(value) for value in vec_a)
    max_abs_b = max(abs(value) for value in vec_b)

    # Cosine similarity is mathematically undefined for zero vectors; return 0.0 safely
    if max_abs_a == 0.0 or max_abs_b == 0.0:
        return 0.0

    # Scale each vector by its max absolute component so all values lie in [-1.0, 1.0]
    scaled_a = [value / max_abs_a for value in vec_a]
    scaled_b = [value / max_abs_b for value in vec_b]

    # Use math.fsum() for higher floating-point summation accuracy
    dot_product = math.fsum(a * b for a, b in zip(scaled_a, scaled_b))
    magnitude_a = math.sqrt(math.fsum(a * a for a in scaled_a))
    magnitude_b = math.sqrt(math.fsum(b * b for b in scaled_b))

    similarity = dot_product / (magnitude_a * magnitude_b)

    # Clamp to [-1.0, 1.0] to eliminate tiny floating-point rounding overshoot
    return max(-1.0, min(1.0, similarity))


def demonstrate_embeddings_and_similarity():
    """Demonstrate manual illustrative embeddings and cosine similarity checks."""
    print("--- Section 3 & 4: Illustrative Embeddings & Cosine Similarity ---")
    print("Note: These 3D vectors [AI/Tech, Hardware, Food] are manual examples,")
    print("not real trained embeddings from an LLM.\n")

    # Illustrative 3D vectors: [AI/Tech, Hardware, Food]
    illustrative_embeddings = {
        "transformer": [0.95, 0.20, 0.00],
        "gpu": [0.75, 0.95, 0.00],
        "llm": [0.98, 0.30, 0.00],
        "pizza": [0.00, 0.00, 0.98],
        "zero_vec": [0.00, 0.00, 0.00],
    }

    for word, vector in illustrative_embeddings.items():
        print(f"  {word:<12} -> {vector}")

    sim_llm_transformer = cosine_similarity(
        illustrative_embeddings["llm"], illustrative_embeddings["transformer"]
    )
    sim_llm_gpu = cosine_similarity(
        illustrative_embeddings["llm"], illustrative_embeddings["gpu"]
    )
    sim_llm_pizza = cosine_similarity(
        illustrative_embeddings["llm"], illustrative_embeddings["pizza"]
    )
    sim_zero = cosine_similarity(
        illustrative_embeddings["llm"], illustrative_embeddings["zero_vec"]
    )

    print(f"\nSimilarity('llm', 'transformer'): {sim_llm_transformer:.4f} (high)")
    print(f"Similarity('llm', 'gpu'):         {sim_llm_gpu:.4f} (moderate-high)")
    print(f"Similarity('llm', 'pizza'):       {sim_llm_pizza:.4f} (unrelated)")
    print(
        f"Similarity('llm', 'zero_vec'):    {sim_zero:.4f} "
        "(0.0 fallback; undefined for zero vector)"
    )

    # Edge-case and numerical-stability checks
    print("\nCosine similarity edge-case checks:")
    print(f"  Identical ([1, 2, 3] vs [1, 2, 3]):      {cosine_similarity([1, 2, 3], [1, 2, 3]):.4f}")
    print(f"  Opposite  ([1, 2] vs [-1, -2]):          {cosine_similarity([1, 2], [-1, -2]):.4f}")
    print(f"  Orthogonal([1, 0] vs [0, 1]):            {cosine_similarity([1, 0], [0, 1]):.4f}")
    print(f"  Zero vec  ([1, 2] vs [0, 0]):            {cosine_similarity([1, 2], [0, 0]):.4f}")
    print(
        "  Large vec ([1e308, 1e308] vs itself):    "
        f"{cosine_similarity([1e308, 1e308], [1e308, 1e308]):.4f}"
    )

    invalid_cases = [
        ("Dimension mismatch", [1.0, 2.0], [1.0, 2.0, 3.0]),
        ("Empty vector", [], []),
        ("NaN value", [float("nan"), 1.0], [1.0, 1.0]),
        ("Infinity value", [float("inf"), 1.0], [1.0, 1.0]),
    ]
    for label, vec_a, vec_b in invalid_cases:
        try:
            cosine_similarity(vec_a, vec_b)
        except ValueError as err:
            print(f"  {label:<18} -> Caught ValueError: {err}")
    print()


# ============================================================
# Section 5: Next-Token Prediction Simulation
# ============================================================
# During generation, an LLM scores every token in its vocabulary and
# turns those scores into probabilities.
#
# IMPORTANT: This is a tiny, manually defined simulation to show the idea.
# It is NOT a real LLM and does not learn or understand language.


def predict_most_likely_next_token(candidate_probabilities):
    """Return the highest-probability token after validating probability values."""
    if not isinstance(candidate_probabilities, dict) or not candidate_probabilities:
        raise ValueError("Candidate probabilities must be a non-empty dictionary.")

    best_token = None
    best_prob = -1.0

    for token, prob in candidate_probabilities.items():
        if not isinstance(token, str) or not token.strip():
            raise ValueError("Candidate tokens must be non-empty strings.")
        if isinstance(prob, bool) or not isinstance(prob, (int, float)):
            raise TypeError(f"Probability for '{token}' must be numeric.")
        try:
            prob_float = float(prob)
        except OverflowError as err:
            raise ValueError(f"Probability for '{token}' is too large for float.") from err
        if not math.isfinite(prob_float) or prob_float < 0.0 or prob_float > 1.0:
            raise ValueError(f"Probability for '{token}' must be between 0 and 1.")
        if prob_float > best_prob:
            best_prob = prob_float
            best_token = token

    return best_token, best_prob


def simulate_next_token_prediction():
    """Demonstrate next-token selection using a fixed manual probability table."""
    print("--- Section 5: Next-Token Prediction (Toy Simulation) ---")
    print("Note: This is a hand-crafted toy example, NOT a real LLM.\n")

    prompt_so_far = "Large language models predict the next"
    # Manually defined candidate probabilities (summing to 1.0)
    next_token_probs = {
        "token": 0.62,
        "word": 0.25,
        "sentence": 0.10,
        "banana": 0.03,
    }

    print(f"Prompt: '{prompt_so_far} ___'")
    print("Simulated candidate probabilities:")
    for token, prob in next_token_probs.items():
        print(f"  '{token:<8}' -> {prob * 100:5.1f}%")

    chosen_token, chosen_prob = predict_most_likely_next_token(next_token_probs)
    print(f"\nSelected next token (greedy): '{chosen_token}' ({chosen_prob * 100:.1f}%)")
    print(f"Updated text: '{prompt_so_far} {chosen_token}'")
    print()


# ============================================================
# Section 6: Transformers, Self-Attention & Next-Token Generation
# ============================================================


def explain_transformer_architecture():
    """Print a concise beginner explanation of transformers and self-attention."""
    print("--- Section 6: Transformers, Self-Attention & Generation ---")
    print("1. Transformer Architecture:")
    print("   - Reads all tokens in a prompt together in parallel (great for GPUs).")
    print("   - Uses stacked layers to build richer meaning from raw token embeddings.")
    print("2. Causal Self-Attention:")
    print("   - Lets each token look at earlier tokens in the sentence to resolve context.")
    print("   - Autoregressive transformers use a causal mask so each position can")
    print("     attend only to itself and previous tokens, preventing access to future tokens.")
    print("   - Example: In 'The GPU ran hot because it worked hard', self-attention")
    print("     links the word 'it' back to 'GPU'.")
    print("3. Autoregressive Next-Token Generation:")
    print("   - Predict 1 token -> append it to the prompt -> feed everything back in")
    print("     -> repeat until an end-of-sequence token or max token limit is reached.")
    print()


def main():
    """Run all introductory LLM lessons in order."""
    print("============================================================")
    print("LESSON 01: INTRODUCTION TO LARGE LANGUAGE MODELS (LLMs)")
    print("============================================================\n")

    explain_llm_basics()
    demonstrate_tokenization()
    demonstrate_embeddings_and_similarity()
    simulate_next_token_prediction()
    explain_transformer_architecture()


if __name__ == "__main__":
    main()
