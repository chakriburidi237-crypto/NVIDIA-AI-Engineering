# NVIDIA AI Engineering
# Module 02 - LLM Fundamentals
# Lesson 03: Embeddings and Semantic Similarity

import math
from math import fsum


# ============================================================
# Section 1: Understanding Embeddings (Beginner Overview)
# ============================================================
# Computers cannot compare the meaning of words directly using letters alone.
# For example, "laptop" and "notebook" look completely different as strings,
# yet they share a related meaning.
#
# An EMBEDDING turns text into a list of numbers (a numerical vector) where
# numbers capture patterns of meaning.
#
# - Word embeddings     : One vector per word or token (e.g., "gpu", "python").
# - Sentence embeddings : One vector for an entire phrase, sentence, or document
#                         chunk, summarizing its overall topic and intent.
#
# Why do similar meanings have similar vectors?
# During training on large text datasets, models learn vector spaces shaped
# by their architecture and training objective (for example, symmetric text
# similarity vs. question-to-passage retrieval). Different embedding models
# can therefore capture different notions of similarity.
#
# IMPORTANT DISCLAIMER:
# This lesson uses small, manually defined vectors purely for illustration.
# It does NOT load a pretrained model or generate real AI embeddings.


def explain_embeddings_overview() -> None:
    """Print an accessible introduction to word and sentence embeddings."""
    print("--- Section 1: What Are Embeddings? ---")
    print("1. Embeddings represent text as numerical vectors (lists of floats).")
    print("2. Word embeddings capture meaning at the single-word level.")
    print("3. Sentence embeddings summarize full sentences or document chunks.")
    print(
        "4. Learned vector relationships depend on the model and its training "
        "objective, so different models do not judge similarity identically."
    )
    print(
        "Note: All vectors in this script are manual teaching examples, "
        "not real pretrained model embeddings.\n"
    )


# ============================================================
# Section 2: Robust Vector Validation and Cosine Similarity
# ============================================================


def validate_vector(vector: object, vector_name: str = "vector") -> list[float]:
    """Validate that vector is a non-empty list/tuple of finite numbers."""
    if not isinstance(vector, (list, tuple)):
        raise TypeError(f"{vector_name} must be a list or tuple of numbers.")
    if len(vector) == 0:
        raise ValueError(f"{vector_name} cannot be empty.")

    validated: list[float] = []
    for item in vector:
        # Reject booleans explicitly because bool is a subclass of int in Python
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(f"{vector_name} must contain only int or float values.")
        try:
            # Convert to float BEFORE math.isfinite() so huge ints (e.g. 10**400)
            # do not crash with an unhandled OverflowError.
            float_value = float(item)
        except OverflowError as err:
            raise ValueError(
                f"{vector_name} contains an integer too large for float."
            ) from err

        if not math.isfinite(float_value):
            raise ValueError(f"{vector_name} cannot contain NaN or infinity.")

        validated.append(float_value)

    return validated


def cosine_similarity(vector_a: object, vector_b: object) -> float:
    """Compute cosine similarity between two vectors with numerical stability.

    Each vector is scaled by its maximum absolute component before squaring
    and multiplying so very large finite inputs (such as [1e308, 1e308]) do
    not overflow intermediate calculations.

    Note: Cosine similarity is mathematically undefined for zero vectors;
    this function safely returns 0.0 as a fallback.
    """
    vec_a = validate_vector(vector_a, "vector_a")
    vec_b = validate_vector(vector_b, "vector_b")

    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector dimensions must match ({len(vec_a)} != {len(vec_b)})."
        )

    max_abs_a = max(abs(value) for value in vec_a)
    max_abs_b = max(abs(value) for value in vec_b)

    # Zero-vector fallback: mathematically undefined, safely return 0.0
    if max_abs_a == 0.0 or max_abs_b == 0.0:
        return 0.0

    # Scale each vector into [-1.0, 1.0] to prevent overflow and underflow
    scaled_a = [value / max_abs_a for value in vec_a]
    scaled_b = [value / max_abs_b for value in vec_b]

    # Use math.fsum() for accurate floating-point summation across mixed magnitudes
    dot_product = fsum(a * b for a, b in zip(scaled_a, scaled_b))
    magnitude_a = math.sqrt(fsum(a * a for a in scaled_a))
    magnitude_b = math.sqrt(fsum(b * b for b in scaled_b))

    similarity = dot_product / (magnitude_a * magnitude_b)

    # Clamp to [-1.0, 1.0] to handle tiny floating-point rounding drift
    return max(-1.0, min(1.0, similarity))


# ============================================================
# Section 3: Illustrative Word Vectors & Validation Checks
# ============================================================


def demonstrate_illustrative_vectors() -> None:
    """Show manual 4D word embeddings, semantic similarity, and edge cases."""
    print("--- Section 2 & 3: Illustrative Embeddings & Cosine Similarity ---")
    print("4D concept axes (illustrative only): [AI/LLMs, GPUs/Hardware, Python/Code, Food]\n")

    word_vectors: dict[str, list[float]] = {
        "rag": [0.95, 0.10, 0.45, 0.00],
        "llm": [0.98, 0.25, 0.35, 0.00],
        "rtx3050": [0.35, 0.96, 0.10, 0.00],
        "fastapi": [0.30, 0.05, 0.95, 0.00],
        "biryani": [0.00, 0.00, 0.00, 0.99],
    }

    for word, vec in word_vectors.items():
        print(f"  {word:<10} -> {vec}")

    print("\nSemantic similarity examples:")
    sim_rag_llm = cosine_similarity(word_vectors["rag"], word_vectors["llm"])
    sim_rag_gpu = cosine_similarity(word_vectors["rag"], word_vectors["rtx3050"])
    sim_rag_food = cosine_similarity(word_vectors["rag"], word_vectors["biryani"])

    # Expected: 'rag' and 'llm' are very close (~0.9853)
    print(f"  'rag' vs 'llm':     {sim_rag_llm:.4f} (close to 0.9853? {abs(sim_rag_llm - 0.9853) < 0.001})")
    # Expected: 'rag' and 'rtx3050' have moderate overlap
    print(f"  'rag' vs 'rtx3050': {sim_rag_gpu:.4f}")
    # Expected: 'rag' and 'biryani' are orthogonal (0.0000)
    print(f"  'rag' vs 'biryani': {sim_rag_food:.4f}")

    # Stability & validation edge-case demonstrations
    print("\nValidation & numerical stability checks:")
    print(f"  Identical ([1, 2] vs [1, 2]):            {cosine_similarity([1, 2], [1, 2]):.4f}")
    print(f"  Opposite ([1, 2] vs [-1, -2]):           {cosine_similarity([1, 2], [-1, -2]):.4f}")
    print(f"  Zero vector ([1, 2] vs [0, 0]):          {cosine_similarity([1, 2], [0, 0]):.4f} (undefined fallback)")
    print(
        "  Large finite ([1e308, 1e308] vs itself): "
        f"{cosine_similarity([1e308, 1e308], [1e308, 1e308]):.4f}"
    )
    print(
        "  Tiny subnormal ([5e-324, 5e-324] vs same): "
        f"{cosine_similarity([5e-324, 5e-324], [5e-324, 5e-324]):.4f}"
    )
    mixed_sign_a = [1e16, 1.0, -1e16]
    mixed_sign_b = [1.0, 1.0, 1.0]
    print(
        "  Mixed-sign cancellation ([1e16, 1, -1e16] vs [1, 1, 1]): "
        f"{cosine_similarity(mixed_sign_a, mixed_sign_b):.4e}"
    )

    invalid_test_cases: list[tuple[str, object, object]] = [
        ("Non-sequence", "not a vector", [1.0, 1.0]),
        ("Empty vector", [], []),
        ("Unequal dims", [1.0, 2.0], [1.0, 2.0, 3.0]),
        ("Non-numeric", ["ai", 1.0], [1.0, 1.0]),
        ("Boolean value", [True, 1.0], [1.0, 1.0]),
        ("NaN value", [float("nan"), 1.0], [1.0, 1.0]),
        ("Infinity value", [float("inf"), 1.0], [1.0, 1.0]),
        ("Huge integer", [10**400, 1], [1, 1]),
    ]
    for label, vec_a, vec_b in invalid_test_cases:
        try:
            cosine_similarity(vec_a, vec_b)
        except (TypeError, ValueError) as err:
            print(f"  {label:<14} -> Caught {type(err).__name__}: {err}")
    print()


# ============================================================
# Section 4: Simple Semantic Search (Illustrative Knowledge Base)
# ============================================================


def semantic_search(
    query_vector: object,
    documents: list[dict[str, object]],
    top_k: int = 3,
) -> list[tuple[float, str]]:
    """Rank illustrative document vectors by cosine similarity to a query vector.

    Always validates query_vector and top_k first (even when documents is
    empty) so invalid inputs raise predictable TypeError/ValueError errors.
    """
    validated_query = validate_vector(query_vector, "query_vector")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if not isinstance(documents, (list, tuple)):
        raise TypeError("documents must be a list or tuple of document dicts.")
    if not documents:
        return []

    scored_results: list[tuple[float, str]] = []
    for doc in documents:
        if not isinstance(doc, dict):
            raise TypeError("Each document entry must be a dictionary.")
        text = doc.get("text")
        vector = doc.get("vector")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each document must have a non-empty 'text' string.")
        score = cosine_similarity(validated_query, vector)
        scored_results.append((score, text))

    # Sort highest similarity first
    scored_results.sort(key=lambda item: item[0], reverse=True)
    return scored_results[:top_k]


def get_illustrative_knowledge_base() -> list[dict[str, object]]:
    """Return sample study sentences paired with manual 4D illustrative vectors."""
    # Axes: [AI/LLMs, GPUs/Hardware, Python/Code, Cooking]
    return [
        {
            "text": "RAG retrieves relevant notes so an LLM gives grounded answers.",
            "vector": [0.95, 0.05, 0.30, 0.00],
        },
        {
            "text": "An RTX 3050 with 4 GB VRAM is great for learning API-based AI.",
            "vector": [0.40, 0.96, 0.15, 0.00],
        },
        {
            "text": "Use Python try/except blocks and pathlib for safe file handling.",
            "vector": [0.15, 0.05, 0.97, 0.00],
        },
        {
            "text": "Tokenizers split prompts into subwords before embeddings are looked up.",
            "vector": [0.90, 0.10, 0.25, 0.00],
        },
        {
            "text": "Simmer tomatoes with garlic and basil for a classic pasta sauce.",
            "vector": [0.00, 0.00, 0.00, 0.99],
        },
    ]


def demonstrate_semantic_search() -> None:
    """Run an illustrative semantic search over manual document vectors."""
    print("--- Section 4: Simple Semantic Search (Illustrative Vectors) ---")
    documents = get_illustrative_knowledge_base()

    query_text = "How does retrieval help LLMs answer accurately?"
    # Manually assigned illustrative query vector (not from an embedding model)
    query_vector = [0.96, 0.05, 0.25, 0.00]

    print(f"Query: '{query_text}'")
    print(f"Illustrative query vector: {query_vector}\n")
    print("Top 3 matches (higher cosine similarity = closer topic):")

    top_matches = semantic_search(query_vector, documents, top_k=3)
    for rank, (score, doc_text) in enumerate(top_matches, start=1):
        print(f"  {rank}. [score={score:.4f}] {doc_text}")

    rag_ranked_first = bool(top_matches) and top_matches[0][1].startswith("RAG retrieves")
    print(f"\nRAG document ranked first?: {rag_ranked_first}")

    # Verify invalid query_vector still fails predictably when documents is empty
    try:
        semantic_search([float("nan"), 1.0, 0.0, 0.0], [])
    except ValueError as err:
        print(f"Empty docs + invalid query -> Caught ValueError: {err}")
    print()


# ============================================================
# Section 5: How Embeddings Are Used in RAG Applications
# ============================================================


def explain_embeddings_in_rag() -> None:
    """Explain the role of embeddings in Retrieval-Augmented Generation (RAG)."""
    print("--- Section 5: How Embeddings Power RAG Applications ---")
    print("In a real RAG pipeline, an embedding model converts text into vectors:")
    print("  1. Indexing (offline):")
    print("     Split PDFs/notes into chunks -> generate real embeddings -> store in")
    print("     a vector database (e.g., FAISS, Chroma, Qdrant, or pgvector).")
    print("  2. Retrieval (at question time):")
    print("     Embed the user's question -> search for the top-k closest chunks")
    print("     using cosine similarity (or dot product).")
    print("  3. Generation:")
    print("     Add those retrieved chunks into the LLM prompt to help ground")
    print("     answers in relevant documents (helpful, though not a guarantee")
    print("     of correctness if chunks are incomplete or misread).\n")


# ============================================================
# Section 6: Beginner-Friendly Practical Exercise
# ============================================================


def run_practical_exercise() -> None:
    """Interactive exercise: pick a preset query vector to inspect top matches."""
    print("--- Section 6: Practical Exercise - Test Semantic Ranking ---")
    print("Note: Preset queries use manual illustrative vectors (no real model).\n")

    documents = get_illustrative_knowledge_base()
    preset_queries: dict[int, tuple[str, list[float]]] = {
        1: ("Which laptop GPU specs fit my learning path?", [0.35, 0.95, 0.10, 0.00]),
        2: ("How do I write clean, safe Python code?", [0.15, 0.05, 0.98, 0.00]),
        3: ("How can I cook dinner tonight?", [0.00, 0.00, 0.00, 0.98]),
    }

    for option_num, (question, _) in preset_queries.items():
        print(f"  {option_num}. {question}")
    print("  4. Exit exercise")

    while True:
        try:
            raw_choice = input("\nChoose a query number (1-4): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExercise exited safely.")
            break

        try:
            choice = int(raw_choice)
        except ValueError:
            print("Invalid input. Please enter a whole number from 1 to 4.")
            continue

        if choice == 4:
            print("Exercise complete! Try adding your own 4D doc vector to explore.")
            break
        if choice not in preset_queries:
            print("Invalid option. Please choose 1, 2, 3, or 4.")
            continue

        question, query_vec = preset_queries[choice]
        print(f"\nSelected query: '{question}' | Vector: {query_vec}")
        matches = semantic_search(query_vec, documents, top_k=2)
        for rank, (score, text) in enumerate(matches, start=1):
            print(f"  Match {rank} (score={score:.4f}): {text}")
    print()


# ============================================================
# Expected Output Summary (Illustrative)
# ============================================================
# When executed locally, you should see:
# - Section 1: Overview of embeddings, word vs. sentence vectors, context meaning.
# - Section 2 & 3: Similarity scores ('rag' vs 'llm' ~0.9853, 'rag' vs 'biryani' 0.0000),
#   1.0000 for [1e308, 1e308] and [5e-324, 5e-324] vs themselves, mixed-sign cancellation
#   handled with fsum, and caught TypeError/ValueError messages for non-sequence, empty,
#   mismatched, non-numeric, boolean, NaN, infinity, and 10**400 inputs.
# - Section 4: Top 3 study notes ranked for the RAG query (RAG note first) and predictable
#   ValueError when semantic_search() receives an invalid query_vector with empty docs.
# - Section 5: 3-step RAG pipeline explanation.
# - Section 6: Interactive preset query matcher returning top 2 relevant notes.


def main() -> None:
    """Run all embedding and semantic similarity lesson sections."""
    print("============================================================")
    print("LESSON 03: EMBEDDINGS AND SEMANTIC SIMILARITY")
    print("============================================================\n")

    explain_embeddings_overview()
    demonstrate_illustrative_vectors()
    demonstrate_semantic_search()
    explain_embeddings_in_rag()
    run_practical_exercise()


if __name__ == "__main__":
    main()
