"""NVIDIA AI Engineering - Module 02, Lesson 06: LLM Training Fundamentals.

This beginner-friendly script teaches the end-to-end concepts behind
training Large Language Models (LLMs): dataset preprocessing, tokenization,
train/validation/test splits, next-token prediction pairs, numerically stable
softmax, cross-entropy loss, gradient descent, pretraining vs. fine-tuning,
and overfitting vs. generalization.

IMPORTANT DISCLAIMER:
Everything in this file is a tiny, standard-library educational simulation.
It does NOT train a real LLM or use external APIs/GPUs.
"""

import math
from math import fsum
import random
import re


# ============================================================
# Section 1: Validation Helpers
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


def validate_vector(vector: object, name: str = "vector") -> list[float]:
    """Validate that vector is a non-empty list or tuple of finite numbers."""
    if not isinstance(vector, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of numbers.")
    if len(vector) == 0:
        raise ValueError(f"{name} cannot be empty.")
    return [validate_finite_number(item, f"{name}[{idx}]") for idx, item in enumerate(vector)]


# ============================================================
# Section 2: What Is LLM Training? & Real vs. Toy Comparison
# ============================================================


def explain_llm_training_overview() -> None:
    """Explain what LLM training means and how real training differs from demos."""
    print("--- Section 1: What Is LLM Training? ---")
    print("LLM training updates model parameters so the model becomes better at")
    print("predicting the next token given previous tokens. Full training often")
    print("adjusts many parameters, while parameter-efficient fine-tuning (PEFT)")
    print("can update only a small subset of weights.\n")
    print("How real LLM training differs from this simplified Python lesson:")
    print("  - Scale     : Large token corpora on GPU/TPU clusters vs. 10 sample lines.")
    print("  - Optimizer : AdamW, learning-rate schedules, and mixed precision (BF16/FP16)")
    print("                vs. a single-variable gradient descent example.")
    print("  - Purpose   : This script teaches the core math and data pipeline clearly.\n")


# ============================================================
# Section 3: Dataset Preprocessing, Tokenization & Splits
# ============================================================


def get_sample_dataset() -> list[str]:
    """Return a small sample dataset of AI engineering study sentences."""
    return [
        "Python is the foundation for AI engineering.",
        "Tokenizers split text into subword token IDs.",
        "Embeddings represent meaning as numerical vectors.",
        "Transformers process prompt tokens in parallel.",
        "Causal self-attention blocks access to future tokens.",
        "Cross-entropy loss measures next-token prediction error.",
        "Gradient descent updates weights to reduce training loss.",
        "Validation loss helps detect overfitting early.",
        "Fine-tuning adapts a pretrained model to a task.",
        "RAG grounds LLM answers using retrieved documents.",
    ]


def preprocess_text(text: object) -> list[str]:
    """Lowercase text and extract clean word tokens safely."""
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")
    cleaned = text.strip().lower()
    if not cleaned:
        raise ValueError("Input text cannot be empty.")
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", cleaned)
    if not tokens:
        raise ValueError("Input text must contain at least one alphanumeric token.")
    return tokens


def build_vocabulary(tokenized_docs: object) -> dict[str, int]:
    """Build a token-to-ID mapping from training tokens with '<UNK>' at ID 0."""
    if not isinstance(tokenized_docs, list):
        raise TypeError("tokenized_docs must be a list of token lists.")
    if len(tokenized_docs) == 0:
        raise ValueError("tokenized_docs cannot be empty.")

    vocab: dict[str, int] = {"<UNK>": 0}
    for doc_idx, doc_tokens in enumerate(tokenized_docs):
        if not isinstance(doc_tokens, list):
            raise TypeError(f"tokenized_docs[{doc_idx}] must be a list of tokens.")
        if len(doc_tokens) == 0:
            raise ValueError(f"tokenized_docs[{doc_idx}] cannot be empty.")
        for tok_idx, token in enumerate(doc_tokens):
            if not isinstance(token, str):
                raise TypeError(
                    f"tokenized_docs[{doc_idx}][{tok_idx}] must be a string."
                )
            if not token.strip():
                raise ValueError(
                    f"tokenized_docs[{doc_idx}][{tok_idx}] cannot be empty or blank."
                )
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def validate_vocabulary(vocab: object) -> dict[str, int]:
    """Validate vocabulary structure, key/value types, uniqueness, and '<UNK>'."""
    if not isinstance(vocab, dict):
        raise TypeError("vocab must be a dictionary mapping token strings to int IDs.")
    if len(vocab) == 0:
        raise ValueError("vocab cannot be empty.")
    if "<UNK>" not in vocab:
        raise ValueError("vocab must contain '<UNK>' token.")

    seen_ids: set[int] = set()
    for token, token_id in vocab.items():
        if not isinstance(token, str):
            raise TypeError("All vocabulary keys must be strings.")
        if not token.strip():
            raise ValueError("Vocabulary keys cannot be empty or blank strings.")
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError(f"Vocabulary ID for '{token}' must be an int (not bool).")
        if token_id < 0:
            raise ValueError(f"Vocabulary ID for '{token}' must be non-negative.")
        if token_id in seen_ids:
            raise ValueError(f"Duplicate vocabulary ID detected: {token_id}.")
        seen_ids.add(token_id)

    if vocab["<UNK>"] != 0:
        raise ValueError("'<UNK>' token must have ID 0.")

    return vocab


def encode_tokens(tokens: object, vocab: object) -> list[int]:
    """Convert a list of tokens into integer token IDs using a validated vocab."""
    if not isinstance(tokens, list):
        raise TypeError("tokens must be a list of strings.")
    if len(tokens) == 0:
        raise ValueError("tokens cannot be empty.")
    for idx, token in enumerate(tokens):
        if not isinstance(token, str):
            raise TypeError(f"tokens[{idx}] must be a string.")
        if not token.strip():
            raise ValueError(f"tokens[{idx}] cannot be empty or blank.")

    validated_vocab = validate_vocabulary(vocab)
    unk_id = validated_vocab["<UNK>"]
    return [validated_vocab.get(token, unk_id) for token in tokens]


def split_dataset(
    items: list[list[str]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[list[str]], list[list[str]], list[list[str]]]:
    """Reproducibly split tokenized documents into (train, validation, test) lists."""
    if not isinstance(items, list):
        raise TypeError("Dataset must be a list of tokenized documents (list[list[str]]).")

    for doc_idx, doc_tokens in enumerate(items):
        if not isinstance(doc_tokens, list):
            raise TypeError(
                f"Dataset item at index {doc_idx} must be a list of tokens."
            )
        if len(doc_tokens) == 0:
            raise ValueError(
                f"Dataset item at index {doc_idx} cannot be an empty token list."
            )
        for tok_idx, token in enumerate(doc_tokens):
            if not isinstance(token, str):
                raise TypeError(
                    f"Token at items[{doc_idx}][{tok_idx}] must be a string."
                )
            if not token.strip():
                raise ValueError(
                    f"Token at items[{doc_idx}][{tok_idx}] cannot be empty or blank."
                )

    if len(items) < 3:
        raise ValueError("Dataset must contain at least 3 documents to split 3 ways.")

    tr_ratio = validate_finite_number(train_ratio, "train_ratio")
    va_ratio = validate_finite_number(val_ratio, "val_ratio")
    if tr_ratio <= 0.0 or va_ratio <= 0.0 or (tr_ratio + va_ratio) >= 1.0:
        raise ValueError(
            "train_ratio and val_ratio must be > 0 and sum to less than 1.0."
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")

    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_end = max(1, int(total * tr_ratio))
    val_end = max(train_end + 1, train_end + max(1, int(total * va_ratio)))
    if val_end >= total:
        val_end = total - 1
        train_end = min(train_end, val_end - 1)

    return shuffled[:train_end], shuffled[train_end:val_end], shuffled[val_end:]


# ============================================================
# Section 4: Pretraining & Next-Token Input-Target Pairs
# ============================================================


def create_next_token_pairs(
    token_ids: list[int],
    context_size: int = 3,
) -> list[tuple[list[int], int]]:
    """Build (input_context, target_next_token_id) pairs for next-token prediction."""
    if not isinstance(token_ids, list) or len(token_ids) < 2:
        raise ValueError("token_ids must be a list with at least 2 token IDs.")
    for idx, tid in enumerate(token_ids):
        if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
            raise ValueError(f"token_ids[{idx}] must be a non-negative integer.")
    if isinstance(context_size, bool) or not isinstance(context_size, int) or context_size <= 0:
        raise ValueError("context_size must be a positive integer.")

    pairs: list[tuple[list[int], int]] = []
    for target_pos in range(1, len(token_ids)):
        start_pos = max(0, target_pos - context_size)
        input_seq = token_ids[start_pos:target_pos]
        target_id = token_ids[target_pos]
        pairs.append((input_seq, target_id))
    return pairs


def demonstrate_data_pipeline() -> None:
    """Preprocess, split first (no leakage), build train-only vocab, and encode."""
    print("--- Section 2 & 3: Dataset, Tokenization, Splits & Next-Token Pairs ---")
    raw_docs = get_sample_dataset()

    # Step 1: Preprocess all sentences individually
    tokenized_docs = [preprocess_text(doc) for doc in raw_docs]

    # Step 2: Split BEFORE building vocabulary to prevent data leakage
    train_tokens_list, val_tokens_list, test_tokens_list = split_dataset(
        tokenized_docs, 0.7, 0.15, seed=42
    )

    # Step 3: Build vocabulary using ONLY training documents
    vocab = build_vocabulary(train_tokens_list)
    unk_id = vocab["<UNK>"]

    print(
        f"Total sentences: {len(raw_docs)} -> Train: {len(train_tokens_list)}, "
        f"Val: {len(val_tokens_list)}, Test: {len(test_tokens_list)}"
    )
    print("Vocabulary source: Training split ONLY (no validation/test leakage)")
    print(f"Training vocabulary size: {len(vocab)} tokens ('<UNK>' ID = {unk_id})\n")

    # Step 4: Encode train, validation, and test partitions using training vocab
    train_encoded = [encode_tokens(doc, vocab) for doc in train_tokens_list]
    val_encoded = [encode_tokens(doc, vocab) for doc in val_tokens_list]
    test_encoded = [encode_tokens(doc, vocab) for doc in test_tokens_list]

    # Inspect unseen tokens in validation/test splits that map to <UNK>
    unseen_eval_tokens: list[str] = []
    for doc_tokens, doc_ids in zip(
        val_tokens_list + test_tokens_list, val_encoded + test_encoded
    ):
        for tok, tid in zip(doc_tokens, doc_ids):
            if tid == unk_id and tok not in unseen_eval_tokens:
                unseen_eval_tokens.append(tok)

    if unseen_eval_tokens:
        sample_unseen = unseen_eval_tokens[:6]
        print(
            f"Unseen val/test tokens mapped to '<UNK>' (ID {unk_id}): {sample_unseen}\n"
        )
    else:
        print("All val/test tokens happened to appear in the training split.\n")

    sample_tokens = train_tokens_list[0]
    sample_ids = train_encoded[0]
    pairs = create_next_token_pairs(sample_ids, context_size=3)

    print(f"Sample train tokens: {sample_tokens}")
    print(f"Sample train IDs:    {sample_ids}")
    print("Next-token training pairs (input_ids -> target_id):")
    for inp, tgt in pairs[:4]:
        print(f"  {inp} -> {tgt}")
    print()


# ============================================================
# Section 5: Numerically Stable Softmax & Cross-Entropy Loss
# ============================================================


def softmax(logits: object) -> list[float]:
    """Convert raw logits into probabilities using max-subtraction stability."""
    vals = validate_vector(logits, "logits")
    max_logit = max(vals)

    # Subtracting max_logit keeps exponents <= 0.0, preventing exp() overflow.
    exponentials = [math.exp(val - max_logit) for val in vals]
    total_exp = fsum(exponentials)
    if total_exp == 0.0 or not math.isfinite(total_exp):
        raise ValueError("Softmax normalization failed due to invalid exponential sum.")
    return [exp_val / total_exp for exp_val in exponentials]


def cross_entropy_loss(
    probabilities: object,
    target_index: int,
    eps: float = 1e-12,
) -> float:
    """Compute cross-entropy loss: -log(probability[target_index]).

    Validates probability distribution and clamps with eps to avoid log(0).
    """
    probs = validate_vector(probabilities, "probabilities")
    eps_val = validate_finite_number(eps, "eps")
    if eps_val <= 0.0 or eps_val >= 0.5:
        raise ValueError("eps must be strictly between 0 and 0.5.")

    if isinstance(target_index, bool) or not isinstance(target_index, int):
        raise TypeError("target_index must be an integer.")
    if target_index < 0 or target_index >= len(probs):
        raise IndexError(
            f"target_index {target_index} out of range for {len(probs)} classes."
        )

    for idx, prob in enumerate(probs):
        if prob < 0.0 or prob > 1.0:
            raise ValueError(f"probabilities[{idx}] must be between 0.0 and 1.0.")

    prob_sum = fsum(probs)
    if not math.isclose(prob_sum, 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError(
            f"probabilities must sum to approximately 1.0 (got {prob_sum:.6f})."
        )

    # Clamp near-zero probability so math.log() never receives 0.0
    safe_prob = max(probs[target_index], eps_val)
    return -math.log(safe_prob)


def demonstrate_loss_calculation() -> None:
    """Compare cross-entropy loss for confident-correct vs. poor predictions."""
    print("--- Section 4: Softmax & Cross-Entropy Loss ---")
    # Suppose target token index is 1 out of 3 vocabulary tokens
    good_logits = [0.2, 2.5, 0.1]
    poor_logits = [2.2, 0.1, 0.3]

    good_probs = softmax(good_logits)
    poor_probs = softmax(poor_logits)

    good_loss = cross_entropy_loss(good_probs, target_index=1)
    poor_loss = cross_entropy_loss(poor_probs, target_index=1)

    print(f"Good prediction probs: {[round(p, 4) for p in good_probs]} -> Loss = {good_loss:.4f}")
    print(f"Poor prediction probs: {[round(p, 4) for p in poor_probs]} -> Loss = {poor_loss:.4f}")
    print("Lower cross-entropy loss means the model assigned higher probability to the true token.\n")


# ============================================================
# Section 6: Gradient Descent & Backpropagation Concepts
# ============================================================


def gradient_descent_step(weight: object, gradient: object, learning_rate: object) -> float:
    """Perform one gradient descent update: new_w = w - lr * gradient."""
    w = validate_finite_number(weight, "weight")
    grad = validate_finite_number(gradient, "gradient")
    lr = validate_finite_number(learning_rate, "learning_rate")
    if lr <= 0.0:
        raise ValueError("learning_rate must be greater than 0.")
    try:
        step = lr * grad
        new_w = w - step
    except OverflowError as err:
        raise ValueError("Gradient descent update overflowed.") from err
    if not math.isfinite(new_w):
        raise ValueError("Gradient descent update produced a non-finite weight.")
    return new_w


def demonstrate_gradient_descent() -> None:
    """Minimize toy loss L(w) = (w - 3)^2 over 5 steps (illustrative only)."""
    print("--- Section 5: Gradient Descent & Backpropagation ---")
    print("Conceptual summary:")
    print("  1. Backpropagation computes gradients (dLoss/dWeight) backward from output to input.")
    print("  2. Gradient descent nudges weights opposite the gradient to lower loss.\n")
    print("Tiny 1-parameter math demo minimizing L(w) = (w - 3)^2 (NOT a neural network):")

    weight = 0.0
    learning_rate = 0.2
    for step_num in range(1, 6):
        loss = (weight - 3.0) ** 2
        gradient = 2.0 * (weight - 3.0)
        weight = gradient_descent_step(weight, gradient, learning_rate)
        print(f"  Step {step_num}: loss={loss:6.4f}, grad={gradient:6.3f} -> updated_w={weight:.4f}")
    print()


# ============================================================
# Section 7: Pretraining vs. Fine-Tuning & Overfitting
# ============================================================


def explain_finetuning_and_evaluation() -> None:
    """Compare pretraining vs. fine-tuning and show overfitting vs. generalization."""
    print("--- Section 6: Pretraining vs. Fine-Tuning & Instruction Tuning ---")
    print("  - Pretraining       : Self-supervised next-token prediction on large text corpora.")
    print("                        Learns statistical language patterns that can support")
    print("                        factual responses and reasoning-like behavior, though")
    print("                        correctness is NOT guaranteed.")
    print("  - Fine-tuning       : Continues training on a smaller domain dataset.")
    print("  - Instruction tuning: Trains on (instruction, helpful response) pairs so the")
    print("                        model follows user prompts like a chat assistant.\n")

    print("--- Section 7: Overfitting vs. Generalization (Illustrative Curves) ---")
    # Clearly labeled illustrative epoch metrics (not from a live training run)
    illustrative_epochs = [
        (1, 2.40, 2.45, "Underfitting (still learning)"),
        (2, 1.40, 1.48, "Improving on both train & val"),
        (3, 0.85, 0.92, "Good generalization (sweet spot)"),
        (4, 0.35, 1.25, "Overfitting (memorizing train, worse on val)"),
    ]
    print(f"  {'Epoch':>5} | {'Train Loss':>10} | {'Val Loss':>8} | Status")
    print("  " + "-" * 62)
    for epoch, tr_loss, va_loss, status in illustrative_epochs:
        print(f"  {epoch:>5} | {tr_loss:>10.2f} | {va_loss:>8.2f} | {status}")
    print()


# ============================================================
# Section 8: Verification Tests & Beginner Exercises
# ============================================================


def run_verification_tests() -> None:
    """Verify preprocessing, splitting, softmax, cross-entropy, and edge cases."""
    print("--- Section 8: Built-in Verification Tests ---")

    # 1. Preprocessing & training-only vocab (no val/test leakage)
    tokens = preprocess_text("Hello, AI-Engineering!")
    assert tokens == ["hello", "ai-engineering"]
    train_only = [["hello", "python"], ["hello", "rag"]]
    val_only = [["hello", "unseen_eval_token"]]
    vocab = build_vocabulary(train_only)
    assert "unseen_eval_token" not in vocab and vocab["<UNK>"] == 0
    assert encode_tokens(val_only[0], vocab) == [1, 0]
    print("  [PASS] train-only vocabulary and unseen val/test token -> <UNK> (0)")

    # 2. Reproducible 3-way split on valid tokenized documents
    tokenized_sample = [preprocess_text(doc) for doc in get_sample_dataset()]
    tr1, va1, te1 = split_dataset(tokenized_sample, 0.7, 0.15, seed=42)
    tr2, va2, te2 = split_dataset(tokenized_sample, 0.7, 0.15, seed=42)
    assert (tr1, va1, te1) == (tr2, va2, te2)
    assert len(tr1) > 0 and len(va1) > 0 and len(te1) > 0
    print("  [PASS] reproducible train/validation/test split")

    # 3. Softmax stability on extreme finite inputs
    probs = softmax([-1e308, 1e308])
    assert math.isclose(fsum(probs), 1.0, rel_tol=1e-12)
    assert math.isclose(probs[0], 0.0, abs_tol=1e-12)
    assert math.isclose(probs[1], 1.0, abs_tol=1e-12)
    print("  [PASS] numerically stable softmax on extreme finite logits")

    # 4. Cross-entropy loss with zero probability clamped safely
    ce_zero = cross_entropy_loss([1.0, 0.0], target_index=1, eps=1e-12)
    assert math.isfinite(ce_zero) and ce_zero > 0.0
    print(f"  [PASS] cross_entropy_loss safe clamping on 0.0 prob ({ce_zero:.2f})")

    # 5. Gradient descent step reduces quadratic loss
    w_next = gradient_descent_step(0.0, -6.0, 0.2)
    assert math.isclose(w_next, 1.2, abs_tol=1e-12)
    print("  [PASS] gradient_descent_step exact check")

    # 6. Invalid inputs and edge cases (each asserts its exact expected exception)
    invalid_cases: list[tuple[str, type[Exception], object]] = [
        ("Empty text", ValueError, lambda: preprocess_text("   ")),
        ("Bad text type", TypeError, lambda: preprocess_text(123)),
        ("Dataset not list", TypeError, lambda: split_dataset("not a list", 0.7, 0.15)),  # type: ignore[arg-type]
        ("Dataset has str", TypeError, lambda: split_dataset(["a", "b", "c"], 0.7, 0.15)),  # type: ignore[list-item]
        ("Dataset bad tok", TypeError, lambda: split_dataset([["a"], [123], ["c"]], 0.7, 0.15)),  # type: ignore[list-item]
        ("Dataset empty doc", ValueError, lambda: split_dataset([["a"], [], ["c"]], 0.7, 0.15)),
        ("Dataset blank tok", ValueError, lambda: split_dataset([["a"], ["   "], ["c"]], 0.7, 0.15)),
        ("Dataset < 3 docs", ValueError, lambda: split_dataset([["a"], ["b"]], 0.7, 0.15)),
        ("Empty dataset", ValueError, lambda: split_dataset([], 0.7, 0.15)),
        ("Bad split ratio", ValueError, lambda: split_dataset([["a"], ["b"], ["c"], ["d"]], 0.8, 0.3)),
        ("Vocab not list", TypeError, lambda: build_vocabulary("not a list")),
        ("Bad vocab token", TypeError, lambda: build_vocabulary([[123]])),
        ("Blank vocab tok", ValueError, lambda: build_vocabulary([["   "]])),
        ("Encode bad type", TypeError, lambda: encode_tokens([123], {"<UNK>": 0})),
        ("Vocab not dict", TypeError, lambda: encode_tokens(["hi"], ["<UNK>"])),
        ("Vocab no <UNK>", ValueError, lambda: encode_tokens(["hi"], {"hi": 1})),
        ("Vocab <UNK> != 0", ValueError, lambda: encode_tokens(["hi"], {"<UNK>": 1, "hi": 0})),
        ("Vocab bool ID", TypeError, lambda: encode_tokens(["hi"], {"<UNK>": True})),
        ("Vocab neg ID", ValueError, lambda: encode_tokens(["hi"], {"<UNK>": -1})),
        ("Vocab dup ID", ValueError, lambda: encode_tokens(["hi"], {"<UNK>": 0, "hi": 0})),
        ("Bool in softmax", TypeError, lambda: softmax([True, 1.0])),
        ("NaN in softmax", ValueError, lambda: softmax([float("nan"), 1.0])),
        ("Inf in softmax", ValueError, lambda: softmax([float("inf"), 1.0])),
        ("Huge int", ValueError, lambda: softmax([10**400, 1])),
        ("Prob sum != 1", ValueError, lambda: cross_entropy_loss([0.5, 0.1], 0)),
        ("Negative prob", ValueError, lambda: cross_entropy_loss([-0.1, 1.1], 0)),
        ("Bool target_idx", TypeError, lambda: cross_entropy_loss([0.5, 0.5], True)),
        ("Zero lr", ValueError, lambda: gradient_descent_step(1.0, 2.0, 0.0)),
        ("Negative lr", ValueError, lambda: gradient_descent_step(1.0, 2.0, -0.1)),
        ("Grad overflow", ValueError, lambda: gradient_descent_step(1e308, -1e308, 10.0)),
    ]
    for label, expected_exc, fn in invalid_cases:
        try:
            fn()  # type: ignore[operator]
        except expected_exc as err:
            print(f"  [PASS] {label:<18} -> Caught {type(err).__name__}: {err}")
        else:
            raise AssertionError(f"Expected {expected_exc.__name__} for {label}")
    print()


def print_beginner_exercises() -> None:
    """Print three beginner exercises with expected answers."""
    print("--- Beginner Exercises ---")
    print("Exercise 1: Run create_next_token_pairs([10, 20, 30, 40], context_size=2).")
    print("  Expected answer: [([10], 20), ([10, 20], 30), ([20, 30], 40)]")
    print("Exercise 2: Run softmax([2.0, 2.0]) and compute cross_entropy_loss(probs, 0).")
    print("  Expected answer: probs = [0.5, 0.5], loss = -log(0.5) ~= 0.6931")
    print("Exercise 3: If train loss drops from 1.2 to 0.1 while validation loss rises")
    print("            from 1.3 to 2.0, what is happening?")
    print("  Expected answer: Overfitting (the model is memorizing training examples).\n")


def main() -> None:
    """Run all Lesson 06 LLM training demonstrations and verification checks."""
    print("============================================================")
    print("LESSON 06: LLM TRAINING FUNDAMENTALS")
    print("============================================================\n")

    explain_llm_training_overview()
    demonstrate_data_pipeline()
    demonstrate_loss_calculation()
    demonstrate_gradient_descent()
    explain_finetuning_and_evaluation()
    run_verification_tests()
    print_beginner_exercises()


if __name__ == "__main__":
    main()
