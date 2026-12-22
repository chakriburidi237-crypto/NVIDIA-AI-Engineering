# NVIDIA AI Engineering
# Module 02 - LLM Fundamentals
# Lesson 02: Tokenization, BPE, and Context Windows

from typing import Any

# Try importing tiktoken safely so beginners get clear guidance if it is missing
try:
    import tiktoken
except ImportError:
    tiktoken = None  # type: ignore[assignment]


ENCODING_NAME = "cl100k_base"


# ============================================================
# Section 1: What Are Tokens and Tokenization?
# ============================================================


def explain_tokenization_concepts() -> None:
    """Explain tokens, token types, and why 1 token is not always 1 word."""
    print("--- Section 1: Tokens and Tokenization ---")
    print("Tokenization converts raw text into smaller units called 'tokens',")
    print("then maps each token to an integer ID that an LLM can process.\n")

    print("Common types of tokens:")
    print("  1. Word tokens        -> Common whole words, often with a leading space (e.g., ' hello').")
    print("  2. Subword tokens     -> Parts of longer or rarer words (e.g., 'token' + 'ization').")
    print("  3. Punctuation tokens -> Symbols like '.', '!', '?', ',', ':', or brackets.")
    print("  4. Special tokens     -> Control markers reserved by the model (e.g., end-of-text).")
    print("\nWhy is a token NOT necessarily one word?")
    print("  - Short, frequent words are usually 1 token.")
    print("  - Long, uncommon, or technical words split into multiple subwords.")
    print("  - Numbers, code symbols, and punctuation often become separate tokens.\n")


# ============================================================
# Section 2: Byte Pair Encoding (BPE) - Illustrative Example
# ============================================================


def demonstrate_bpe_illustration() -> None:
    """Show a simplified, illustrative BPE merge example (not a real corpus)."""
    print("--- Section 2: Byte Pair Encoding (BPE) Illustration ---")
    print("Note: This is a simplified teaching example showing how BPE merges")
    print("frequent adjacent character pairs -- NOT the full cl100k_base vocabulary.\n")

    # Illustrative starting words split into individual characters
    step_0 = ["t o k e n", "t o k e n s", "t o k e n i z e"]
    # Step 1: ('t', 'o') appears 3 times -> merge into 'to'
    step_1 = ["to k e n", "to k e n s", "to k e n i z e"]
    # Step 2: ('to', 'k') appears 3 times -> merge into 'tok'
    step_2 = ["tok e n", "tok e n s", "tok e n i z e"]
    # Step 3: ('tok', 'e') and ('toke', 'n') merge into 'token'
    step_3 = ["token", "token s", "token i z e"]

    print(f"  Start (characters):        {step_0}")
    print(f"  Merge 1 ('t'+'o' -> 'to'): {step_1}")
    print(f"  Merge 2 ('to'+'k'->'tok'): {step_2}")
    print(f"  After more merges:         {step_3}")
    print("Result: Common roots like 'token' stay together, while suffixes split cleanly.\n")


# ============================================================
# Section 3: Loading and Using tiktoken (cl100k_base)
# ============================================================


def load_encoding(encoding_name: str = ENCODING_NAME) -> Any | None:
    """Load a tiktoken encoding safely with beginner-friendly error handling."""
    if tiktoken is None:
        print("Missing package: 'tiktoken' is not installed in this environment.")
        print("To run the tiktoken examples, activate your .venv and run:")
        print("  pip install tiktoken")
        return None

    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception as err:
        print(f"Could not load tiktoken encoding '{encoding_name}': {err}")
        print("If this is the first time loading it, an internet connection may be")
        print("needed once to download and cache the BPE vocabulary file.")
        return None


def decode_token_pieces(encoding: Any, token_ids: list[int]) -> list[str]:
    """Decode each token ID individually into a readable string piece."""
    pieces: list[str] = []
    for token_id in token_ids:
        raw_bytes = encoding.decode_single_token_bytes(token_id)
        pieces.append(raw_bytes.decode("utf-8", errors="replace"))
    return pieces


def inspect_text_tokens(encoding: Any, text: str) -> list[int]:
    """Encode text, display token IDs/pieces/count, and verify round-trip decoding."""
    token_ids: list[int] = encoding.encode(text)
    token_pieces = decode_token_pieces(encoding, token_ids)
    decoded_text: str = encoding.decode(token_ids)
    round_trip_ok: bool = decoded_text == text

    print(f"Original text:   {text!r}")
    print(f"Token count:     {len(token_ids)}")
    print(f"Token IDs:       {token_ids}")
    print(f"Token pieces:    {token_pieces}")
    print(f"Decoded text:    {decoded_text!r}")
    print(f"Round-trip OK?:  {round_trip_ok}")
    return token_ids


def demonstrate_tiktoken_round_trip(encoding: Any) -> None:
    """Demonstrate encoding, decoding, and round-trip verification."""
    print(f"--- Section 3: Encoding & Decoding with tiktoken ({ENCODING_NAME}) ---")
    sample_text = "NVIDIA AI Engineering: Learn Python, LLMs, RAG, and Agentic AI!"
    inspect_text_tokens(encoding, sample_text)
    print()


# ============================================================
# Section 4: Comparing Token Counts Across Sentence Types
# ============================================================


def compare_sentence_token_counts(encoding: Any) -> None:
    """Compare token counts for short, long, punctuation, number, and AI text."""
    print("--- Section 4: Comparing Token Counts Across Sentence Types ---")

    sample_sentences: dict[str, str] = {
        "Short": "AI is fast.",
        "Long": (
            "Beginner engineers build solid Python foundations before moving on to "
            "retrieval-augmented generation and agentic workflows."
        ),
        "Punctuation": "Wait... what?! Really: (yes!), [ok]; {done} -- right?!",
        "Numbers": "RTX 3050 has 4096 MB VRAM, 16384 MB RAM, and year 2026 metrics: 99.95%.",
        "AI Technical": (
            "Quantized autoregressive transformers apply causal self-attention "
            "over subword embeddings and KV caches."
        ),
    }

    print(f"  {'Category':<14} {'Chars':>6} {'Words':>6} {'Tokens':>7}  Example")
    print("  " + "-" * 72)

    for category, sentence in sample_sentences.items():
        token_ids = encoding.encode(sentence)
        word_count = len(sentence.split())
        preview = sentence if len(sentence) <= 38 else sentence[:35] + "..."
        print(
            f"  {category:<14} {len(sentence):>6} {word_count:>6} "
            f"{len(token_ids):>7}  {preview}"
        )
    print()


# ============================================================
# Section 5: Interactive Token Inspector
# ============================================================


def run_interactive_tokenizer(encoding: Any) -> None:
    """Let the user test their own sentences safely with blank/interrupt checks."""
    print("--- Section 5: Interactive Tokenizer ---")
    print("Type any text to inspect its tokens (or type 'quit' to continue).")

    while True:
        try:
            raw_input = input("\nEnter text to tokenize: ")
        except (KeyboardInterrupt, EOFError):
            print("\nInput interrupted safely. Continuing lesson...")
            break

        if not raw_input.strip():
            print("Input cannot be blank. Please type some text (or 'quit' to exit).")
            continue

        if raw_input.strip().lower() == "quit":
            print("Exiting interactive tokenizer.")
            break

        print()
        try:
            inspect_text_tokens(encoding, raw_input)
        except ValueError as err:
            print(f"Tokenization note: {err}")
            print("Reserved special-token text is blocked by default in tiktoken.encode().")
    print()


# ============================================================
# Section 6: Context Windows, Input/Output Tokens & API Usage
# ============================================================


def explain_context_windows_and_api_usage() -> None:
    """Explain context windows, input/output tokens, and tokenizer differences."""
    print("--- Section 6: Context Windows and API Token Usage ---")
    print("1. Context Window:")
    print("   - The maximum number of tokens a model can process in one request")
    print("     (input tokens + generated output tokens combined).")
    print("2. Input vs. Output Tokens:")
    print("   - Input tokens  : system prompt + chat history + RAG context + user question.")
    print("   - Output tokens : the new tokens generated by the model in its reply.")
    print("3. API Token Usage:")
    print("   - LLM APIs report prompt_tokens, completion_tokens, and total_tokens.")
    print("   - Larger prompts and longer replies consume more context and affect")
    print("     latency and billing. Check your provider's current pricing docs for rates.")
    print("4. Different Models Use Different Tokenizers:")
    print("   - 'cl100k_base' is shown here as a concrete tiktoken example.")
    print("   - Different model families (OpenAI, Llama, Nemotron, Mistral, Gemini)")
    print("     use their own tokenizers and vocabularies, so counts can differ.\n")


def main() -> None:
    """Run all tokenization lesson sections in order."""
    print("============================================================")
    print("LESSON 02: TOKENIZATION, BPE, AND CONTEXT WINDOWS")
    print("============================================================\n")

    explain_tokenization_concepts()
    demonstrate_bpe_illustration()

    encoding = load_encoding(ENCODING_NAME)
    if encoding is None:
        explain_context_windows_and_api_usage()
        return

    demonstrate_tiktoken_round_trip(encoding)
    compare_sentence_token_counts(encoding)
    run_interactive_tokenizer(encoding)
    explain_context_windows_and_api_usage()


if __name__ == "__main__":
    main()
