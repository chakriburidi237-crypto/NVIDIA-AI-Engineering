# NVIDIA AI Engineering
# Lesson 08: Python Files and Exception Handling

import math
from pathlib import Path
import tempfile


# ============================================================
# PART A - CONCEPTS AND EXAMPLES
# ============================================================


def run_part_a_examples():
    """Demonstrate Python file handling and exception handling step by step."""
    # Use a temporary folder for Part A demos so this lesson runs cleanly
    # every time without cluttering the 01-Python folder.
    with tempfile.TemporaryDirectory() as temp_dir:
        demo_dir = Path(temp_dir)
        sample_file = demo_dir / "ai_notes_demo.txt"
        exclusive_file = demo_dir / "created_once.txt"

        # ------------------------------------------------------------
        # 1. Introduction to File Handling
        # ------------------------------------------------------------
        # Variables only keep data while a program is running (in RAM).
        # File handling lets us save data permanently on disk and read it back later.
        print("--- 1. Introduction to File Handling ---")
        print(f"Using temporary demo path: {sample_file.name}\n")

        # ------------------------------------------------------------
        # 2. Opening Files Using open() & 5. Writing Text Using write()
        # ------------------------------------------------------------
        # open(path, mode, encoding="utf-8") opens a file and returns a file object.
        # Mode "w" (write): creates a new file or OVERWRITES an existing file.
        # When opening manually without 'with', always call file.close().
        print("--- 2 & 5. Opening Files with open() and Writing with write() ---")
        file_obj = open(sample_file, "w", encoding="utf-8")
        file_obj.write("Line 1: Python is essential for AI Engineering.\n")
        file_obj.write("Line 2: LLMs process text tokens.\n")
        file_obj.close()
        print("Wrote 2 lines using open(..., 'w') and closed the file.\n")

        # ------------------------------------------------------------
        # 3. File Modes: r, w, a, x
        # ------------------------------------------------------------
        # - "r": Read mode (default). Fails with FileNotFoundError if missing.
        # - "w": Write mode. Creates file or overwrites existing content.
        # - "a": Append mode. Adds new content to the end without erasing old data.
        # - "x": Exclusive creation. Creates a NEW file, or fails if it already exists.
        print("--- 3. File Modes (r, w, a, x) ---")
        with open(exclusive_file, "x", encoding="utf-8") as new_file:
            new_file.write("Created safely with mode 'x'.\n")
        print(f"Mode 'x' created: {exclusive_file.name}")

        # Demonstrating that mode "x" prevents accidental overwriting
        try:
            with open(exclusive_file, "x", encoding="utf-8"):
                pass
        except FileExistsError:
            print("Mode 'x' raised FileExistsError because the file already exists.\n")

        # ------------------------------------------------------------
        # 6. Appending Content to Files (Mode "a")
        # ------------------------------------------------------------
        # Mode "a" keeps existing text intact and adds new text at the end.
        print("--- 6. Appending Content to Files ---")
        with open(sample_file, "a", encoding="utf-8") as append_file:
            append_file.write("Line 3: RAG connects LLMs to external documents.\n")
        print("Appended Line 3 using mode 'a'.\n")

        # ------------------------------------------------------------
        # 4. Reading Files: read(), readline(), readlines()
        # ------------------------------------------------------------
        # - read()      : reads the entire file into one string.
        # - readline()  : reads one line at a time.
        # - readlines() : reads all remaining lines into a list of strings.
        print("--- 4. Reading Files (read, readline, readlines) ---")

        with open(sample_file, "r", encoding="utf-8") as f:
            full_text = f.read()
        print("Using read():")
        print(full_text.strip())

        with open(sample_file, "r", encoding="utf-8") as f:
            first_line = f.readline().strip()
            second_line = f.readline().strip()
        print(f"\nUsing readline() -> 1st: '{first_line}' | 2nd: '{second_line}'")

        with open(sample_file, "r", encoding="utf-8") as f:
            all_lines = f.readlines()
        print(f"Using readlines() -> total lines in list: {len(all_lines)}\n")

        # ------------------------------------------------------------
        # 7. Using with open() as a Context Manager
        # ------------------------------------------------------------
        # The 'with' statement automatically closes the file when the block ends,
        # even if an error happens inside the block. This is best practice.
        print("--- 7. Using with open() Context Manager ---")
        with open(sample_file, "r", encoding="utf-8") as managed_file:
            print(f"Is file closed inside 'with'?  {managed_file.closed}")
        print(f"Is file closed after 'with'?   {managed_file.closed}\n")

        # ------------------------------------------------------------
        # 8. Checking File Existence Using pathlib
        # ------------------------------------------------------------
        # pathlib.Path gives clean, cross-platform methods to inspect paths.
        print("--- 8. Checking File Existence Using pathlib ---")
        missing_file = demo_dir / "does_not_exist.txt"
        print(f"{sample_file.name} exists?  {sample_file.exists()} (is_file={sample_file.is_file()})")
        print(f"{missing_file.name} exists? {missing_file.exists()}\n")

        # ------------------------------------------------------------
        # 9. Exception Handling: try, except, else, finally
        # ------------------------------------------------------------
        # - try     : code that might raise an error.
        # - except  : runs only if that error occurs.
        # - else    : runs only if NO error occurred in 'try'.
        # - finally : ALWAYS runs (useful for cleanup).
        print("--- 9. Exception Handling (try, except, else, finally) ---")
        try:
            tokens_count = int("150")
        except ValueError:
            print("Conversion failed: not a valid integer.")
        else:
            print(f"Conversion succeeded! Token count = {tokens_count}")
        finally:
            print("Cleanup complete (finally block always runs).\n")

        # ------------------------------------------------------------
        # 10. Handling Common Exceptions
        # ------------------------------------------------------------
        print("--- 10. Handling Common Exceptions ---")

        # (a) FileNotFoundError
        try:
            with open(missing_file, "r", encoding="utf-8") as f:
                f.read()
        except FileNotFoundError:
            print("Caught FileNotFoundError: the requested file does not exist.")

        # (b) PermissionError (simulated safely so this demo runs on any machine)
        try:
            raise PermissionError("Write permission denied for protected system file.")
        except PermissionError as err:
            print(f"Caught simulated PermissionError (for teaching purposes): {err}")

        # (c) ValueError
        try:
            epochs = int("three")
        except ValueError:
            print("Caught ValueError: 'three' cannot be converted to an integer.")

        # (d) ZeroDivisionError
        try:
            average_loss = 100 / 0
        except ZeroDivisionError:
            print("Caught ZeroDivisionError: cannot divide by zero.\n")

        # ------------------------------------------------------------
        # 11. Raising Exceptions Using raise
        # ------------------------------------------------------------
        # Use 'raise' when your own code detects invalid data or state.
        print("--- 11. Raising Exceptions Using raise ---")

        def check_gpu_vram(vram_gb):
            # Reject booleans explicitly because bool is a subclass of int in Python
            if isinstance(vram_gb, bool) or not isinstance(vram_gb, (int, float)):
                raise TypeError("VRAM must be an int or float (not bool or text).")
            # Reject NaN and positive/negative infinity
            if not math.isfinite(vram_gb):
                raise ValueError("VRAM must be a finite number (not NaN or infinity).")
            # Require VRAM strictly greater than zero
            if vram_gb <= 0:
                raise ValueError("VRAM must be greater than zero.")
            return f"GPU VRAM validated: {vram_gb} GB"

        try:
            print(check_gpu_vram(4))
            print(check_gpu_vram(-2))
        except (TypeError, ValueError) as err:
            print(f"Caught raised {type(err).__name__}: {err}\n")

        # ------------------------------------------------------------
        # 12. Creating a Simple Custom Exception
        # ------------------------------------------------------------
        # Inherit from Python's built-in Exception class to make domain-specific errors.
        print("--- 12. Creating a Simple Custom Exception ---")

        class EmptyTopicError(Exception):
            """Custom exception raised when a study topic is blank."""

        def register_topic(topic_name):
            # Strip extra spaces from both ends before validating
            cleaned_topic = topic_name.strip()
            if not cleaned_topic:
                raise EmptyTopicError("Study topic cannot be blank.")
            return cleaned_topic

        try:
            cleaned = register_topic("  Agentic AI  ")
            print(f"Registered topic: '{cleaned}'")
            register_topic("   ")
        except EmptyTopicError as err:
            print(f"Caught custom EmptyTopicError: {err}\n")


# ============================================================
# PART B - MINI-PROJECT: AI STUDY NOTES MANAGER
# ============================================================


def get_notes_file_path():
    """Return the path to ai_study_notes.txt in the same folder as this script."""
    script_folder = Path(__file__).resolve().parent
    return script_folder / "ai_study_notes.txt"


def get_non_empty_text(prompt_message, empty_error_message):
    """Prompt until the user enters non-empty text."""
    while True:
        user_text = input(prompt_message).strip()
        if user_text:
            return user_text
        print(empty_error_message)


def add_study_note(notes_path):
    """Ask for a study note and append it safely to the notes file."""
    note_text = get_non_empty_text(
        "Enter your AI study note: ",
        "Note cannot be empty. Please type something before saving.",
    )
    try:
        with open(notes_path, "a", encoding="utf-8") as notes_file:
            notes_file.write(f"{note_text}\n")
        print(f"Saved note to {notes_path.name}.")
    except PermissionError:
        print("Permission denied: unable to write to the notes file.")
    except OSError as err:
        print(f"File error while saving note: {err}")


def read_saved_notes(notes_path):
    """Read and return non-empty note lines safely, or None if unreadable/missing."""
    try:
        with open(notes_path, "r", encoding="utf-8") as notes_file:
            return [line.strip() for line in notes_file if line.strip()]
    except FileNotFoundError:
        print("No notes file found yet. Add a note first (Option 1).")
        return None
    except PermissionError:
        print("Permission denied: unable to read the notes file.")
        return None
    except OSError as err:
        print(f"File error while reading notes: {err}")
        return None


def view_all_notes(notes_path):
    """Display all saved study notes with line numbers."""
    notes = read_saved_notes(notes_path)
    if notes is None:
        return
    if not notes:
        print("The notes file exists, but there are no notes saved yet.")
        return

    print("\n--- Saved AI Study Notes ---")
    for index, note in enumerate(notes, start=1):
        print(f"{index}. {note}")


def search_notes(notes_path):
    """Search saved notes by keyword (case-insensitive)."""
    notes = read_saved_notes(notes_path)
    if notes is None:
        return
    if not notes:
        print("No notes available to search.")
        return

    keyword = get_non_empty_text(
        "Enter keyword to search: ",
        "Search keyword cannot be empty. Please enter a word or phrase.",
    )
    keyword_lower = keyword.lower()

    matching_notes = [note for note in notes if keyword_lower in note.lower()]

    if not matching_notes:
        print(f"No notes matched '{keyword}'.")
        return

    print(f"\n--- Matching Notes for '{keyword}' ({len(matching_notes)} found) ---")
    for index, note in enumerate(matching_notes, start=1):
        print(f"{index}. {note}")


def display_menu():
    """Print the AI Study Notes Manager menu options."""
    print("\n=== AI Study Notes Manager ===")
    print("1. Add a study note")
    print("2. View all saved notes")
    print("3. Search notes by keyword")
    print("4. Exit")


def run_study_notes_manager():
    """Run the interactive menu loop for the AI Study Notes Manager."""
    notes_path = get_notes_file_path()
    print(f"Notes file location: {notes_path}")

    while True:
        display_menu()
        try:
            choice = int(input("Choose an option (1-4): "))
        except ValueError:
            print("Invalid input. Please enter a number from 1 to 4.")
            continue

        if choice == 1:
            add_study_note(notes_path)
        elif choice == 2:
            view_all_notes(notes_path)
        elif choice == 3:
            search_notes(notes_path)
        elif choice == 4:
            print("Goodbye! Keep learning and building AI projects.")
            break
        else:
            print("Invalid choice. Please select an option between 1 and 4.")


def main():
    """Run Part A concepts/examples followed by the Part B mini-project."""
    run_part_a_examples()
    run_study_notes_manager()


if __name__ == "__main__":
    main()
