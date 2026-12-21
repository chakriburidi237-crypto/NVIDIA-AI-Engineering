# NVIDIA AI Engineering
# Lesson 10: Python Mini-Project - AI Engineering Student Toolkit

from datetime import datetime
import json
import math
import os
from pathlib import Path
import tempfile


DATA_FILENAME = "student_toolkit_data.json"


class StudentToolkit:
    """Manages study tasks, study sessions, progress stats, and JSON storage."""

    def __init__(self, data_path):
        """Initialize the toolkit and load existing data safely."""
        # Encapsulated (internal) attributes use a leading underscore by convention
        self._data_path = Path(data_path)
        self._tasks = []
        self._sessions = []
        self._storage_locked = False
        self._load_data()

    def _load_data(self):
        """Load tasks and sessions from JSON, or create initial file if missing."""
        if not self._data_path.exists():
            # Create initial empty JSON file only when no data file exists yet
            self._save_data()
            return

        try:
            with open(self._data_path, "r", encoding="utf-8") as file_in:
                raw_data = json.load(file_in)
        except json.JSONDecodeError as err:
            self._storage_locked = True
            print(
                f"Warning: '{self._data_path.name}' contains malformed JSON "
                f"(line {err.lineno}, col {err.colno})."
            )
            print("Existing file was NOT overwritten. Fix or remove it to enable saving.")
            return
        except (PermissionError, OSError) as err:
            self._storage_locked = True
            print(f"Warning: Could not read '{self._data_path.name}': {err}")
            return

        if not isinstance(raw_data, dict):
            self._storage_locked = True
            print(
                f"Warning: '{self._data_path.name}' must hold a JSON object. "
                "Existing file was NOT overwritten."
            )
            return

        raw_tasks = raw_data.get("tasks")
        raw_sessions = raw_data.get("sessions")
        if not isinstance(raw_tasks, list) or not isinstance(raw_sessions, list):
            self._storage_locked = True
            print(
                f"Warning: '{self._data_path.name}' is missing valid 'tasks' or "
                "'sessions' lists. Existing file was NOT overwritten."
            )
            return

        tasks, invalid_task_count = self._sanitize_tasks(raw_tasks)
        sessions, invalid_session_count = self._sanitize_sessions(raw_sessions)
        self._tasks = tasks
        self._sessions = sessions

        if invalid_task_count > 0 or invalid_session_count > 0:
            # Lock storage so invalid records on disk are not silently erased
            self._storage_locked = True
            print(
                f"Warning: Found {invalid_task_count} invalid task record(s) and "
                f"{invalid_session_count} invalid session record(s) in '{self._data_path.name}'."
            )
            print("Storage is locked to preserve the original JSON file for recovery.")

    def _sanitize_tasks(self, raw_tasks):
        """Keep valid tasks and count invalid or duplicate-ID records."""
        valid_tasks = []
        seen_ids = set()
        invalid_count = 0

        for item in raw_tasks:
            if not isinstance(item, dict):
                invalid_count += 1
                continue
            task_id = item.get("id")
            title = item.get("title")
            completed = item.get("completed")
            if (
                isinstance(task_id, int)
                and not isinstance(task_id, bool)
                and task_id > 0
                and task_id not in seen_ids
                and isinstance(title, str)
                and title.strip()
                and isinstance(completed, bool)
            ):
                seen_ids.add(task_id)
                valid_tasks.append(
                    {
                        "id": task_id,
                        "title": title.strip(),
                        "completed": completed,
                    }
                )
            else:
                invalid_count += 1

        return valid_tasks, invalid_count

    def _parse_valid_duration(self, duration_hours):
        """Validate a positive finite duration and convert it safely to float."""
        if isinstance(duration_hours, bool) or not isinstance(duration_hours, (int, float)):
            raise TypeError("Duration must be an int or float (not bool or text).")

        try:
            # Convert to float BEFORE math.isfinite() because huge integers
            # (such as 10**400) raise OverflowError inside math.isfinite().
            duration_float = float(duration_hours)
        except OverflowError as err:
            raise ValueError(
                "Duration is too large to represent as a finite float."
            ) from err

        if not math.isfinite(duration_float) or duration_float <= 0:
            raise ValueError("Duration must be a finite positive number.")

        return duration_float

    def _sanitize_sessions(self, raw_sessions):
        """Keep valid study sessions and count invalid or overflowing records."""
        valid_sessions = []
        invalid_count = 0
        running_hours = 0.0

        for item in raw_sessions:
            if not isinstance(item, dict):
                invalid_count += 1
                continue
            topic = item.get("topic")
            duration = item.get("duration_hours")
            recorded_at = item.get("recorded_at", "Unknown date")
            if not (
                isinstance(topic, str)
                and topic.strip()
                and isinstance(recorded_at, str)
            ):
                invalid_count += 1
                continue

            try:
                duration_float = self._parse_valid_duration(duration)
            except (OverflowError, TypeError, ValueError):
                invalid_count += 1
                continue

            if not math.isfinite(running_hours + duration_float):
                invalid_count += 1
                continue

            running_hours += duration_float
            valid_sessions.append(
                {
                    "topic": topic.strip(),
                    "duration_hours": duration_float,
                    "recorded_at": recorded_at,
                }
            )

        return valid_sessions, invalid_count

    def _save_data(self):
        """Atomically save tasks and sessions to JSON unless storage is locked."""
        if self._storage_locked:
            print(
                "Save skipped: existing data file is locked due to an earlier "
                "read/validation error so your original file is preserved."
            )
            return False

        payload = {
            "tasks": self._tasks,
            "sessions": self._sessions,
        }
        temp_path = None
        try:
            # Write to a temp file in the same directory so os.replace() is atomic
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._data_path.parent,
                prefix=f".{self._data_path.stem}_",
                suffix=".tmp",
                delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)
                # allow_nan=False prevents NaN or Infinity from ever being written to JSON
                json.dump(payload, temp_file, indent=2, allow_nan=False)
                temp_file.flush()

            os.replace(temp_path, self._data_path)
            return True
        except (TypeError, ValueError, PermissionError, OSError) as err:
            print(f"Error saving data to '{self._data_path.name}': {err}")
            if temp_path is not None and temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass
            return False

    def _generate_next_task_id(self):
        """Return the next positive integer task ID."""
        if not self._tasks:
            return 1
        return max(task["id"] for task in self._tasks) + 1

    # ------------------------------------------------------------
    # Task Manager Methods
    # ------------------------------------------------------------

    def add_task(self, title):
        """Validate and add a new study task; roll back if saving fails."""
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Task name cannot be empty.")

        new_task = {
            "id": self._generate_next_task_id(),
            "title": title.strip(),
            "completed": False,
        }
        self._tasks.append(new_task)
        if not self._save_data():
            # Roll back in-memory list so memory stays consistent with disk
            self._tasks.pop()
            return None
        return dict(new_task)

    def get_tasks(self):
        """Return a shallow copy of all stored study tasks."""
        return [dict(task) for task in self._tasks]

    def mark_task_completed(self, task_id):
        """Mark the matching task ID as completed; roll back if saving fails."""
        if isinstance(task_id, bool) or not isinstance(task_id, int) or task_id <= 0:
            raise ValueError("Task ID must be a positive whole number.")

        for task in self._tasks:
            if task["id"] == task_id:
                if task["completed"]:
                    return True, f"Task #{task_id} ('{task['title']}') is already completed."
                task["completed"] = True
                if not self._save_data():
                    # Roll back completion change so in-memory state matches disk
                    task["completed"] = False
                    return False, f"Failed to save completion for task #{task_id}. Change reverted."
                return True, f"Marked and saved task #{task_id} ('{task['title']}') as completed."

        raise LookupError(f"No task found with ID {task_id}.")

    # ------------------------------------------------------------
    # Study Tracker Methods
    # ------------------------------------------------------------

    def record_study_session(self, topic, duration_hours):
        """Validate and record a study session; roll back if saving fails."""
        if not isinstance(topic, str) or not topic.strip():
            raise ValueError("Study topic cannot be empty.")

        duration_float = self._parse_valid_duration(duration_hours)

        current_total_hours = 0.0
        for session in self._sessions:
            next_total = current_total_hours + session["duration_hours"]
            if not math.isfinite(next_total):
                raise ValueError(
                    "Existing study hours already exceed the finite float limit."
                )
            current_total_hours = next_total

        if not math.isfinite(current_total_hours + duration_float):
            raise ValueError(
                "Adding this duration would overflow total study hours to infinity."
            )

        new_session = {
            "topic": topic.strip(),
            "duration_hours": duration_float,
            "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        self._sessions.append(new_session)
        if not self._save_data():
            # Roll back in-memory list so memory stays consistent with disk
            self._sessions.pop()
            return None
        return dict(new_session)

    def get_sessions(self):
        """Return a shallow copy of all recorded study sessions."""
        return [dict(session) for session in self._sessions]

    # ------------------------------------------------------------
    # Progress Dashboard Method
    # ------------------------------------------------------------

    def get_dashboard_summary(self):
        """Compute and return task completion and finite study hour statistics."""
        total_tasks = len(self._tasks)
        completed_tasks = sum(1 for task in self._tasks if task["completed"])
        pending_tasks = total_tasks - completed_tasks

        completion_percentage = (
            (completed_tasks / total_tasks) * 100.0 if total_tasks > 0 else 0.0
        )

        # Accumulate study hours while excluding any session that causes float overflow
        total_study_hours = 0.0
        excluded_overflow_sessions = 0
        for session in self._sessions:
            next_total = total_study_hours + session["duration_hours"]
            if not math.isfinite(next_total):
                excluded_overflow_sessions += 1
                continue
            total_study_hours = next_total

        # Collect unique study topics while preserving order of first appearance
        unique_topics = []
        seen_topics_lower = set()
        for session in self._sessions:
            topic_key = session["topic"].lower()
            if topic_key not in seen_topics_lower:
                seen_topics_lower.add(topic_key)
                unique_topics.append(session["topic"])

        return {
            "total_tasks": total_tasks,
            "completed_tasks": completed_tasks,
            "pending_tasks": pending_tasks,
            "completion_percentage": completion_percentage,
            "total_study_hours": total_study_hours,
            "excluded_overflow_sessions": excluded_overflow_sessions,
            "total_sessions": len(self._sessions),
            "topics": unique_topics,
        }


# ============================================================
# Input Validation Helper Functions
# ============================================================


def prompt_non_empty_text(prompt_message):
    """Prompt until non-empty text is entered, or return None if user types 'back'."""
    while True:
        user_input = input(prompt_message).strip()
        if user_input.lower() == "back":
            return None
        if user_input:
            return user_input
        print("Input cannot be empty. Please try again (or type 'back' to cancel).")


def prompt_positive_int(prompt_message):
    """Prompt for a positive integer, or return None if user types 'back'."""
    while True:
        raw_input = input(prompt_message).strip()
        if raw_input.lower() == "back":
            return None
        try:
            value = int(raw_input)
        except ValueError:
            print("Invalid input. Enter a positive whole number (or type 'back' to cancel).")
            continue

        if value <= 0:
            print("Please enter a number greater than 0 (or type 'back' to cancel).")
            continue
        return value


def prompt_positive_finite_float(prompt_message):
    """Prompt for a finite positive number, rejecting NaN, infinity, and <= 0."""
    while True:
        raw_input = input(prompt_message).strip()
        if raw_input.lower() == "back":
            return None
        try:
            value = float(raw_input)
        except ValueError:
            print("Invalid input. Enter a numeric value like 1.5 (or type 'back' to cancel).")
            continue

        # Reject NaN, +inf, and -inf explicitly
        if not math.isfinite(value):
            print("Invalid number. NaN and infinity are not allowed.")
            continue
        if value <= 0:
            print("Duration must be greater than 0 (or type 'back' to cancel).")
            continue
        return value


# ============================================================
# CLI Menu Actions
# ============================================================


def handle_add_task(toolkit):
    """Prompt for a task title and add it to the toolkit."""
    print("\n--- Add Study Task ---")
    title = prompt_non_empty_text("Enter task name (or 'back' to return to menu): ")
    if title is None:
        print("Returned to main menu.")
        return

    task = toolkit.add_task(title)
    if task is None:
        print("Task was NOT saved. Please resolve the storage issue above.")
        return
    print(f"Added and saved task #{task['id']}: {task['title']}")


def handle_view_tasks(toolkit):
    """Display all study tasks with ID and completion status."""
    print("\n--- All Study Tasks ---")
    tasks = toolkit.get_tasks()
    if not tasks:
        print("No study tasks added yet.")
        return

    for task in tasks:
        status_label = "DONE" if task["completed"] else "PENDING"
        print(f"  [{status_label:<7}] ID {task['id']}: {task['title']}")


def handle_mark_task_completed(toolkit):
    """Show tasks, prompt for a valid task ID, and mark it completed."""
    print("\n--- Mark Task as Completed ---")
    tasks = toolkit.get_tasks()
    if not tasks:
        print("No study tasks available to complete.")
        return

    handle_view_tasks(toolkit)
    while True:
        task_id = prompt_positive_int(
            "\nEnter task ID to mark completed (or 'back' to return to menu): "
        )
        if task_id is None:
            print("Returned to main menu.")
            return

        try:
            saved, message = toolkit.mark_task_completed(task_id)
            print(message)
            return
        except LookupError as err:
            print(f"{err} Please choose an ID from the list above.")


def handle_record_study_session(toolkit):
    """Prompt for a study topic and duration in hours, then save the session."""
    print("\n--- Record Study Session ---")
    topic = prompt_non_empty_text("Enter study topic (or 'back' to return to menu): ")
    if topic is None:
        print("Returned to main menu.")
        return

    while True:
        duration_hours = prompt_positive_finite_float(
            "Enter duration in hours, e.g., 1.5 (or 'back' to return to menu): "
        )
        if duration_hours is None:
            print("Returned to main menu.")
            return

        try:
            session = toolkit.record_study_session(topic, duration_hours)
            break
        except (TypeError, ValueError) as err:
            print(f"Cannot record session: {err} Please enter a smaller duration.")

    if session is None:
        print("Study session was NOT saved. Please resolve the storage issue above.")
        return
    print(
        f"Recorded and saved session: '{session['topic']}' for "
        f"{session['duration_hours']:.2f} hour(s)."
    )


def handle_view_study_sessions(toolkit):
    """Display all recorded study sessions."""
    print("\n--- Recorded Study Sessions ---")
    sessions = toolkit.get_sessions()
    if not sessions:
        print("No study sessions recorded yet.")
        return

    for index, session in enumerate(sessions, start=1):
        print(
            f"  {index}. [{session['recorded_at']}] "
            f"{session['topic']} - {session['duration_hours']:.2f} hour(s)"
        )


def handle_progress_dashboard(toolkit):
    """Display overall task progress, study hours, and topics."""
    summary = toolkit.get_dashboard_summary()

    print("\n============================================================")
    print("AI ENGINEERING STUDENT PROGRESS DASHBOARD")
    print("============================================================")
    print(f"Total Tasks:            {summary['total_tasks']}")
    print(f"Completed Tasks:        {summary['completed_tasks']}")
    print(f"Pending Tasks:          {summary['pending_tasks']}")
    print(f"Completion Rate:        {summary['completion_percentage']:.1f}%")
    print("------------------------------------------------------------")
    print(f"Total Study Sessions:   {summary['total_sessions']}")
    print(f"Total Study Hours:      {summary['total_study_hours']:.2f} hour(s)")
    if summary["excluded_overflow_sessions"] > 0:
        print(
            f"Note:                   {summary['excluded_overflow_sessions']} session(s) "
            "excluded from total hours to prevent numeric overflow."
        )
    if summary["topics"]:
        print(f"Study Topics Covered:   {', '.join(summary['topics'])}")
    else:
        print("Study Topics Covered:   None yet")
    print("============================================================")


def display_menu():
    """Display the main CLI menu."""
    print("\n=== AI Engineering Student Toolkit ===")
    print("1. Add a study task")
    print("2. View all tasks")
    print("3. Mark a task as completed")
    print("4. Record a study session")
    print("5. View recorded study sessions")
    print("6. View progress dashboard")
    print("7. Exit")


def main():
    """Initialize the toolkit and run the interactive CLI menu loop."""
    data_file_path = Path(__file__).resolve().parent / DATA_FILENAME
    toolkit = StudentToolkit(data_file_path)
    print(f"Toolkit data file: {data_file_path}")

    while True:
        display_menu()
        try:
            choice = int(input("Choose an option (1-7): "))
        except ValueError:
            print("Invalid input. Please enter a whole number between 1 and 7.")
            continue

        if choice == 1:
            handle_add_task(toolkit)
        elif choice == 2:
            handle_view_tasks(toolkit)
        elif choice == 3:
            handle_mark_task_completed(toolkit)
        elif choice == 4:
            handle_record_study_session(toolkit)
        elif choice == 5:
            handle_view_study_sessions(toolkit)
        elif choice == 6:
            handle_progress_dashboard(toolkit)
        elif choice == 7:
            print("Goodbye! Keep learning and building your AI Engineering skills.")
            break
        else:
            print("Invalid choice. Please select an option from 1 to 7.")


if __name__ == "__main__":
    main()
