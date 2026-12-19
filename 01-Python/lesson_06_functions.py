# NVIDIA AI Engineering
# Lesson 6: Python Functions

# ============================================================
# Section 1: Defining Functions Using def
# ============================================================
# A function is a reusable block of code that performs one specific task.
# Use 'def' followed by the function name and parentheses ().
# The code inside a function runs only when you CALL it.

print("--- Section 1: Defining Functions Using def ---")


def show_welcome_banner():
    """Print a simple welcome message for the lesson."""
    print("Welcome to Lesson 6: Mastering Python Functions!")


show_welcome_banner()  # Calling the function
print()


# ============================================================
# Section 2: Parameters and Arguments
# ============================================================
# - Parameter: the variable name listed inside the function definition.
# - Argument: the actual value passed into the function when calling it.

print("--- Section 2: Parameters and Arguments ---")


def greet_student(student_name, topic):
    """Display a personalized study greeting using two parameters."""
    print(f"Hello, {student_name}! Today's focus is: {topic}.")


# Passing arguments positionally (order matches the parameters)
greet_student("Aarav", "Python Functions")
greet_student("Diya", "RAG Pipelines")
print()


# ============================================================
# Section 3: Return Values
# ============================================================
# Use 'return' to send a calculated result back to the caller,
# so it can be stored in a variable or reused in other expressions.

print("--- Section 3: Return Values ---")


def calculate_square(number):
    """Return the square of a number."""
    return number * number


def add_two_numbers(first_num, second_num):
    """Return the sum of two numbers."""
    result = first_num + second_num
    return result


squared_value = calculate_square(6)
sum_value = add_two_numbers(15, 25)
print(f"Square of 6 (returned):     {squared_value}")
print(f"Sum of 15 + 25 (returned):  {sum_value}")
print()


# ============================================================
# Section 4: Default Arguments
# ============================================================
# A parameter can have a default value. If the caller omits that
# argument, Python automatically uses the default.

print("--- Section 4: Default Arguments ---")


def configure_study_session(topic, duration_minutes=45):
    """Display a study plan with a default session duration of 45 minutes."""
    print(f"Topic: {topic} | Duration: {duration_minutes} minutes")


configure_study_session("LLM Prompting")       # Uses default (45)
configure_study_session("Vector Search", 60)   # Overrides default with 60
print()


# ============================================================
# Section 5: Keyword Arguments
# ============================================================
# Keyword arguments let you pass values by parameter name (name=value).
# This improves readability and removes dependence on parameter order.

print("--- Section 5: Keyword Arguments ---")


def create_gpu_profile(gpu_model, vram_gb, system_ram_gb):
    """Print a summary of a hardware setup."""
    print(f"GPU: {gpu_model} | VRAM: {vram_gb} GB | System RAM: {system_ram_gb} GB")


# Arguments passed in a different order using explicit parameter names
create_gpu_profile(system_ram_gb=16, gpu_model="NVIDIA RTX 3050", vram_gb=4)
print()


# ============================================================
# Section 6: Local and Global Scope
# ============================================================
# - Global variable: created outside any function; readable anywhere.
# - Local variable: created inside a function; exists ONLY while that
#   function runs and does not overwrite a global variable of the same name.

print("--- Section 6: Local and Global Scope ---")

course_name = "NVIDIA AI Engineering"  # Global variable


def show_scope_example():
    """Demonstrate local vs. global variables."""
    lesson_title = "Functions and Scope"  # Local variable
    course_name = "Local Shadow Course"   # Local variable (does NOT change global)
    print(f"Inside function -> course_name:  {course_name}")
    print(f"Inside function -> lesson_title: {lesson_title}")


show_scope_example()
print(f"Outside function -> course_name: {course_name} (global unchanged)")
print()


# ============================================================
# Section 7: Lambda Functions
# ============================================================
# A lambda is a small, single-line anonymous function:
#   lambda arguments: expression
# Useful for short calculations or sorting keys.

print("--- Section 7: Lambda Functions ---")

double_value = lambda x: x * 2
percentage_score = lambda obtained, total: (obtained / total) * 100

print(f"double_value(12):             {double_value(12)}")
print(f"percentage_score(425, 500):   {percentage_score(425, 500):.2f}%")

# Practical use: sorting (subject, score) pairs by score (index 1)
sample_scores = [("Math", 88), ("Python", 95), ("AI Basics", 79)]
sorted_scores = sorted(sample_scores, key=lambda item: item[1], reverse=True)
print(f"Sorted scores (high to low):  {sorted_scores}")
print()


# ============================================================
# Section 8: Mini Project - Reusable Student Performance Calculator
# ============================================================
# Uses reusable helper functions for input validation, calculations,
# pass/fail evaluation (>= 35 in EVERY subject), and reporting.

print("--- Section 8: Reusable Student Performance Calculator ---")


def get_non_empty_name(prompt_text):
    """Prompt until the user enters a non-empty name."""
    while True:
        name = input(prompt_text).strip()
        if name:
            return name
        print("Name cannot be empty. Please try again.")


def get_valid_mark(subject_name):
    """Prompt until the user enters a numeric mark between 0 and 100."""
    while True:
        try:
            mark = float(input(f"Enter marks for {subject_name} (0-100): "))
            if 0 <= mark <= 100:
                return mark
            print("Invalid range. Please enter a mark between 0 and 100.")
        except ValueError:
            print("Invalid input. Please enter a numeric value (e.g., 78 or 85.5).")


def calculate_total(marks):
    """Return the sum of all marks in the list."""
    return sum(marks)


def calculate_average(marks):
    """Return the arithmetic mean of marks (0.0 if list is empty)."""
    if not marks:
        return 0.0
    return calculate_total(marks) / len(marks)


def find_highest(marks):
    """Return the highest mark from the list."""
    if not marks:
        return 0.0
    return max(marks)


def find_lowest(marks):
    """Return the lowest mark from the list."""
    if not marks:
        return 0.0
    return min(marks)


def check_pass_status(marks, passing_mark=35):
    """Return True only if every subject mark is at least passing_mark (35)."""
    if not marks:
        return False
    for mark in marks:
        if mark < passing_mark:
            return False
    return True


def display_result_report(student_name, subject_marks, passing_mark=35):
    """Compute metrics with reusable functions and print the final report."""
    marks_list = list(subject_marks.values())

    total_marks = calculate_total(marks_list)
    average_marks = calculate_average(marks_list)
    highest_mark = find_highest(marks_list)
    lowest_mark = find_lowest(marks_list)
    has_passed = check_pass_status(marks_list, passing_mark=passing_mark)

    status_label = "PASS" if has_passed else "FAIL"
    failed_subjects = [
        subject for subject, mark in subject_marks.items() if mark < passing_mark
    ]

    print("\n============================================================")
    print(f"Student Performance Report: {student_name}")
    print("============================================================")
    for subject, mark in subject_marks.items():
        subject_status = "PASS" if mark >= passing_mark else f"FAIL (< {passing_mark})"
        print(f"  {subject:<16}: {mark:>6.2f} / 100  [{subject_status}]")

    print("------------------------------------------------------------")
    print(f"Total Marks:     {total_marks:.2f} / {len(subject_marks) * 100}")
    print(f"Average Marks:   {average_marks:.2f}%")
    print(f"Highest Mark:    {highest_mark:.2f}")
    print(f"Lowest Mark:     {lowest_mark:.2f}")
    print(f"Overall Status:  {status_label}")

    if failed_subjects:
        print(f"Failed Subjects: {', '.join(failed_subjects)} (min {passing_mark} required)")
    else:
        print(f"Message:         Great job! Every subject scored at least {passing_mark}.")
    print("============================================================")


def run_student_performance_calculator():
    """Run the interactive Student Performance Calculator workflow."""
    subjects = ("Python", "Mathematics", "Data Structures", "AI Basics", "Databases")
    student_name = get_non_empty_name("Enter student name: ")

    subject_marks = {}
    for subject in subjects:
        subject_marks[subject] = get_valid_mark(subject)

    display_result_report(student_name, subject_marks, passing_mark=35)


# Entry point guard so functions can also be imported safely into future lessons
if __name__ == "__main__":
    run_student_performance_calculator()
