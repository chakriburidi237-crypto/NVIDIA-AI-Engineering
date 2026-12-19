# NVIDIA AI Engineering
# Lesson 2: Operators in Python

# ============================================================
# Section 1: Arithmetic Operators
# ============================================================
# Arithmetic operators perform math on numbers (int or float).

print("--- Section 1: Arithmetic Operators ---")

first_number = 15
second_number = 4

print(f"Numbers: first_number = {first_number}, second_number = {second_number}")
print(f"Addition (+):       {first_number} + {second_number} = {first_number + second_number}")
print(f"Subtraction (-):    {first_number} - {second_number} = {first_number - second_number}")
print(f"Multiplication (*): {first_number} * {second_number} = {first_number * second_number}")
print(f"Division (/):       {first_number} / {second_number} = {first_number / second_number}")      # Always returns a float
print(f"Floor Division (//):{first_number} // {second_number} = {first_number // second_number}")   # Drops the decimal part
print(f"Modulus (%):        {first_number} % {second_number} = {first_number % second_number}")     # Remainder after division
print(f"Exponentiation (**):{first_number} ** {second_number} = {first_number ** second_number}")   # 15 to the power of 4
print()


# ============================================================
# Section 2: Comparison Operators
# ============================================================
# Comparison operators compare two values and ALWAYS return a bool (True or False).

print("--- Section 2: Comparison Operators ---")

student_score = 82
passing_score = 40

print(f"student_score = {student_score}, passing_score = {passing_score}")
print(f"Equal to (==):                 {student_score == passing_score}")
print(f"Not equal to (!=):             {student_score != passing_score}")
print(f"Greater than (>):              {student_score > passing_score}")
print(f"Less than (<):                 {student_score < passing_score}")
print(f"Greater than or equal to (>=): {student_score >= passing_score}")
print(f"Less than or equal to (<=):    {student_score <= passing_score}")
print()


# ============================================================
# Section 3: Logical Operators
# ============================================================
# Logical operators combine or flip boolean (True/False) conditions:
# - and : True only if BOTH conditions are True
# - or  : True if AT LEAST ONE condition is True
# - not : Reverses True to False, and False to True

print("--- Section 3: Logical Operators ---")

has_completed_assignments = True
has_minimum_attendance = False

print(f"has_completed_assignments = {has_completed_assignments}")
print(f"has_minimum_attendance = {has_minimum_attendance}")
print(f"Logical AND (both True?):      {has_completed_assignments and has_minimum_attendance}")
print(f"Logical OR (at least one?):    {has_completed_assignments or has_minimum_attendance}")
print(f"Logical NOT (flip attendance): {not has_minimum_attendance}")
print()


# ============================================================
# Section 4: Assignment Operators
# ============================================================
# Assignment operators store or update values inside a variable.
# Compound operators (like +=) are shortcuts for: x = x + value.

print("--- Section 4: Assignment Operators ---")

study_points = 10  # Basic assignment (=)
print(f"Initial study_points (=):  {study_points}")

study_points += 5  # Same as: study_points = study_points + 5
print(f"After += 5:                {study_points}")

study_points -= 3  # Same as: study_points = study_points - 3
print(f"After -= 3:                {study_points}")

study_points *= 2  # Same as: study_points = study_points * 2
print(f"After *= 2:                {study_points}")

study_points /= 4  # Same as: study_points = study_points / 4 (becomes float)
print(f"After /= 4:                {study_points}")

study_points //= 2  # Same as: study_points = study_points // 2
print(f"After //= 2:               {study_points}")

study_points %= 2   # Same as: study_points = study_points % 2
print(f"After %= 2:                {study_points}")

base_value = 3
base_value **= 3    # Same as: base_value = base_value ** 3
print(f"3 **= 3 (power assign):    {base_value}")
print()


# ============================================================
# Section 5: Mini Project - Student Performance Calculator
# ============================================================
# Combines input(), float(), arithmetic, comparison, and logical operators.
# Pass Rule:
#   1. Each subject mark must be at least 35.
#   2. Overall average mark must be at least 40.

print("--- Section 5: Student Performance Calculator ---")

# Step 1: Collect three subject marks from the user and convert to float
python_marks = float(input("Enter Python marks (out of 100): "))
math_marks = float(input("Enter Math marks (out of 100): "))
ai_basics_marks = float(input("Enter AI Basics marks (out of 100): "))

# Step 2: Calculate total and average using arithmetic operators
total_marks = python_marks + math_marks + ai_basics_marks
average_marks = total_marks / 3

# Step 3: Check pass eligibility using comparison and logical operators
minimum_subject_pass = 35
minimum_average_pass = 40

passed_all_subjects = (
    python_marks >= minimum_subject_pass
    and math_marks >= minimum_subject_pass
    and ai_basics_marks >= minimum_subject_pass
)
passed_average = average_marks >= minimum_average_pass
is_eligible_to_pass = passed_all_subjects and passed_average

# Step 4: Display the performance summary with f-strings
print("\n--- Performance Summary ---")
print(f"Total Marks:          {total_marks:.2f} / 300")
print(f"Average Marks:        {average_marks:.2f}%")
print(f"Passed All Subjects:  {passed_all_subjects} (>= {minimum_subject_pass} in each)")
print(f"Passed Average Check: {passed_average} (>= {minimum_average_pass}%)")
print(f"Pass Eligible:        {is_eligible_to_pass}")

if is_eligible_to_pass:
    print("Result: Congratulations! You are eligible to pass.")
else:
    print("Result: Not eligible to pass yet. Keep practicing!")
