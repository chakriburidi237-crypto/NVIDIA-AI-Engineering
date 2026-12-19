# NVIDIA AI Engineering
# Lesson 3: Conditional Statements (if, elif, else)

# ============================================================
# Exercise 1: Age Eligibility Checker (if-else)
# ============================================================
# An if-else statement chooses between two paths:
# - The 'if' block runs when the condition is True.
# - The 'else' block runs when the condition is False.

print("--- Exercise 1: Age Eligibility Checker ---")

user_age = int(input("Enter your age: "))
minimum_age = 18

if user_age >= minimum_age:
    print(f"Age {user_age}: Eligible! You meet the minimum age of {minimum_age}.")
else:
    years_left = minimum_age - user_age
    print(f"Age {user_age}: Not eligible yet. You need {years_left} more year(s).")
print()


# ============================================================
# Exercise 2: Positive, Negative, or Zero (if-elif-else)
# ============================================================
# Use if-elif-else when there are three or more possible outcomes.
# Python checks conditions from top to bottom and runs the first True block.

print("--- Exercise 2: Positive, Negative, or Zero ---")

number = float(input("Enter any number: "))

if number > 0:
    print(f"{number} is a Positive number.")
elif number < 0:
    print(f"{number} is a Negative number.")
else:
    print(f"{number} is Zero.")
print()


# ============================================================
# Exercise 3: Grade Calculator (Multiple Conditions)
# ============================================================
# Multiple elif branches let us map a score range to a letter grade.
# Using 'or' also lets us catch invalid scores outside 0 to 100.

print("--- Exercise 3: Grade Calculator ---")

exam_score = float(input("Enter your exam score (0 to 100): "))

if exam_score < 0 or exam_score > 100:
    print(f"Invalid score ({exam_score}). Please enter a value between 0 and 100.")
elif exam_score >= 90:
    print(f"Score {exam_score:.1f} -> Grade: A+ (Outstanding)")
elif exam_score >= 80:
    print(f"Score {exam_score:.1f} -> Grade: A (Excellent)")
elif exam_score >= 70:
    print(f"Score {exam_score:.1f} -> Grade: B (Good)")
elif exam_score >= 60:
    print(f"Score {exam_score:.1f} -> Grade: C (Average)")
elif exam_score >= 40:
    print(f"Score {exam_score:.1f} -> Grade: D (Pass)")
else:
    print(f"Score {exam_score:.1f} -> Grade: F (Fail)")
print()


# ============================================================
# Exercise 4: Student Result System (Three Subject Marks)
# ============================================================
# Rules:
# 1. Calculate total and average across three subjects.
# 2. Student must score at least 35 in EACH subject to pass.
# 3. Assign a grade using the average ONLY if all subjects are passed.

print("--- Exercise 4: Student Result System ---")

# Step 1: Take three subject marks as float inputs
python_marks = float(input("Enter Python marks (0-100): "))
math_marks = float(input("Enter Mathematics marks (0-100): "))
ai_marks = float(input("Enter AI Fundamentals marks (0-100): "))

# Step 2: Calculate total and average
total_marks = python_marks + math_marks + ai_marks
average_marks = total_marks / 3

# Step 3: Check if every subject meets the minimum passing mark (35)
passing_mark_per_subject = 35
passed_python = python_marks >= passing_mark_per_subject
passed_math = math_marks >= passing_mark_per_subject
passed_ai = ai_marks >= passing_mark_per_subject

passed_all_subjects = passed_python and passed_math and passed_ai

# Step 4: Determine result status and assign grade only if all subjects passed
print("\n--- Final Result Report ---")
print(f"Total Marks:   {total_marks:.2f} / 300")
print(f"Average Marks: {average_marks:.2f}%")

if passed_all_subjects:
    # All subjects >= 35, so we assign a grade from the average
    if average_marks >= 90:
        final_grade = "A+"
    elif average_marks >= 80:
        final_grade = "A"
    elif average_marks >= 70:
        final_grade = "B"
    elif average_marks >= 60:
        final_grade = "C"
    elif average_marks >= 50:
        final_grade = "D"
    else:
        final_grade = "E (Pass)"

    print("Status:        PASS")
    print(f"Final Grade:   {final_grade}")
    print("Message:       Congratulations! You passed all subjects.")
else:
    # At least one subject is below 35 -> do not assign a passing grade
    print("Status:        FAIL")
    print("Final Grade:   Not Assigned (failed subject requirement)")
    print(
        f"Message:       You need at least {passing_mark_per_subject} marks "
        "in every subject to pass."
    )
