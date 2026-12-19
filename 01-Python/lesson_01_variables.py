# NVIDIA AI Engineering
# Lesson 1: Variables, Data Types, and User Input

# ============================================================
# Exercise 1: Student Information Using Variables
# ============================================================
# A variable is a named container that stores a value in memory.
# Use clear, lowercase names with underscores (snake_case).

print("--- Exercise 1: Student Information ---")

student_name = "AI Engineering Student"   # Stores text (string)
degree = "BTech"                          # Stores degree name
current_year = 1                          # Stores a whole number (integer)
specialization = "Generative AI, LLMs, RAG, and Agentic AI"

# Display the stored values using print()
print("Student Name:", student_name)
print("Degree:", degree)
print("Year:", current_year)
print("Specialization:", specialization)
print()  # Prints a blank line to separate exercises


# ============================================================
# Exercise 2: Four Basic Data Types and type() Output
# ============================================================
# Python has four foundational data types:
# 1. str   -> Text wrapped in quotes
# 2. int   -> Whole numbers (positive, negative, or zero)
# 3. float -> Numbers with a decimal point
# 4. bool  -> Logical values: True or False

print("--- Exercise 2: Four Basic Data Types ---")

learning_topic = "Python Basics"   # str (string)
gpu_vram_gb = 4                    # int (integer)
python_version = "3.13"             # float (floating-point number)
is_beginner = True                 # bool (boolean)

# type() tells us what kind of data a variable holds
print("learning_topic:", learning_topic, "| Type:", type(learning_topic))
print("gpu_vram_gb:", gpu_vram_gb, "| Type:", type(gpu_vram_gb))
print("python_version:", python_version, "| Type:", type(python_version))
print("is_beginner:", is_beginner, "| Type:", type(is_beginner))
print()


# ============================================================
# Exercise 3: User Input with int() and float() Conversions
# ============================================================
# input() pauses the program and waits for the user to type something.
# IMPORTANT: input() ALWAYS returns a string (str), even if you type digits.
# To do math with user input, convert it using int() or float().

print("--- Exercise 3: User Input and Type Conversion ---")

# Step 1: Read text input (stays as str)
learner_name = input("Enter your name: ")

# Step 2: Read a whole number as text, then convert it to int
age_text = input("Enter your age (whole number): ")
age = int(age_text)  # Converts string like "19" into integer 19

# Step 3: Read a decimal number as text, then convert it to float
hours_text = input("Enter daily study hours (e.g., 2.5): ")
daily_hours = float(hours_text)  # Converts string like "2.5" into float 2.5

# Step 4: Use the converted numbers in simple calculations
age_next_year = age + 1
weekly_hours = daily_hours * 7

# Step 5: Print the results and verify the converted types
print()
print(f"Hello, {learner_name}!")
print("Next year, you will be", age_next_year, "years old. | Type of age:", type(age))
print("Weekly study target:", weekly_hours, "hours. | Type of daily_hours:", type(daily_hours))
