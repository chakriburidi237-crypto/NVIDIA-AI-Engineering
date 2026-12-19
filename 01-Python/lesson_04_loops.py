# NVIDIA AI Engineering
# Lesson 4: Loops (for, while, break, continue, and Nested Loops)

import random  # Built-in module for generating random numbers


# ============================================================
# Exercise 1: Print Numbers from 1 to 20 (for loop)
# ============================================================
# range(1, 21) starts at 1 and stops BEFORE 21 (so it gives 1 to 20).

print("--- Exercise 1: Numbers from 1 to 20 ---")

for current_number in range(1, 21):
    print(f"{current_number}", end=" ")
print("\n")


# ============================================================
# Exercise 2: Multiplication Table (for loop + range)
# ============================================================
# Multiply the chosen number by values 1 through 10.

print("--- Exercise 2: Multiplication Table ---")

while True:
    try:
        table_number = int(input("Enter a whole number for its multiplication table: "))
        break  # Valid integer (positive, zero, or negative); exit input loop
    except ValueError:
        print("Invalid input. Please enter a whole number (e.g., 5, 0, or -3).")

for multiplier in range(1, 11):
    product = table_number * multiplier
    print(f"{table_number} x {multiplier} = {product}")
print()


# ============================================================
# Exercise 3: Sum from 1 to N (while loop)
# ============================================================
# A while loop keeps running as long as its condition is True.
# Always update the counter variable so the loop does not run forever.

print("--- Exercise 3: Sum from 1 to N ---")

while True:
    try:
        target_n = int(input("Enter a positive whole number N: "))
        if target_n > 0:
            break  # Valid positive integer entered; exit input loop
        print("Please enter a positive integer greater than 0.")
    except ValueError:
        print("Invalid input. Please enter a positive whole number (e.g., 5).")

running_total = 0
counter = 1

while counter <= target_n:
    running_total += counter  # Add current counter value to total
    counter += 1              # Move to the next number

print(f"The sum of numbers from 1 to {target_n} is {running_total}.")
print()


# ============================================================
# Exercise 4: Demonstrate break and continue
# ============================================================
# - continue: skips the rest of the current iteration and moves to the next one.
# - break: exits the loop immediately.

print("--- Exercise 4: break and continue ---")

print("Using continue (print only odd numbers from 1 to 10):")
for number in range(1, 11):
    if number % 2 == 0:
        continue  # Skip even numbers
    print(f"{number}", end=" ")
print()

print("Using break (stop the loop when number reaches 6):")
for number in range(1, 11):
    if number == 6:
        print("(Stopped at 6 using break)")
        break  # Exit the loop right away
    print(f"{number}", end=" ")
print("\n")


# ============================================================
# Exercise 5: Triangle Pattern (Nested Loops)
# ============================================================
# A nested loop is a loop inside another loop.
# - Outer loop controls the row number.
# - Inner loop prints stars (*) for that row.

print("--- Exercise 5: Triangle Pattern ---")

triangle_rows = 5

for row in range(1, triangle_rows + 1):
    for star in range(row):
        print("*", end=" ")
    print()  # Move to the next line after finishing each row
print()


# ============================================================
# Mini Project: Number Guessing Game (random module)
# ============================================================
# Rules:
# - Computer picks a random secret number between 1 and 10.
# - Give "Too high!" or "Too low!" hints after each guess.
# - Count total attempts and stop when the user guesses correctly.

print("--- Mini Project: Number Guessing Game ---")
print("I have picked a secret number between 1 and 10. Can you guess it?")

secret_number = random.randint(1, 10)
attempt_count = 0

while True:
    try:
        user_guess = int(input("Enter your guess (1-10): "))
    except ValueError:
        print("Invalid input. Please enter a whole number between 1 and 10.")
        continue  # Do not count non-integer input as an attempt

    if user_guess < 1 or user_guess > 10:
        print("Out of range! Please enter a number from 1 to 10.")
        continue  # Do not count out-of-range guesses as an attempt

    attempt_count += 1  # Increment only for valid guesses (1 to 10)

    if user_guess < secret_number:
        print(f"{user_guess} is too low! Try a higher number.")
    elif user_guess > secret_number:
        print(f"{user_guess} is too high! Try a lower number.")
    else:
        print(
            f"Congratulations! You guessed {secret_number} correctly "
            f"in {attempt_count} attempt(s)!"
        )
        break  # End the game once the user guesses correctly
