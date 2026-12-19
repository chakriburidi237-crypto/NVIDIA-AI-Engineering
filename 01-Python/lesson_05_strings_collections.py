# NVIDIA AI Engineering
# Lesson 5: Strings and Collections (Lists, Tuples, Sets, Dictionaries)

# ============================================================
# Exercise 1: String Analyzer (Strings, Methods, Indexing & Slicing)
# ============================================================
# A string (str) is an ordered sequence of characters.
# - Indexing grabs a single character: text[0] (first), text[-1] (last).
# - Slicing grabs a range: text[start:stop] (stop index is excluded).
# - String methods return a new modified string without changing the original.

print("--- Exercise 1: String Analyzer ---")

while True:
    raw_text = input("Enter a short sentence (e.g., '  Learning NVIDIA AI Engineering  '): ")
    cleaned_text = raw_text.strip()  # Remove leading and trailing spaces
    if cleaned_text:
        break
    print("Input cannot be empty. Please type at least one word.")

words_list = cleaned_text.split()  # Split string into a list of words

print(f"\nOriginal (raw):   '{raw_text}'")
print(f"Cleaned (.strip): '{cleaned_text}'")
print(f"Uppercase:        '{cleaned_text.upper()}'")
print(f"Lowercase:        '{cleaned_text.lower()}'")
print(f"Title Case:       '{cleaned_text.title()}'")
print(f"Replace spaces:   '{cleaned_text.replace(' ', '_')}'")
print(f"Count of 'a':     {cleaned_text.lower().count('a')}")
print(f"Total characters: {len(cleaned_text)}")
print(f"Total words:      {len(words_list)}")

# Indexing and slicing
print(f"First character [0]:    '{cleaned_text[0]}'")
print(f"Last character [-1]:    '{cleaned_text[-1]}'")
print(f"First 5 chars [:5]:     '{cleaned_text[:5]}'")
print(f"From index 2 [2:]:      '{cleaned_text[2:]}'")
print(f"Reversed [::-1]:        '{cleaned_text[::-1]}'")
print()


# ============================================================
# Exercise 2: List Operations (Lists, Methods & Iteration)
# ============================================================
# A list is an ordered, changeable (mutable) collection written with [].

print("--- Exercise 2: List Operations ---")

ai_topics = ["Python", "LLMs", "Deployment"]
print(f"Initial list:         {ai_topics}")

ai_topics.append("Agentic AI")          # Add an item to the end
print(f"After append():       {ai_topics}")

ai_topics.insert(1, "RAG")              # Insert an item at index 1
print(f"After insert(1):      {ai_topics}")

ai_topics.remove("Deployment")          # Remove a specific item by value
print(f"After remove():       {ai_topics}")

removed_topic = ai_topics.pop()         # Remove and return the last item
print(f"After pop() ({removed_topic}): {ai_topics}")

ai_topics.sort()                        # Sort items alphabetically
print(f"After sort():         {ai_topics}")
print(f"List length len():    {len(ai_topics)}")

# Iterating through a list with enumerate() to show position and value
print("Iterating through ai_topics:")
for position, topic in enumerate(ai_topics, start=1):
    print(f"  {position}. {topic}")
print()


# ============================================================
# Exercise 3: Tuple Practice (Immutable Sequences)
# ============================================================
# A tuple is an ordered, UNCHANGEABLE (immutable) collection written with ().
# Use tuples for fixed data that should not be accidentally modified.

print("--- Exercise 3: Tuple Practice ---")

gpu_hardware = ("NVIDIA RTX 3050", 4, "GDDR6", 16)
print(f"Hardware tuple:       {gpu_hardware}")
print(f"GPU Name [0]:         {gpu_hardware[0]}")
print(f"Last item [-1]:       {gpu_hardware[-1]}")
print(f"First two items [:2]: {gpu_hardware[:2]}")

# Tuple unpacking assigns each element to its own variable
gpu_name, vram_gb, memory_type, system_ram_gb = gpu_hardware
print(
    f"Unpacked -> GPU: {gpu_name}, VRAM: {vram_gb} GB ({memory_type}), "
    f"RAM: {system_ram_gb} GB"
)

# Useful tuple methods: count() and index()
sample_ratings = (5, 4, 5, 3, 5)
print(f"Tuple sample_ratings: {sample_ratings}")
print(f"Count of 5:           {sample_ratings.count(5)}")
print(f"First index of 3:     {sample_ratings.index(3)}")
print()


# ============================================================
# Exercise 4: Set Operations (Unique Items & Math Set Logic)
# ============================================================
# A set is an unordered collection of UNIQUE items written with {}.
# Duplicates are automatically removed.

print("--- Exercise 4: Set Operations ---")

student_skills = {"Python", "Git", "Python", "SQL"}  # Duplicate 'Python' is removed
target_ai_skills = {"Python", "LLMs", "RAG", "Git", "APIs"}

print(f"student_skills (unique): {student_skills}")
print(f"target_ai_skills:        {target_ai_skills}")

student_skills.add("Prompting")       # Add a new item
student_skills.discard("SQL")         # Safely remove an item (no error if missing)
print(f"Updated student_skills:  {student_skills}")

# Set operations: Union (|), Intersection (&), Difference (-)
all_combined_skills = student_skills | target_ai_skills
matching_skills = student_skills & target_ai_skills
skills_to_learn = target_ai_skills - student_skills

print(f"Union (all skills |):         {all_combined_skills}")
print(f"Intersection (already know &):{matching_skills}")
print(f"Difference (need to learn -): {skills_to_learn}")
print()


# ============================================================
# Exercise 5: Dictionary Practice (Key-Value Pairs & Iteration)
# ============================================================
# A dictionary stores data as key: value pairs inside {}.
# Keys must be unique; values can be any data type.

print("--- Exercise 5: Dictionary Practice ---")

student_profile = {
    "name": "AI Engineering Student",
    "degree": "BTech",
    "specialization": "Generative AI",
    "vram_gb": 4,
}

print(f"Student Name:           {student_profile['name']}")
print(f"Safe lookup .get():     {student_profile.get('city', 'Not specified')}")

# Adding and updating dictionary entries
student_profile["semester"] = 1
student_profile.update({"goal": "RAG & Agentic AI", "vram_gb": 4})

print(f"Dictionary keys():      {list(student_profile.keys())}")
print(f"Dictionary values():    {list(student_profile.values())}")

# Iterating through a dictionary using .items()
print("Iterating through student_profile:")
for key, value in student_profile.items():
    print(f"  {key}: {value}")
print()


# ============================================================
# Mini Project: Student Marks Manager
# ============================================================
# Requirements:
# - Accept a non-empty student name.
# - Accept marks (0 to 100) for five subjects with try/except retry loops.
# - Store subject names (tuple) and marks (dictionary + list).
# - Calculate total, average, highest, and lowest marks.
# - Determine PASS or FAIL (minimum 35 required in every subject).

print("--- Mini Project: Student Marks Manager ---")

# Step 1: Read and validate student name
while True:
    student_name = input("Enter student name: ").strip()
    if student_name:
        break
    print("Student name cannot be empty. Please try again.")

# Step 2: Define the 5 fixed subjects in a tuple and store marks in a dictionary
subject_names = ("Python", "Mathematics", "Data Structures", "AI Basics", "Databases")
subject_marks = {}

for subject in subject_names:
    while True:
        try:
            score = float(input(f"Enter marks for {subject} (0-100): "))
            if 0 <= score <= 100:
                subject_marks[subject] = score
                break  # Valid score entered; move to next subject
            print("Marks must be between 0 and 100. Please try again.")
        except ValueError:
            print("Invalid input. Please enter a numeric mark (e.g., 78 or 84.5).")

# Step 3: Perform calculations using a list of the stored marks
marks_list = list(subject_marks.values())
total_marks = sum(marks_list)
average_marks = total_marks / len(marks_list)
highest_mark = max(marks_list)
lowest_mark = min(marks_list)

# Step 4: Check PASS/FAIL rule (>= 35 in EVERY subject) and collect any failed subjects
passing_mark = 35
failed_subjects = []

for subject, mark in subject_marks.items():
    if mark < passing_mark:
        failed_subjects.append(subject)

if len(failed_subjects) == 0:
    final_status = "PASS"
else:
    final_status = "FAIL"

# Step 5: Display a clear, formatted report
print("\n============================================================")
print(f"Student Report Card: {student_name}")
print("============================================================")

for subject, mark in subject_marks.items():
    subject_note = "PASS" if mark >= passing_mark else f"FAIL (< {passing_mark})"
    print(f"  {subject:<16}: {mark:>6.2f} / 100  [{subject_note}]")

print("------------------------------------------------------------")
print(f"Total Marks:     {total_marks:.2f} / {len(subject_names) * 100}")
print(f"Average Marks:   {average_marks:.2f}%")
print(f"Highest Mark:    {highest_mark:.2f}")
print(f"Lowest Mark:     {lowest_mark:.2f}")
print(f"Overall Result:  {final_status}")

if failed_subjects:
    print(f"Subjects below {passing_mark}: {', '.join(failed_subjects)}")
else:
    print("Message:         Great job! All five subjects passed.")
print("============================================================")
