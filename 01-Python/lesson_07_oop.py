# NVIDIA AI Engineering
# Lesson 7: Python Object-Oriented Programming (OOP)

import math
from abc import ABC, abstractmethod


# ============================================================
# PART A - OOP FUNDAMENTALS
# ============================================================

# ============================================================
# Section 1: Introduction to OOP
# ============================================================
# Object-Oriented Programming (OOP) organizes code around "objects"
# that combine data (attributes) and actions (methods) together.
# Instead of keeping separate variables and functions for every item,
# OOP lets us model real-world things cleanly and reuse code easily.

print("--- Section 1: Introduction to OOP ---")
print("OOP bundles data (attributes) and behavior (methods) into objects.")
print()


# ============================================================
# Section 2: Classes and Objects
# ============================================================
# - A Class is a blueprint (like an architect's house plan).
# - An Object is a real instance created from that blueprint.

print("--- Section 2: Classes and Objects ---")


class CourseModule:
    """A simple blueprint representing a learning module."""

    platform = "NVIDIA AI Engineering"


# Creating two separate objects (instances) from the CourseModule class
python_module = CourseModule()
rag_module = CourseModule()

print(f"python_module belongs to: {python_module.platform}")
print(f"rag_module belongs to:    {rag_module.platform}")
print(f"Are they the same object? {python_module is rag_module}")
print()


# ============================================================
# Section 3: Constructors Using __init__()
# ============================================================
# __init__() is a special method called automatically whenever a new
# object is created. It sets up the object's initial data.

print("--- Section 3: Constructors Using __init__() ---")


class AIStudent:
    """Represents a student initialized with a name and specialization."""

    def __init__(self, name, specialization):
        self.name = name
        self.specialization = specialization


student_one = AIStudent("Surya", "Generative AI")
student_two = AIStudent("Ananya", "Agentic AI")

print(f"Student 1: {student_one.name} -> {student_one.specialization}")
print(f"Student 2: {student_two.name} -> {student_two.specialization}")
print()


# ============================================================
# Section 4: The self Keyword
# ============================================================
# 'self' refers to the specific object calling the method.
# Through 'self', each object keeps track of its own attributes.

print("--- Section 4: The self Keyword ---")


class StudyTracker:
    """Tracks study hours for an individual learner."""

    def __init__(self, learner_name, hours_completed):
        self.learner_name = learner_name
        self.hours_completed = hours_completed

    def log_hours(self, extra_hours):
        """Add study hours to this specific object's total."""
        self.hours_completed += extra_hours
        print(f"{self.learner_name} now has {self.hours_completed} total study hour(s).")


tracker_a = StudyTracker("Rohan", 4)
tracker_b = StudyTracker("Meera", 10)

tracker_a.log_hours(2)  # Updates only tracker_a
tracker_b.log_hours(1)  # Updates only tracker_b
print()


# ============================================================
# Section 5: Instance Variables and Class Variables
# ============================================================
# - Class variable: shared by ALL objects of the class.
# - Instance variable: unique to EACH individual object (defined with self).

print("--- Section 5: Instance Variables and Class Variables ---")


class AICourseStudent:
    """Demonstrates shared class variables vs. unique instance variables."""

    bootcamp_name = "NVIDIA AI Track"  # Class variable (shared)

    def __init__(self, student_name, laptop_ram_gb):
        self.student_name = student_name     # Instance variable (unique)
        self.laptop_ram_gb = laptop_ram_gb   # Instance variable (unique)


learner_1 = AICourseStudent("Kiran", 16)
learner_2 = AICourseStudent("Priya", 32)

print(
    f"{learner_1.student_name} | Track: {learner_1.bootcamp_name} | "
    f"RAM: {learner_1.laptop_ram_gb} GB"
)
print(
    f"{learner_2.student_name} | Track: {learner_2.bootcamp_name} | "
    f"RAM: {learner_2.laptop_ram_gb} GB"
)
print()


# ============================================================
# Section 6: Instance Methods, Class Methods, and Static Methods
# ============================================================
# - Instance method (self): works with a specific object's data.
# - Class method (@classmethod, cls): works with class-level data.
# - Static method (@staticmethod): utility helper inside a class that
#   needs neither 'self' nor 'cls'.

print("--- Section 6: Instance, Class, and Static Methods ---")


class ModelCalculator:
    """Demonstrates the three types of methods inside a Python class."""

    default_precision = "FP16"

    def __init__(self, model_name, parameters_billions):
        self.model_name = model_name
        self.parameters_billions = parameters_billions

    def describe_model(self):
        """Instance method: uses self to access object attributes."""
        return (
            f"Model: {self.model_name} ({self.parameters_billions}B params, "
            f"precision: {self.default_precision})"
        )

    @classmethod
    def update_default_precision(cls, new_precision):
        """Class method: modifies class-level state using cls."""
        cls.default_precision = new_precision

    @staticmethod
    def estimate_fp16_vram_gb(parameters_billions):
        """Static method: rough VRAM helper (approx. 2 GB per 1B params in FP16)."""
        return parameters_billions * 2


small_model = ModelCalculator("TinyLlama-1.1B", 1.1)
print(small_model.describe_model())

ModelCalculator.update_default_precision("INT4")
print(f"After classmethod update -> {small_model.describe_model()}")
print(f"Static helper estimate for 2B FP16: {ModelCalculator.estimate_fp16_vram_gb(2)} GB")
print()


# ============================================================
# Section 7: Encapsulation (Public, Protected, and Private Conventions)
# ============================================================
# Encapsulation hides internal details and protects data from invalid updates:
# - public    (name)   : accessible anywhere.
# - protected (_name)  : convention saying "internal use; handle with care".
# - private   (__name) : name-mangled by Python (_ClassName__name) to discourage
#                        direct external access; update through validated methods.

print("--- Section 7: Encapsulation ---")


class ComputeCreditsAccount:
    """Manages cloud GPU credits safely using encapsulation."""

    def __init__(self, owner_name, starting_credits):
        # Validate starting_credits so an account never starts in a negative or invalid state
        if (
            isinstance(starting_credits, bool)
            or not isinstance(starting_credits, (int, float))
            or not math.isfinite(starting_credits)
        ):
            raise ValueError("Starting credits must be a finite number.")
        if starting_credits < 0:
            raise ValueError("Starting credits cannot be negative.")

        self.owner_name = owner_name         # Public attribute
        self._tier = "Student"               # Protected attribute (convention)
        self.__credits = starting_credits    # Private attribute (name-mangled)

    def get_credits(self):
        """Safely read the private credit balance."""
        return self.__credits

    def add_credits(self, amount):
        """Safely add credits with validation."""
        if amount <= 0:
            print("Credit amount must be positive.")
            return
        self.__credits += amount
        print(f"Added {amount} credits. New balance: {self.__credits}")


account = ComputeCreditsAccount("Surya", 100)
print(f"Owner (public):     {account.owner_name}")
print(f"Tier (protected):   {account._tier}")
print(f"Credits (getter):   {account.get_credits()}")
account.add_credits(50)
print()


# ============================================================
# Section 8: Inheritance (Single and Multilevel Inheritance)
# ============================================================
# Inheritance lets a child class reuse attributes and methods from a parent class.
# - Single inheritance:     HardwareDevice -> Computer
# - Multilevel inheritance: HardwareDevice -> Computer -> AILaptop

print("--- Section 8: Inheritance (Single and Multilevel) ---")


class HardwareDevice:
    """Base (parent) class for hardware devices."""

    def __init__(self, brand):
        self.brand = brand

    def power_on(self):
        """Simulate powering on the device."""
        print(f"{self.brand} device is powered on.")


class Computer(HardwareDevice):
    """Single inheritance: Computer inherits from HardwareDevice."""

    def __init__(self, brand, ram_gb):
        super().__init__(brand)  # Call parent constructor
        self.ram_gb = ram_gb


class AILaptop(Computer):
    """Multilevel inheritance: AILaptop inherits from Computer -> HardwareDevice."""

    def __init__(self, brand, ram_gb, gpu_name):
        super().__init__(brand, ram_gb)
        self.gpu_name = gpu_name

    def show_specs(self):
        """Display combined inherited and subclass attributes."""
        print(f"AI Laptop -> Brand: {self.brand}, RAM: {self.ram_gb} GB, GPU: {self.gpu_name}")


my_laptop = AILaptop("ASUS", 16, "NVIDIA RTX 3050")
my_laptop.power_on()     # Inherited from HardwareDevice
my_laptop.show_specs()   # Defined on AILaptop
print()


# ============================================================
# Section 9: Method Overriding and Polymorphism
# ============================================================
# - Method overriding: a child class replaces a parent's method with its own version.
# - Polymorphism: different classes share the same method name, so one loop
#   can call that method on mixed objects without checking their types.

print("--- Section 9: Method Overriding and Polymorphism ---")


class AIModel:
    """Parent class representing a generic AI model."""

    def __init__(self, name):
        self.name = name

    def run_task(self):
        """Generic task method meant to be overridden by subclasses."""
        print(f"{self.name}: Running a general AI task.")


class ChatLLM(AIModel):
    """Subclass overriding run_task() for text generation."""

    def run_task(self):
        print(f"{self.name}: Generating a helpful text response.")


class EmbeddingModel(AIModel):
    """Subclass overriding run_task() for vector embeddings."""

    def run_task(self):
        print(f"{self.name}: Converting documents into vector embeddings.")


pipeline_models = [AIModel("BaseModel"), ChatLLM("Llama-3-8B"), EmbeddingModel("NV-Embed")]

for model in pipeline_models:
    model.run_task()  # Same call behaves differently depending on object type
print()


# ============================================================
# Section 10: Abstraction (abc Module and Abstract Methods)
# ============================================================
# Abstraction defines a required template using an Abstract Base Class (ABC).
# - An abstract class cannot be instantiated directly.
# - Every subclass MUST implement all @abstractmethod methods.

print("--- Section 10: Abstraction Using abc Module ---")


class VectorStore(ABC):
    """Abstract base class defining a contract for vector databases."""

    @abstractmethod
    def store_text(self, text):
        """Every subclass must implement how text is stored."""


class LocalFAISSStore(VectorStore):
    """Concrete implementation of VectorStore."""

    def store_text(self, text):
        print(f"Indexed locally in FAISS: '{text}'")


vector_db = LocalFAISSStore()
vector_db.store_text("Retrieval-Augmented Generation notes")
print()


# ============================================================
# PART B - PRACTICAL MINI-PROJECT: GPU INVENTORY MANAGEMENT SYSTEM
# ============================================================
# Demonstrates classes, constructors, validation, methods, inheritance,
# method overriding, polymorphism, and storing objects in a list.

print("--- PART B: GPU Inventory Management System ---")


def validate_finite_number(value, field_name):
    """Validate that value is an int/float (not bool) and is finite (no NaN or inf)."""
    # Note: In Python, bool is a subclass of int, so we explicitly reject booleans.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a numeric value (int or float).")
    # math.isfinite() returns False for NaN, +inf, and -inf.
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number (not NaN or infinity).")


class GPU:
    """Base class representing a graphics processing unit in inventory."""

    def __init__(self, model, vram_gb, manufacturer, price):
        # Validate that VRAM and price are real, finite numbers within valid ranges
        validate_finite_number(vram_gb, "VRAM")
        if vram_gb <= 0:
            raise ValueError("VRAM must be greater than 0 GB.")

        validate_finite_number(price, "Price")
        if price < 0:
            raise ValueError("Price cannot be negative.")

        self.model = model
        self.vram_gb = vram_gb
        self.manufacturer = manufacturer
        self.price = price

    def display_info(self):
        """Display standard GPU specifications and price."""
        print(
            f"[Standard GPU] {self.manufacturer} {self.model} | "
            f"VRAM: {self.vram_gb} GB | Price: ${self.price:,.2f}"
        )

    def has_sufficient_vram(self, required_vram_gb):
        """Return True if this GPU meets or exceeds a valid positive VRAM requirement."""
        validate_finite_number(required_vram_gb, "Required VRAM")
        if required_vram_gb <= 0:
            raise ValueError("Required VRAM must be greater than 0 GB.")
        return bool(self.vram_gb >= required_vram_gb)


class GamingGPU(GPU):
    """Subclass representing a consumer/gaming GPU with extra gaming features."""

    def __init__(self, model, vram_gb, manufacturer, price, dlss_version="DLSS 3"):
        super().__init__(model, vram_gb, manufacturer, price)
        self.dlss_version = dlss_version

    def display_info(self):
        """Override display_info() to include gaming-specific details."""
        print(
            f"[Gaming GPU]   {self.manufacturer} {self.model} | "
            f"VRAM: {self.vram_gb} GB | Feature: {self.dlss_version} | "
            f"Price: ${self.price:,.2f}"
        )


def get_positive_vram_requirement():
    """Prompt until the user enters a valid positive, finite VRAM requirement in GB."""
    while True:
        try:
            required_vram = float(input("Enter required VRAM in GB (e.g., 8): "))
            # float("nan") and float("inf") parse without ValueError, so check isfinite()
            if not math.isfinite(required_vram):
                print("Invalid input. Please enter a finite number (NaN and infinity are not allowed).")
                continue
            if required_vram > 0:
                return required_vram
            print("VRAM requirement must be greater than 0. Please try again.")
        except ValueError:
            print("Invalid input. Please enter a numeric value (e.g., 4, 8, or 16).")


def run_gpu_inventory_system():
    """Create a mixed GPU inventory list, display details, and check VRAM."""
    # Store multiple GPU and GamingGPU objects in a single list
    gpu_inventory = [
        GamingGPU("RTX 3050", 4, "NVIDIA", 249.00, dlss_version="DLSS 2"),
        GamingGPU("RTX 4060", 8, "NVIDIA", 299.00, dlss_version="DLSS 3"),
        GamingGPU("RTX 4070 Super", 12, "NVIDIA", 599.00, dlss_version="DLSS 3.5"),
        GPU("T4 Tensor Core", 16, "NVIDIA", 1800.00),
        GPU("L40S Data Center", 48, "NVIDIA", 8500.00),
    ]

    # Polymorphism: call display_info() uniformly on both GPU and GamingGPU objects
    print("\n=== Current GPU Inventory ===")
    for index, gpu in enumerate(gpu_inventory, start=1):
        print(f"{index}. ", end="")
        gpu.display_info()

    # Interactive VRAM compatibility check with input validation
    print("\n=== VRAM Requirement Check ===")
    required_vram = get_positive_vram_requirement()

    print(f"\nChecking GPUs for at least {required_vram:g} GB VRAM:")
    compatible_count = 0
    for gpu in gpu_inventory:
        is_compatible = gpu.has_sufficient_vram(required_vram)
        status = "SUITABLE" if is_compatible else "INSUFFICIENT VRAM"
        if is_compatible:
            compatible_count += 1
        print(f"  - {gpu.manufacturer} {gpu.model} ({gpu.vram_gb} GB): {status}")

    print(f"\nSummary: {compatible_count} of {len(gpu_inventory)} GPU(s) meet the requirement.")


if __name__ == "__main__":
    run_gpu_inventory_system()
