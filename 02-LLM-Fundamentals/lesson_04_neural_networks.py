# NVIDIA AI Engineering
# Module 02 - LLM Fundamentals
# Lesson 04: Artificial Neural Networks Fundamentals

import math
from math import fsum


# ============================================================
# Section 1: Introduction & Biological Neuron Analogy
# ============================================================
# An Artificial Neural Network (ANN) is a computing model inspired by
# how biological neurons pass signals inside a brain:
#
#   Biological Neuron              Artificial Neuron (Perceptron)
#   -----------------------        --------------------------------
#   Dendrites (receive signals) -> Inputs (x1, x2, ...)
#   Synapse strength            -> Weights (w1, w2, ...)
#   Firing threshold            -> Bias (b) + Activation Function
#   Cell body (combines input)  -> Weighted sum: z = (x1*w1) + (x2*w2) + b
#   Axon (sends output signal)  -> Output (a = activation(z))
#
# IMPORTANT DISCLAIMER:
# All weights and biases in this lesson are manually chosen numbers for
# learning and demonstration only. They do NOT represent a trained AI model.


def explain_neural_network_intro() -> None:
    """Print a beginner-friendly introduction to artificial neural networks."""
    print("--- Section 1: What Is an Artificial Neural Network? ---")
    print("1. An artificial neuron takes numeric inputs, multiplies each by a weight,")
    print("   adds a bias, and passes the result through an activation function.")
    print("2. Formula for a 2-input neuron:")
    print("     z = (x1 * w1) + (x2 * w2) + bias")
    print("     output = activation(z)")
    print("3. Stacking many neurons into layers forms a neural network.")
    print("   - Input layer  : receives raw features (e.g., study hours, sleep).")
    print("   - Hidden layer : combines features to learn intermediate patterns.")
    print("   - Output layer : produces the final prediction score.")
    print("Note: All weights below are manually assigned examples, NOT a trained model.\n")


# ============================================================
# Section 2: Safe Input Validation Helpers
# ============================================================


def validate_finite_number(value: object, name: str = "value") -> float:
    """Validate that value is a finite int/float (rejecting bool, NaN, inf)."""
    # In Python, bool is a subclass of int, so reject booleans explicitly.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float (not bool or text).")
    try:
        # Convert to float BEFORE math.isfinite() so huge ints (e.g., 10**400)
        # raise a clear ValueError instead of an unhandled OverflowError.
        number = float(value)
    except OverflowError as err:
        raise ValueError(f"{name} is too large to represent as a finite float.") from err
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number (not NaN or infinity).")
    return number


def validate_vector(vector: object, name: str = "vector") -> list[float]:
    """Validate that vector is a non-empty list/tuple of finite numbers."""
    if not isinstance(vector, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of numbers.")
    if len(vector) == 0:
        raise ValueError(f"{name} cannot be empty.")
    return [validate_finite_number(item, f"{name}[{idx}]") for idx, item in enumerate(vector)]


# ============================================================
# Section 3: Weighted Sum (Dot Product + Bias)
# ============================================================


def weighted_sum(inputs: object, weights: object, bias: object) -> float:
    """Compute z = sum(x_i * w_i) + bias safely using math.fsum()."""
    x_vals = validate_vector(inputs, "inputs")
    w_vals = validate_vector(weights, "weights")
    b_val = validate_finite_number(bias, "bias")

    if len(x_vals) != len(w_vals):
        raise ValueError(
            f"inputs and weights must have the same length ({len(x_vals)} != {len(w_vals)})."
        )

    terms: list[float] = []
    for x, w in zip(x_vals, w_vals):
        try:
            product = x * w
        except OverflowError as err:
            raise ValueError("Weighted sum product overflowed.") from err
        if not math.isfinite(product):
            raise ValueError(
                "Weighted sum product overflowed to infinity (check large input/weight values)."
            )
        terms.append(product)

    terms.append(b_val)
    try:
        result = fsum(terms)
    except OverflowError as err:
        raise ValueError("Weighted sum overflowed during summation.") from err

    if not math.isfinite(result):
        raise ValueError("Weighted sum overflowed to infinity.")
    return result


# ============================================================
# Section 4: Activation Functions
# ============================================================
# Without activation functions, stacking layers would only ever compute
# a simple straight-line (linear) equation. Activation functions add
# non-linearity so networks can model complex patterns.


def step_activation(z: object) -> int:
    """Step function: returns 1 if z >= 0, otherwise 0."""
    z_val = validate_finite_number(z, "z")
    return 1 if z_val >= 0.0 else 0


def sigmoid(z: object) -> float:
    """Numerically stable sigmoid: maps any finite z into [0.0, 1.0].

    Naive 1 / (1 + math.exp(-z)) overflows when z is strongly negative (e.g., -1000).
    Splitting by sign ensures math.exp() always receives a non-positive argument:
      - If z >= 0: 1 / (1 + exp(-z))
      - If z <  0: exp(z) / (1 + exp(z))
    Both expressions are mathematically identical and overflow-safe.
    """
    z_val = validate_finite_number(z, "z")
    if z_val >= 0.0:
        exp_neg_z = math.exp(-z_val)
        return 1.0 / (1.0 + exp_neg_z)
    exp_z = math.exp(z_val)
    return exp_z / (1.0 + exp_z)


def relu(z: object) -> float:
    """ReLU (Rectified Linear Unit): returns max(0.0, z)."""
    z_val = validate_finite_number(z, "z")
    return z_val if z_val > 0.0 else 0.0


def demonstrate_activation_functions() -> None:
    """Show Step, Sigmoid, and ReLU outputs across representative z values."""
    print("--- Section 2 & 3: Activation Functions ---")
    sample_z_values = [-1000.0, -5.0, -1.0, 0.0, 1.0, 5.0, 1000.0]

    print(f"  {'z':>8} | {'Step':>6} | {'Sigmoid':>10} | {'ReLU':>8}")
    print("  " + "-" * 42)
    for z in sample_z_values:
        print(
            f"  {z:>8.1f} | {step_activation(z):>6d} | "
            f"{sigmoid(z):>10.6f} | {relu(z):>8.1f}"
        )
    print("\nNote: sigmoid(-1000) and sigmoid(1000) avoid OverflowError safely.\n")


# ============================================================
# Section 5: Forward Propagation Through a Single Neuron
# ============================================================


def forward_single_neuron(
    inputs: object,
    weights: object,
    bias: object,
    activation_name: str = "sigmoid",
) -> tuple[float, float | int]:
    """Run forward propagation for one neuron and return (z, activated_output)."""
    z = weighted_sum(inputs, weights, bias)

    if activation_name == "step":
        output: float | int = step_activation(z)
    elif activation_name == "sigmoid":
        output = sigmoid(z)
    elif activation_name == "relu":
        output = relu(z)
    else:
        raise ValueError(
            f"Unsupported activation '{activation_name}'. Use 'step', 'sigmoid', or 'relu'."
        )
    return z, output


def demonstrate_single_neuron() -> None:
    """Demonstrate z = (x1*w1) + (x2*w2) + bias with manual example values."""
    print("--- Section 4: Forward Propagation (Single Neuron) ---")
    print("Example scenario: Predict exam readiness score from two inputs.")
    print("  x1 = study_hours_scaled = 0.8")
    print("  x2 = practice_score     = 0.7")
    print("  w1 = 0.6, w2 = 0.9, bias = -0.5  (manually chosen, NOT trained)\n")

    inputs = [0.8, 0.7]
    weights = [0.6, 0.9]
    bias = -0.5

    for act_name in ("step", "sigmoid", "relu"):
        z, output = forward_single_neuron(inputs, weights, bias, activation_name=act_name)
        print(f"  Activation={act_name:<7} -> z = {z:.4f}, output = {output:.4f}")
    print()


# ============================================================
# Section 6: Small Neural Network (Input -> Hidden -> Output)
# ============================================================
# Architecture:
#   Input layer  : 2 features   [x1, x2]
#   Hidden layer : 2 neurons    [h1, h2] using ReLU activation
#   Output layer : 1 neuron     [y_hat]  using Sigmoid activation
#
# Forward propagation flows strictly left-to-right:
#   [x1, x2] -> Hidden Layer (ReLU) -> [h1, h2] -> Output Layer (Sigmoid) -> y_hat


def forward_small_network(
    inputs: object,
    hidden_weights: list[list[float]],
    hidden_biases: list[float],
    output_weights: list[float],
    output_bias: float,
) -> dict[str, object]:
    """Run forward propagation through a configurable single-hidden-layer network.

    Uses ReLU activation for the hidden layer and Sigmoid activation for the
    single output neuron. (The demo below uses a 2-2-1 configuration.)
    """
    x_vals = validate_vector(inputs, "inputs")

    if len(hidden_weights) != len(hidden_biases):
        raise ValueError("Each hidden neuron must have a matching bias value.")

    hidden_z_values: list[float] = []
    hidden_activations: list[float] = []

    for idx, (w_vec, b_val) in enumerate(zip(hidden_weights, hidden_biases)):
        z_h, a_h = forward_single_neuron(x_vals, w_vec, b_val, activation_name="relu")
        hidden_z_values.append(z_h)
        hidden_activations.append(float(a_h))

    output_z, prediction = forward_single_neuron(
        hidden_activations, output_weights, output_bias, activation_name="sigmoid"
    )

    return {
        "inputs": x_vals,
        "hidden_z": hidden_z_values,
        "hidden_activations": hidden_activations,
        "output_z": output_z,
        "prediction": float(prediction),
    }


def demonstrate_small_network() -> None:
    """Trace data step-by-step through a 2-2-1 neural network."""
    print("--- Section 5: Small Neural Network (2 -> 2 -> 1) ---")
    print("Note: Forward propagation ONLY (manually fixed weights, no training).\n")

    # Input features: [study_hours_scaled, sleep_quality_scaled]
    student_features = [0.8, 0.9]

    # Hidden layer (2 neurons with ReLU)
    hidden_weights = [
        [0.7, 0.3],   # Neuron H1 weights
        [0.2, 0.8],   # Neuron H2 weights
    ]
    hidden_biases = [-0.2, -0.1]

    # Output layer (1 neuron with Sigmoid)
    output_weights = [0.9, 0.6]
    output_bias = -0.4

    result = forward_small_network(
        student_features, hidden_weights, hidden_biases, output_weights, output_bias
    )

    print(f"  1. Input Layer:             {result['inputs']}")
    print(f"  2. Hidden Layer z-values:   {[round(v, 4) for v in result['hidden_z']]}")
    print(f"  3. Hidden Layer (ReLU):     {[round(v, 4) for v in result['hidden_activations']]}")
    print(f"  4. Output Layer z-value:    {result['output_z']:.4f}")
    print(f"  5. Output (Sigmoid score):  {result['prediction']:.4f}\n")


# ============================================================
# Section 7: Loss Functions, Gradient Descent & Backpropagation
# ============================================================


def mean_squared_error(targets: object, predictions: object) -> float:
    """Compute Mean Squared Error (MSE): average of (target - prediction)^2.

    Divides each finite squared error by the number of samples BEFORE calling
    math.fsum() so multiple large finite squared errors (e.g., near 1e308) do
    not overflow during aggregate summation.
    """
    y_true = validate_vector(targets, "targets")
    y_pred = validate_vector(predictions, "predictions")

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"targets and predictions must have the same length ({len(y_true)} != {len(y_pred)})."
        )

    sample_count = len(y_true)
    scaled_squared_errors: list[float] = []
    for actual, predicted in zip(y_true, y_pred):
        diff = actual - predicted
        if not math.isfinite(diff):
            raise ValueError("MSE computation overflowed while subtracting values.")
        try:
            sq = diff * diff
        except OverflowError as err:
            raise ValueError("MSE computation overflowed.") from err
        if not math.isfinite(sq):
            raise ValueError("MSE computation overflowed to infinity.")
        # Divide by sample_count first to prevent aggregate overflow in fsum()
        scaled_squared_errors.append(sq / sample_count)

    try:
        result = fsum(scaled_squared_errors)
    except OverflowError as err:
        raise ValueError("MSE computation overflowed during summation.") from err

    if not math.isfinite(result):
        raise ValueError("MSE computation overflowed to infinity.")
    return result


def explain_training_concepts() -> None:
    """Demonstrate MSE loss and explain gradient descent and backpropagation."""
    print("--- Section 6: Loss Functions, Gradient Descent & Backpropagation ---")
    print("Forward propagation alone only makes a guess using current weights.")
    print("TRAINING is the process that improves those weights automatically.\n")

    # Illustrative MSE loss comparison (no real model training performed here)
    targets = [1.0, 0.0, 1.0]
    poor_preds = [0.2, 0.9, 0.3]
    better_preds = [0.9, 0.1, 0.85]

    mse_poor = mean_squared_error(targets, poor_preds)
    mse_better = mean_squared_error(targets, better_preds)

    print("1. Loss Function (Mean Squared Error example):")
    print(f"   Targets:            {targets}")
    print(f"   Poor predictions:   {poor_preds}   -> MSE Loss = {mse_poor:.4f} (higher = worse)")
    print(f"   Better predictions: {better_preds} -> MSE Loss = {mse_better:.4f} (lower = better)\n")

    print("2. Gradient Descent (conceptual):")
    print("   - Imagine standing on a foggy hill trying to reach the lowest valley.")
    print("   - The 'slope' (gradient) tells you which way goes downhill.")
    print("   - Update rule: new_weight = old_weight - (learning_rate * gradient)")
    print("   - Tiny one-step numeric example:")
    old_weight = 2.0
    learning_rate = 0.1
    gradient = 4.0  # Positive slope -> move left (decrease weight)
    new_weight = old_weight - (learning_rate * gradient)
    print(f"     old_weight={old_weight}, lr={learning_rate}, gradient={gradient} -> new_weight={new_weight}\n")

    print("3. Backpropagation (conceptual):")
    print("   - After forward propagation computes the loss at the output layer,")
    print("     backpropagation applies the calculus chain rule backward from")
    print("     output -> hidden -> input layers.")
    print("   - It calculates how much each weight contributed to the error so")
    print("     gradient descent can nudge every weight in the right direction.\n")


# ============================================================
# Section 8: Practical Exercises & Self-Tests
# ============================================================


def run_verification_tests() -> None:
    """Verify math formulas, activation edge cases, and input validation."""
    print("--- Section 7: Built-in Verification Checks ---")

    # 1. Weighted sum accuracy check: (0.8 * 0.6) + (0.7 * 0.9) - 0.5 = 0.61
    z_check = weighted_sum([0.8, 0.7], [0.6, 0.9], -0.5)
    assert math.isclose(z_check, 0.61, rel_tol=1e-9, abs_tol=1e-9)
    print(f"  [PASS] weighted_sum exact check: {z_check:.4f} == 0.6100")

    # 2. Activation function checks and extreme-value overflow safety
    assert step_activation(-0.01) == 0 and step_activation(0.0) == 1
    assert relu(-5.0) == 0.0 and relu(3.5) == 3.5
    assert math.isclose(sigmoid(0.0), 0.5, abs_tol=1e-12)
    assert 0.0 <= sigmoid(-1000.0) <= 1.0
    assert 0.0 <= sigmoid(1000.0) <= 1.0
    print("  [PASS] step, relu, and overflow-safe sigmoid checks")

    # 3. MSE checks: normal, zero loss, and multiple large finite squared errors near 1e308
    mse_check = mean_squared_error([1.0, 0.0], [0.0, 0.0])
    assert math.isclose(mse_check, 0.5, abs_tol=1e-12)
    print(f"  [PASS] mean_squared_error check: {mse_check:.4f} == 0.5000")

    mse_zero = mean_squared_error([1.5, -2.0, 3.0], [1.5, -2.0, 3.0])
    assert mse_zero == 0.0
    print(f"  [PASS] mean_squared_error identical values: {mse_zero:.4f} == 0.0000")

    # Each (1e154)^2 == 1e308 is individually finite, but summing 3 of them unscaled overflows
    mse_large = mean_squared_error([1e154, 1e154, 1e154], [0.0, 0.0, 0.0])
    assert math.isfinite(mse_large) and math.isclose(mse_large, 1e308, rel_tol=1e-9)
    print(f"  [PASS] mean_squared_error near 1e308 aggregate: {mse_large:.3e} (finite)")

    # 4. Invalid and overflow input checks
    invalid_cases = [
        ("Bool input", lambda: weighted_sum([True, 1.0], [1.0, 1.0], 0.0)),
        ("Empty vector", lambda: weighted_sum([], [], 0.0)),
        ("Length mismatch", lambda: weighted_sum([1.0], [1.0, 2.0], 0.0)),
        ("NaN in sigmoid", lambda: sigmoid(float("nan"))),
        ("Inf in relu", lambda: relu(float("inf"))),
        ("Huge integer", lambda: weighted_sum([10**400], [1.0], 0.0)),
        ("Bad activation", lambda: forward_single_neuron([1.0], [1.0], 0.0, "unknown")),
        ("Sum +inf/-inf", lambda: weighted_sum([1e200, -1e200], [1e200, 1e200], 0.0)),
        ("MSE empty", lambda: mean_squared_error([], [])),
        ("MSE mismatch", lambda: mean_squared_error([1.0], [1.0, 2.0])),
        ("MSE bool", lambda: mean_squared_error([True], [1.0])),
        ("MSE NaN", lambda: mean_squared_error([float("nan")], [1.0])),
        ("MSE Inf", lambda: mean_squared_error([float("inf")], [1.0])),
        ("MSE huge int", lambda: mean_squared_error([10**400], [0.0])),
    ]
    for label, fn in invalid_cases:
        try:
            fn()
        except (TypeError, ValueError) as err:
            print(f"  [PASS] {label:<16} -> Caught {type(err).__name__}: {err}")
        else:
            raise AssertionError(f"Expected exception for {label}")
    print()


def print_practical_exercises() -> None:
    """Print beginner practice prompts with expected outputs."""
    print("--- Section 8: Practical Exercises ---")
    print("Exercise 1: Compute z = (x1*w1) + (x2*w2) + bias for x=[1, 0], w=[2, 5], b=-1.")
    print("  Expected output: z = 1.0, step = 1, relu = 1.0, sigmoid ~= 0.7311")
    print("Exercise 2: Set student_features = [0.1, 0.2] in demonstrate_small_network().")
    print("  Expected effect: Smaller hidden activations and lower output prediction.")
    print("Exercise 3: Compute MSE for targets=[1.0, 1.0] and predictions=[1.0, 1.0].")
    print("  Expected output: MSE = 0.0000 (perfect match on these two examples).\n")


def main() -> None:
    """Run all neural network fundamental lessons and verification checks."""
    print("============================================================")
    print("LESSON 04: ARTIFICIAL NEURAL NETWORKS FUNDAMENTALS")
    print("============================================================\n")

    explain_neural_network_intro()
    demonstrate_activation_functions()
    demonstrate_single_neuron()
    demonstrate_small_network()
    explain_training_concepts()
    run_verification_tests()
    print_practical_exercises()


if __name__ == "__main__":
    main()
