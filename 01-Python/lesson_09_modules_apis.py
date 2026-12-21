# NVIDIA AI Engineering
# Lesson 09: Python Modules and APIs

import datetime as dt  # Aliasing a module with 'as'
import json
import math
import os
from pathlib import Path
from random import choice, randint  # Importing specific functions
import socket
import tempfile
import urllib.error
import urllib.request


# ============================================================
# PART A - PYTHON MODULES
# ============================================================


def run_part_a_modules():
    """Demonstrate Python modules, imports, built-in libraries, and JSON."""
    print("============================================================")
    print("PART A: PYTHON MODULES")
    print("============================================================\n")

    # ------------------------------------------------------------
    # 1. What Are Python Modules? & 2. Importing with import
    # ------------------------------------------------------------
    # A module is simply a .py file containing reusable functions,
    # classes, and variables. Using 'import math' loads the math module.
    print("--- 1 & 2. What Are Modules & import ---")
    print(f"math.sqrt(64) = {math.sqrt(64)}")
    print(f"math.ceil(4.2) = {math.ceil(4.2)}\n")

    # ------------------------------------------------------------
    # 3. Importing Specific Functions Using from ... import
    # ------------------------------------------------------------
    # We imported 'randint' and 'choice' directly at the top of this file,
    # so we can call them without prefixing them with 'random.'.
    print("--- 3. Specific Imports (from random import ...) ---")
    sample_models = ["Llama-3-8B", "Mistral-7B", "Nemotron-Mini"]
    print(f"Random batch size (1-8): {randint(1, 8)}")
    print(f"Randomly selected model: {choice(sample_models)}\n")

    # ------------------------------------------------------------
    # 4. Aliasing Modules Using as
    # ------------------------------------------------------------
    # 'import datetime as dt' gives a shorter alias for convenience.
    print("--- 4. Module Aliasing (import datetime as dt) ---")
    current_time = dt.datetime.now()
    print(f"Current date/time: {current_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    # ------------------------------------------------------------
    # 5. Built-in Modules (math, random, datetime, os, pathlib)
    # ------------------------------------------------------------
    print("--- 5. Built-in Modules Overview ---")
    current_script = Path(__file__).resolve()
    print(f"os.name:               {os.name}")
    print(f"Current working dir:   {os.getcwd()}")
    print(f"Script filename:       {current_script.name}")
    print(f"Parent folder:         {current_script.parent}\n")

    # ------------------------------------------------------------
    # 6. JSON Module: dumps(), loads(), dump(), load()
    # ------------------------------------------------------------
    # JSON (JavaScript Object Notation) is the universal text format for APIs.
    # - json.dumps(obj)       -> Python dict/list -> JSON string
    # - json.loads(text)      -> JSON string      -> Python dict/list
    # - json.dump(obj, file)  -> Python dict/list -> write to .json file
    # - json.load(file)       -> read .json file  -> Python dict/list
    print("--- 6. JSON Module (dumps, loads, dump, load) ---")

    request_payload = {
        "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "temperature": 0.2,
        "max_tokens": 128,
    }

    # Convert dictionary to formatted JSON string and back
    json_text = json.dumps(request_payload, indent=2)
    print("json.dumps() output:")
    print(json_text)

    parsed_payload = json.loads(json_text)
    print(f"json.loads() model field: {parsed_payload['model']}")

    # Save to a temporary JSON file and read it back without cluttering 01-Python
    with tempfile.TemporaryDirectory() as temp_dir:
        json_file_path = Path(temp_dir) / "sample_config.json"
        with open(json_file_path, "w", encoding="utf-8") as file_out:
            json.dump(request_payload, file_out, indent=2)

        with open(json_file_path, "r", encoding="utf-8") as file_in:
            loaded_config = json.load(file_in)
        print(f"json.load() read max_tokens: {loaded_config['max_tokens']}\n")

    # ------------------------------------------------------------
    # 7. Standard-Library vs. Third-Party Packages
    # ------------------------------------------------------------
    # A package is a folder of related modules (like Python's 'urllib' package).
    # - Standard-library packages ship with Python (json, math, pathlib, urllib).
    # - Third-party packages are installed separately via pip into .venv
    #   (e.g., numpy, pandas, requests, openai).
    print("--- 7. Standard-Library vs. Third-Party Packages ---")
    print("Standard library used here: math, random, datetime, os, pathlib, json, urllib")
    print("Third-party examples (pip): numpy, pandas, requests, openai\n")

    # ------------------------------------------------------------
    # 8. __name__ == '__main__' and Why It Is Useful
    # ------------------------------------------------------------
    # When you run a script directly, Python sets __name__ to '__main__'.
    # When another file imports this script, __name__ is the module's name.
    # Putting main() inside 'if __name__ == "__main__":' prevents menus or tests
    # from auto-running when you reuse functions via import.
    print("--- 8. Understanding __name__ == '__main__' ---")
    print(f"Current value of __name__: '{__name__}'\n")


# ============================================================
# PART B - API FUNDAMENTALS
# ============================================================


def run_part_b_apis():
    """Explain API concepts, HTTP basics, security, and NVIDIA NIM integration."""
    print("============================================================")
    print("PART B: API FUNDAMENTALS")
    print("============================================================\n")

    # ------------------------------------------------------------
    # 1. What Is an API? & 2. Client-Server Communication
    # ------------------------------------------------------------
    # An API (Application Programming Interface) is a set of rules that lets
    # your Python program (the client) request data or AI predictions from
    # another system (the server) over HTTP/HTTPS.
    print("--- 1 & 2. What Is an API & Client-Server Communication ---")
    print("Client (Python script) --[HTTP Request]--> Server (API)")
    print("Client (Python script) <--[JSON Response]-- Server (API)\n")

    # ------------------------------------------------------------
    # 3. API Endpoints and URLs & 4. HTTP Methods (GET and POST)
    # ------------------------------------------------------------
    # - Endpoint URL: the exact web address for an API resource.
    # - GET : fetches/reads data (no request body).
    # - POST: sends JSON data (such as an AI prompt) to process/create output.
    print("--- 3 & 4. Endpoints, URLs, GET, and POST ---")
    demo_get_url = "https://jsonplaceholder.typicode.com/posts/1"
    example_nim_endpoint = "https://integrate.api.nvidia.com/v1/chat/completions"

    # Constructing a GET request object (without sending it yet)
    sample_get_request = urllib.request.Request(demo_get_url, method="GET")
    print(f"GET endpoint:  {sample_get_request.full_url} (method={sample_get_request.get_method()})")
    print(f"POST endpoint: {example_nim_endpoint} (used to send prompts)\n")

    # ------------------------------------------------------------
    # 5. Common HTTP Status Codes
    # ------------------------------------------------------------
    print("--- 5. Common HTTP Status Codes ---")
    status_codes = {
        200: "OK - Request succeeded",
        201: "Created - New resource created successfully",
        400: "Bad Request - Invalid JSON or missing required parameters",
        401: "Unauthorized - Missing or invalid API key",
        404: "Not Found - Endpoint URL or resource does not exist",
        500: "Internal Server Error - Problem on the server side",
    }
    for code, description in status_codes.items():
        print(f"  {code}: {description}")
    print()

    # ------------------------------------------------------------
    # 6. JSON Request and Response Structures
    # ------------------------------------------------------------
    print("--- 6. Sample LLM JSON Request Structure ---")
    sample_llm_request = {
        "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "messages": [
            {"role": "system", "content": "You are a helpful AI engineering tutor."},
            {"role": "user", "content": "Explain RAG in one sentence."},
        ],
        "temperature": 0.2,
        "max_tokens": 100,
    }
    print(json.dumps(sample_llm_request, indent=2))
    print()

    # ------------------------------------------------------------
    # 7. HTTP Error Handling (urllib.error)
    # ------------------------------------------------------------
    # Real API calls can fail due to:
    # - urllib.error.HTTPError : server returned 4xx or 5xx status code.
    # - urllib.error.URLError  : no internet, DNS failure, or timeout.
    # - json.JSONDecodeError   : server returned non-JSON text.
    print("--- 7. HTTP Error Handling Pattern ---")
    print("Always wrap urllib.request.urlopen() in try/except for:")
    print("  1) urllib.error.HTTPError (400/401/404/500)")
    print("  2) urllib.error.URLError (network or timeout issues)")
    print("  3) json.JSONDecodeError (invalid JSON response)\n")

    # ------------------------------------------------------------
    # 8 & 9. API Keys, Environment Variables, and GitHub Safety
    # ------------------------------------------------------------
    # Store API keys in environment variables (or a .env file ignored by .gitignore).
    # NEVER hardcode API keys in .py files or push them to GitHub:
    # - Anyone on GitHub can steal your key and exhaust your credits/quota.
    # - Automated scanners detect leaked keys within seconds.
    print("--- 8 & 9. API Keys & Environment Variables ---")
    nvidia_api_key = os.environ.get("NVIDIA_API_KEY")
    if nvidia_api_key:
        print("NVIDIA_API_KEY status: Found in environment (value kept hidden).")
    else:
        print("NVIDIA_API_KEY status: Not set (safe - not required for this lesson).")
    print("Rule: Never hardcode API keys or commit .env files to Git/GitHub.\n")

    # ------------------------------------------------------------
    # 10. Introduction to NVIDIA NIM and LLM API Integration
    # ------------------------------------------------------------
    # NVIDIA NIM (NVIDIA Inference Microservices) exposes optimized AI models
    # over an OpenAI-compatible REST API.
    #
    # Illustrative request template (NOT executed in this lesson; requires a
    # valid NVIDIA_API_KEY and access to the selected model):
    #   headers = {
    #       "Authorization": f"Bearer {os.environ.get('NVIDIA_API_KEY', '')}",
    #       "Content-Type": "application/json",
    #   }
    #   body = json.dumps(sample_llm_request).encode("utf-8")
    #   req = urllib.request.Request(
    #       "https://integrate.api.nvidia.com/v1/chat/completions",
    #       data=body,
    #       headers=headers,
    #       method="POST",
    #   )
    print("--- 10. Introduction to NVIDIA NIM ---")
    print(
        "Illustrative template: NVIDIA NIM calls models like "
        "nvidia/nemotron-3.5-lightning-30b-a3b"
    )
    print(
        "using HTTPS POST with Bearer auth (requires a valid NVIDIA_API_KEY "
        "and model access).\n"
    )


# ============================================================
# PART C - MINI-PROJECT: AI API RESPONSE ANALYZER
# ============================================================

PUBLIC_DEMO_API_URL = "https://jsonplaceholder.typicode.com/posts/1"


def get_sample_ai_response_json():
    """Return a realistic sample LLM API response formatted as a JSON string."""
    sample_response = {
        "status_code": 200,
        "id": "chatcmpl-demo-001",
        "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": (
                        "Retrieval-Augmented Generation (RAG) retrieves relevant "
                        "documents from a knowledge base before generating an answer."
                    ),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 24,
            "completion_tokens": 19,
            "total_tokens": 43,
        },
    }
    return json.dumps(sample_response, indent=2)


def display_sample_ai_response():
    """Print the built-in sample AI API JSON response."""
    print("\n--- Sample AI API Response (Offline Demo) ---")
    print(get_sample_ai_response_json())


def extract_response_summary(parsed_data):
    """Safely inspect parsed JSON data and print status, model, text, and usage."""
    if not isinstance(parsed_data, dict):
        print("Expected a JSON object (dictionary) at the top level.")
        return

    # Safely extract top-level fields using .get() with fallback defaults
    status_code = parsed_data.get("status_code", "Not provided")
    response_id = parsed_data.get("id", "Not provided")
    model_name = parsed_data.get("model", "Not provided")

    # Safely extract nested fields from 'choices'
    assistant_reply = "Not found"
    finish_reason = "Not provided"
    choices = parsed_data.get("choices")
    if isinstance(choices, list) and len(choices) > 0 and isinstance(choices[0], dict):
        first_choice = choices[0]
        finish_reason = first_choice.get("finish_reason", "Not provided")
        message = first_choice.get("message")
        if isinstance(message, dict):
            assistant_reply = message.get("content", "Not found")

    # Safely extract nested token counts from 'usage'
    usage = parsed_data.get("usage")
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens", "N/A")
        completion_tokens = usage.get("completion_tokens", "N/A")
        total_tokens = usage.get("total_tokens", "N/A")
    else:
        prompt_tokens = completion_tokens = total_tokens = "N/A"

    print("\n--- Analyzed Response Summary ---")
    print(f"Status Code:       {status_code}")
    print(f"Response ID:       {response_id}")
    print(f"Model:             {model_name}")
    print(f"Finish Reason:     {finish_reason}")
    print(f"Assistant Content: {assistant_reply}")
    print(
        f"Token Usage:       prompt={prompt_tokens}, "
        f"completion={completion_tokens}, total={total_tokens}"
    )


def analyze_json_response():
    """Let the user analyze either the sample AI JSON or custom pasted JSON."""
    print("\n--- Analyze JSON Response Data ---")
    print("1. Analyze built-in sample AI API response")
    print("2. Paste your own single-line JSON string")

    sub_choice = input("Select (1 or 2): ").strip()

    if sub_choice == "1":
        raw_json = get_sample_ai_response_json()
    elif sub_choice == "2":
        raw_json = input("Paste single-line JSON here: ").strip()
        if not raw_json:
            print("Input cannot be empty.")
            return
    else:
        print("Invalid selection. Returning to main menu.")
        return

    try:
        parsed_data = json.loads(raw_json)
    except json.JSONDecodeError as err:
        print(f"Invalid JSON format: {err.msg} (line {err.lineno}, column {err.colno}).")
        return

    extract_response_summary(parsed_data)


def validate_response_field(data_dict, field_name, expected_type, type_label):
    """Validate that a JSON field exists and matches the expected Python type."""
    if field_name not in data_dict:
        return f"Missing ('{field_name}' not found)"

    value = data_dict[field_name]
    # Reject booleans when expecting int because bool is a subclass of int in Python
    if expected_type is int and isinstance(value, bool):
        return f"Invalid type for '{field_name}' (got bool, expected {type_label})"
    if not isinstance(value, expected_type):
        return (
            f"Invalid type for '{field_name}' "
            f"(got {type(value).__name__}, expected {type_label})"
        )
    return value


def fetch_public_demo_api(timeout_seconds=5):
    """Fetch sample JSON from JSONPlaceholder (a demo REST API, not an AI model)."""
    print("\n--- Fetching Public Demonstration GET API ---")
    print(f"URL: {PUBLIC_DEMO_API_URL}")
    print("Note: JSONPlaceholder is a public demonstration API, NOT an AI model.")

    request = urllib.request.Request(
        PUBLIC_DEMO_API_URL,
        headers={"User-Agent": "NVIDIA-AI-Engineering-Lesson09/1.0"},
        method="GET",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            http_status = response.status
            content_type = response.headers.get("Content-Type", "Unknown")
            raw_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        print(f"HTTP Error: Server returned status {err.code} ({err.reason}).")
        return
    except urllib.error.URLError as err:
        # urllib often wraps socket/connect timeouts inside URLError.reason
        if isinstance(err.reason, (TimeoutError, socket.timeout)):
            print(f"Timeout Error: Request timed out after {timeout_seconds} seconds.")
        else:
            print(f"Network Error: Could not reach API ({err.reason}).")
        return
    except (TimeoutError, socket.timeout):
        print(f"Timeout Error: Request timed out after {timeout_seconds} seconds.")
        return
    except OSError as err:
        print(f"Connection/OS Error: {err}")
        return

    try:
        data = json.loads(raw_body)
    except json.JSONDecodeError as err:
        print(f"Invalid JSON received from server: {err}")
        return

    if not isinstance(data, dict):
        print("Unexpected response format: expected a JSON object.")
        return

    post_id = validate_response_field(data, "id", int, "int")
    user_id = validate_response_field(data, "userId", int, "int")
    title = validate_response_field(data, "title", str, "str")
    body = validate_response_field(data, "body", str, "str")

    print("\n--- Live Demo API Response ---")
    print(f"HTTP Status:  {http_status}")
    print(f"Content-Type: {content_type}")
    print(f"Post ID:      {post_id}")
    print(f"User ID:      {user_id}")
    print(f"Title:        {title}")
    print(f"Body:         {body}")


def display_menu():
    """Display the AI API Response Analyzer menu."""
    print("\n=== AI API Response Analyzer ===")
    print("1. Display a sample AI API response")
    print("2. Analyze JSON response data")
    print("3. Fetch sample data from a public GET API")
    print("4. Exit")


def run_api_response_analyzer():
    """Run the interactive menu loop for the AI API Response Analyzer."""
    while True:
        display_menu()
        try:
            choice = int(input("Choose an option (1-4): "))
        except ValueError:
            print("Invalid input. Please enter a whole number from 1 to 4.")
            continue

        if choice == 1:
            display_sample_ai_response()
        elif choice == 2:
            analyze_json_response()
        elif choice == 3:
            fetch_public_demo_api(timeout_seconds=5)
        elif choice == 4:
            print("Exiting AI API Response Analyzer. Great work on Lesson 09!")
            break
        else:
            print("Invalid choice. Please select an option between 1 and 4.")


def main():
    """Run Part A, Part B, and the Part C mini-project."""
    run_part_a_modules()
    run_part_b_apis()
    run_api_response_analyzer()


if __name__ == "__main__":
    main()
