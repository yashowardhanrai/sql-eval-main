import json
import pandas as pd
import time
import re
import os

from models.ollama_client import generate_sql
from evaluator.execute_sql import execute_query
from evaluator.metrics import (
    execution_accuracy,
    valid_sql,
    exact_match
)

# Models to evaluate
MODELS = [
    "qwen2.5-coder:7b",
    "deepseek-coder-v2:16b",
]

DATABASE_PATH = "database/company.db"

SCHEMA = """
departments(dept_id, dept_name)

employees(emp_id, emp_name, age, salary, dept_id, joining_date)

projects(project_id, project_name, dept_id)

employee_projects(emp_id, project_id, hours_worked)
"""


def clean_sql_response(response_text):

    if not response_text:
        return ""

    response_text = response_text.strip()

    response_text = re.sub(
        r"```sql",
        "",
        response_text,
        flags=re.IGNORECASE
    )

    response_text = re.sub(
        r"```",
        "",
        response_text
    )

    response_text = response_text.strip()

    return response_text


# Create results directory automatically
os.makedirs(
    "results",
    exist_ok=True
)

# Load dataset
with open(
    "datasets/sql_questions.json",
    "r"
) as f:

    questions = json.load(f)

results = []

for model_name in MODELS:

    print("\n" + "=" * 60)
    print(f"Evaluating Model: {model_name}")
    print("=" * 60)

    for item in questions:

        question = item["question"]

        expected_sql = item["answer"]

        prompt = f"""
You are an SQL expert.

Database Schema:

{SCHEMA}

Question:
{question}

Generate ONLY SQL query.

Rules:
1. Output ONLY SQL
2. No explanation
3. No markdown
4. No ```sql blocks
"""

        print("\nQuestion:")
        print(question)

        try:

            start_time = time.time()

            raw_response = generate_sql(
                model_name,
                prompt
            )

            latency = time.time() - start_time

            generated_sql = clean_sql_response(
                raw_response
            )

            print("\nGenerated SQL:")
            print(generated_sql)

            predicted_output = execute_query(
                DATABASE_PATH,
                generated_sql
            )

            expected_output = execute_query(
                DATABASE_PATH,
                expected_sql
            )

            predicted_result = predicted_output.get(
                "result",
                []
            )

            expected_result = expected_output.get(
                "result",
                []
            )

            is_execution_correct = execution_accuracy(
                predicted_result,
                expected_result
            )

            is_valid_sql = valid_sql(
                predicted_output.get(
                    "success",
                    False
                )
            )

            is_exact_match = exact_match(
                generated_sql,
                expected_sql
            )

        except Exception as e:

            print(
                f"ERROR: {e}"
            )

            latency = 0

            generated_sql = ""

            is_execution_correct = False

            is_valid_sql = False

            is_exact_match = False

        results.append({

            "model": model_name,

            "question": question,

            "generated_sql": generated_sql,

            "expected_sql": expected_sql,

            "execution_correct":
            is_execution_correct,

            "valid_sql":
            is_valid_sql,

            "exact_match":
            is_exact_match,

            "latency_seconds":
            round(latency, 2)
        })

# Raw outputs
results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/raw_outputs.csv",
    index=False
)

# Leaderboard
leaderboard = results_df.groupby(
    "model"
).agg({

    "execution_correct": "mean",

    "valid_sql": "mean",

    "exact_match": "mean",

    "latency_seconds": "mean"

}).reset_index()

leaderboard[
    "execution_correct"
] = (
    leaderboard[
        "execution_correct"
    ] * 100
).round(2)

leaderboard[
    "valid_sql"
] = (
    leaderboard[
        "valid_sql"
    ] * 100
).round(2)

leaderboard[
    "exact_match"
] = (
    leaderboard[
        "exact_match"
    ] * 100
).round(2)

leaderboard[
    "latency_seconds"
] = (
    leaderboard[
        "latency_seconds"
    ]
).round(2)

leaderboard.rename(
    columns={

        "execution_correct":
        "execution_accuracy_percent",

        "valid_sql":
        "valid_sql_percent",

        "exact_match":
        "exact_match_percent",

        "latency_seconds":
        "avg_latency_seconds"

    },

    inplace=True
)

leaderboard.to_csv(
    "results/leaderboard.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL LEADERBOARD")
print("=" * 60)

print(leaderboard)

print(
    "\nSaved files:"
)

print(
    "results/raw_outputs.csv"
)

print(
    "results/leaderboard.csv"
)