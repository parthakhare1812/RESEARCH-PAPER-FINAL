
import requests
import json
import time

OLLAMA_URL = "http://localhost:11434/api/generate"

payload = {
    "model": "qwen2.5:3b",
    "prompt": """Summarize this conversation in one concise sentence.

User: I have an exam next week.
Assistant: You should revise daily and practice previous questions.
User: I will start with mathematics today.

Write only the summary.""",
    "stream": False,
    "options": {
        "temperature": 0,
        "num_predict": 100
    }
}

start = time.time()

response = requests.post(
    OLLAMA_URL,
    json=payload,
    timeout=300
)

response.raise_for_status()

result = response.json()

print("MODEL:", result.get("model"))
print("SUMMARY:", result.get("response"))
print("GENERATION TIME:", round(time.time() - start, 2), "seconds")
print("TOTAL TOKENS:", result.get("eval_count"))
