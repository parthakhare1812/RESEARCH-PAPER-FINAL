
import requests
import json

url = "http://localhost:11434/api/chat"

payload = {
    "model": "hf.co/arunmcops/Param-1-2.9B-Instruct-GGUF:Q4_K_M",
    "messages": [
        {
            "role": "user",
            "content": "नमस्ते। अपना परिचय हिंदी में दीजिए।"
        }
    ],
    "stream": False,
    "think": False,
    "options": {
        "temperature": 0.2,
        "num_predict": 200
    }
}

response = requests.post(
    url,
    json=payload,
    timeout=300
)

response.raise_for_status()
data = response.json()

print("\n========== PARAM-1 TEST ==========")
print("Response:", repr(data["message"].get("content")))
print("Thinking:", repr(data["message"].get("thinking")))
print("Done:", data.get("done"))
print("Done reason:", data.get("done_reason"))
print("Output tokens:", data.get("eval_count"))
