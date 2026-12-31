
import requests

url = "http://localhost:11434/api/generate"

prompt = """<|im_start|>user
नमस्ते। अपना परिचय हिंदी में दीजिए। सरल और स्वाभाविक हिंदी का प्रयोग करें।
<|im_end|>
<|im_start|>assistant
"""

payload = {
    "model": "bharat-tiny-v3-3",
    "prompt": prompt,
    "stream": False,
    "options": {
        "temperature": 0.3,
        "top_p": 0.85,
        "repeat_penalty": 1.15,
        "num_predict": 100,
        "num_ctx": 2048,
        "stop": ["<|im_end|>"]
    }
}

response = requests.post(
    url,
    json=payload,
    timeout=300
)

response.raise_for_status()
data = response.json()

print("\n========== BHARAT-TINY CHATML TEST ==========")
print("Response:", repr(data.get("response")))
print("Done:", data.get("done"))
print("Reason:", data.get("done_reason"))
print("Output tokens:", data.get("eval_count"))
