"""Optional examples for four hosted text-generation APIs."""
import os
import requests

def generate(provider, model, prompt):
    keys = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY",
            "claude": "ANTHROPIC_API_KEY", "huggingface": "HF_TOKEN"}
    if provider not in keys or not model or not prompt.strip():
        raise ValueError("Choose a provider and supply a model and prompt.")
    key = os.environ.get(keys[provider])
    if not key:
        raise ValueError(f"Set {keys[provider]} before using this provider.")
    if provider == "openai":
        response = requests.post("https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "input": prompt}, timeout=90)
        response.raise_for_status()
        return "\n".join(part["text"] for item in response.json().get("output", [])
            if item.get("type") == "message" for part in item.get("content", [])
            if part.get("type") == "output_text")
    if provider == "gemini":
        response = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": key},
            json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=90)
        response.raise_for_status()
        return "\n".join(p["text"] for p in response.json()["candidates"][0]["content"]["parts"]
                         if "text" in p and not p.get("thought"))
    if provider == "claude":
        response = requests.post("https://api.anthropic.com/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            json={"model": model, "max_tokens": 300,
                  "messages": [{"role": "user", "content": prompt}]}, timeout=90)
        response.raise_for_status()
        return "\n".join(p["text"] for p in response.json()["content"] if p.get("type") == "text")
    response = requests.post("https://router.huggingface.co/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "messages": [{"role": "user", "content": prompt}]}, timeout=90)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]
