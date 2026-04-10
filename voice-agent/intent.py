import json
import os
from typing import Dict

import ollama
from dotenv import load_dotenv

load_dotenv()

ALLOWED_INTENTS = {"create_file", "write_code", "summarize", "chat", "compound"}
SYSTEM_PROMPT = """
You are an intent classifier for a voice-controlled coding assistant.
Return JSON only. Do not return markdown.
Schema:
{
  "intent": "create_file|write_code|summarize|chat|compound",
  "filename": "string",
  "language": "string",
  "content": "string",
  "instruction": "string"
}
Rules:
- intent must be one of allowed values.
- filename empty if not relevant.
- language empty if not relevant.
- content should hold text payload if user dictated content.
- instruction should preserve original user request in concise form.
""".strip()


def _extract_json(text: str) -> Dict[str, str]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def classify_intent(transcription: str, model: str = "") -> Dict[str, str]:
    target_model = model or os.getenv("OLLAMA_MODEL", "llama3")
    response = ollama.chat(
        model=target_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": transcription},
        ],
        options={"temperature": 0},
    )

    message = response.get("message", {}).get("content", "")
    try:
        data = _extract_json(message)
    except Exception:
        data = {
            "intent": "chat",
            "filename": "",
            "language": "",
            "content": "",
            "instruction": transcription,
        }

    normalized = {
        "intent": data.get("intent", "chat"),
        "filename": data.get("filename", ""),
        "language": data.get("language", ""),
        "content": data.get("content", ""),
        "instruction": data.get("instruction", transcription),
    }

    if normalized["intent"] not in ALLOWED_INTENTS:
        normalized["intent"] = "chat"
    return normalized
