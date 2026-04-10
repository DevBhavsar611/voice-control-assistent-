import os
from pathlib import Path
from typing import Dict, List

import ollama
from dotenv import load_dotenv

load_dotenv()

OUTPUT_DIR = (Path(__file__).resolve().parent / "output").resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _safe_output_path(filename: str) -> Path:
    if not filename:
        raise ValueError("Filename is required.")

    base_abs = os.path.abspath(str(OUTPUT_DIR))
    candidate = (OUTPUT_DIR / filename).resolve()
    candidate_abs = os.path.abspath(str(candidate))
    if os.path.commonpath([base_abs, candidate_abs]) != base_abs:
        raise ValueError("Refusing to write outside ./output/ directory.")

    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


def _ask_ollama(system_prompt: str, user_prompt: str, model: str = "") -> str:
    target_model = model or os.getenv("OLLAMA_MODEL", "llama3")
    response = ollama.chat(
        model=target_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.get("message", {}).get("content", "").strip()


def create_file(filename: str, content: str = "") -> str:
    path = _safe_output_path(filename)
    path.write_text(content, encoding="utf-8")
    return f"Created {path.name}"


def write_code(filename: str, language: str, instruction: str, model: str = "") -> str:
    system = "You generate clean, runnable code only. No markdown wrappers."
    prompt = (
        f"Language: {language or 'text'}\n"
        f"Task: {instruction}\n"
        "Return only the code content."
    )
    code = _ask_ollama(system_prompt=system, user_prompt=prompt, model=model)
    path = _safe_output_path(filename)
    path.write_text(code, encoding="utf-8")
    return f"Generated code in {path.name}"


def summarize(text: str, model: str = "") -> str:
    system = "Summarize the user text clearly in 3-6 bullet points."
    return _ask_ollama(system_prompt=system, user_prompt=text, model=model)


def chat(message: str, history: List[Dict[str, str]], model: str = "") -> str:
    target_model = model or os.getenv("OLLAMA_MODEL", "llama3")
    messages = [{"role": "system", "content": "You are a helpful local AI assistant."}]

    for item in history[-8:]:
        messages.append({"role": "user", "content": item.get("transcription", "")})
        messages.append({"role": "assistant", "content": item.get("result", "")})

    messages.append({"role": "user", "content": message})
    response = ollama.chat(model=target_model, messages=messages)
    return response.get("message", {}).get("content", "").strip()


def handle_compound(intent_data: Dict[str, str], model: str = "") -> str:
    instruction = intent_data.get("instruction", "")
    filename = intent_data.get("filename", "") or "summary.txt"
    source_text = intent_data.get("content", "") or instruction

    if "summarize" in instruction.lower() and "save" in instruction.lower():
        summary = summarize(source_text, model=model)
        create_file(filename=filename, content=summary)
        return f"Summarized text and saved output to {filename}"

    if "create" in instruction.lower() and filename:
        create_file(filename=filename, content=intent_data.get("content", ""))
        return f"Created file {filename} from compound command"

    return "Compound command recognized, but no executable chain was mapped."
