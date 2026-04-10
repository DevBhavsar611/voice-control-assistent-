import os
from pathlib import Path

import ollama
import streamlit as st
from dotenv import load_dotenv

from intent import classify_intent
from memory import add_entry, clear_history, get_history
from stt import list_input_devices, transcribe_audio_file, transcribe_microphone
from tools import chat, create_file, handle_compound, summarize, write_code

load_dotenv()
st.set_page_config(page_title="Voice-Controlled Local AI Agent", layout="wide")

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
WRITE_INTENTS = {"create_file", "write_code", "compound"}

if "pending_item" not in st.session_state:
    st.session_state["pending_item"] = None
if "last_run" not in st.session_state:
    st.session_state["last_run"] = None


def render_pipeline(transcription: str, intent_data: dict, action: str, result: str) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown("### 1. 📝 Transcription")
    c1.write(transcription or "-")
    c2.markdown("### 2. 🎯 Detected Intent")
    c2.write(intent_data.get("intent", "-"))
    c3.markdown("### 3. ⚙️ Action Taken")
    c3.write(action or "Awaiting confirmation")
    c4.markdown("### 4. ✅ Result / Output")
    c4.write(result or "-")


def execute_intent(intent_data: dict, transcription: str, model: str) -> tuple[str, str]:
    intent = intent_data.get("intent", "chat")

    if intent == "create_file":
        filename = intent_data.get("filename", "") or "note.txt"
        content = intent_data.get("content", "") or transcription
        result = create_file(filename=filename, content=content)
        return "create_file", result

    if intent == "write_code":
        filename = intent_data.get("filename", "") or "generated_code.txt"
        language = intent_data.get("language", "")
        instruction = intent_data.get("instruction", "") or transcription
        result = write_code(filename=filename, language=language, instruction=instruction, model=model)
        return "write_code", result

    if intent == "summarize":
        text = intent_data.get("content", "") or transcription
        result = summarize(text=text, model=model)
        return "summarize", result

    if intent == "compound":
        enriched = {**intent_data, "instruction": intent_data.get("instruction", transcription)}
        result = handle_compound(intent_data=enriched, model=model)
        return "compound", result

    result = chat(message=transcription, history=get_history(), model=model)
    return "chat", result


def set_pending(transcription: str, intent_data: dict) -> None:
    st.session_state["pending_item"] = {
        "transcription": transcription,
        "intent_data": intent_data,
    }


def set_last_run(transcription: str, intent_data: dict, action: str, result: str, error: str = "") -> None:
    st.session_state["last_run"] = {
        "transcription": transcription,
        "intent_data": intent_data,
        "action": action,
        "result": result,
        "error": error,
    }


def run_action(transcription: str, intent_data: dict, model: str) -> None:
    try:
        action, result = execute_intent(intent_data=intent_data, transcription=transcription, model=model)
        add_entry(transcription, intent_data.get("intent", "chat"), action, result)
        set_last_run(transcription=transcription, intent_data=intent_data, action=action, result=result, error="")
    except Exception as error:
        set_last_run(
            transcription=transcription,
            intent_data=intent_data,
            action="failed",
            result="",
            error=str(error),
        )


def process_transcription(transcription: str, model: str) -> None:
    with st.spinner("Detecting intent..."):
        intent_data = classify_intent(transcription=transcription, model=model)

    if intent_data.get("intent") in WRITE_INTENTS:
        set_pending(transcription=transcription, intent_data=intent_data)
        set_last_run(
            transcription=transcription,
            intent_data=intent_data,
            action="Awaiting confirmation",
            result="",
            error="",
        )
        return

    st.session_state["pending_item"] = None
    with st.spinner("Executing action..."):
        run_action(transcription=transcription, intent_data=intent_data, model=model)

st.title("🎙️ Voice-Controlled Local AI Agent")

installed_models = []
try:
    listing = ollama.list()
    for item in listing.get("models", []):
        model_name = item.get("model") or item.get("name")
        if model_name:
            installed_models.append(model_name)
except Exception as error:
    st.sidebar.error("Ollama is not reachable. Start Ollama and pull your selected model.")
    st.sidebar.caption(f"Backend error: {error}")

model_options = list(dict.fromkeys(installed_models + ["llama3.2:1b", "llama3", "mistral"]))
default_model = os.getenv("OLLAMA_MODEL", "llama3")
if default_model in installed_models:
    default_index = model_options.index(default_model)
elif installed_models:
    default_index = model_options.index(installed_models[0])
else:
    default_index = model_options.index(default_model) if default_model in model_options else 0
model = st.sidebar.selectbox("Ollama Model", model_options, index=default_index)

if st.sidebar.button("Clear History"):
    clear_history()
    st.sidebar.success("Session history cleared.")

input_devices = list_input_devices()
device_labels = [f"Auto ({os.getenv('STT_INPUT_DEVICE', 'default') or 'default'})"] + [
    f"{item['index']}: {item['name']}"
    for item in input_devices
]
selected_device_label = st.sidebar.selectbox("Microphone Input", device_labels, index=0)
selected_device = None
if selected_device_label != device_labels[0]:
    selected_device = int(selected_device_label.split(":", 1)[0])

record_tab, upload_tab = st.tabs(["🎤 Record Microphone", "📁 Upload Audio File"])

with record_tab:
    duration = st.slider("Recording duration (seconds)", 3, 20, 6)
    if st.button("Record and Process", key="record_process"):
        with st.spinner("Recording and transcribing audio..."):
            try:
                transcription = transcribe_microphone(
                    duration=duration,
                    model_size="base",
                    allow_fallback=True,
                    input_device=selected_device,
                )
                process_transcription(transcription=transcription, model=model)
            except Exception as error:
                st.error(f"Could not process microphone input: {error}")

with upload_tab:
    upload = st.file_uploader("Upload .wav or .mp3", type=["wav", "mp3"])
    if st.button("Process Uploaded Audio", key="upload_process"):
        if not upload:
            st.warning("Please upload an audio file first.")
        else:
            audio_path = OUTPUT_DIR / f"_upload_{Path(upload.name).name}"
            audio_path.write_bytes(upload.getvalue())
            with st.spinner("Transcribing uploaded audio..."):
                try:
                    transcription = transcribe_audio_file(audio_path=audio_path, model_size="base", allow_fallback=True)
                    process_transcription(transcription=transcription, model=model)
                except Exception as error:
                    st.error(f"Could not process uploaded audio: {error}")

pending = st.session_state.get("pending_item")
if pending:
    transcription = pending["transcription"]
    intent_data = pending["intent_data"]
    st.warning("This action may write files to output/. Confirm before execution.")
    if st.button("Confirm Execution", key="confirm_execute"):
        with st.spinner("Executing action..."):
            run_action(transcription=transcription, intent_data=intent_data, model=model)
            st.session_state["pending_item"] = None
            st.rerun()

    col_a, col_b = st.columns(2)
    if col_a.button("Run Last Command Again", key="rerun_pending") and st.session_state.get("last_run"):
        last = st.session_state["last_run"]
        with st.spinner("Executing action..."):
            run_action(transcription=last["transcription"], intent_data=last["intent_data"], model=model)
        st.rerun()
    if col_b.button("Clear Current Result", key="clear_pending"):
        st.session_state["pending_item"] = None
        st.session_state["last_run"] = None
        st.rerun()

last_run = st.session_state.get("last_run")
if last_run:
    if last_run.get("error"):
        st.error(f"Action failed: {last_run['error']}")
    render_pipeline(
        last_run["transcription"],
        last_run["intent_data"],
        last_run["action"],
        last_run["result"],
    )

history = get_history()
st.markdown("## Session History")
if history:
    st.dataframe(history, width="stretch")
else:
    st.info("No actions yet in this session.")
