# Voice-Controlled Local AI Agent

A Streamlit app that transcribes speech, classifies intent with a local LLM, executes safe tools, and keeps session memory.

## Architecture (ASCII)

```
[Microphone / Audio Upload]
            |
            v
      [stt.py: STT]
   (faster-whisper local)
     fallback: Groq API
            |
            v
 [intent.py: JSON intent parse]
     (Ollama llama3/mistral)
            |
            v
    [tools.py: actions]
(create_file/write_code/summarize/chat/compound)
            |
            v
 [memory.py: session history]
   (stored in st.session_state)
            |
            v
      [app.py: Streamlit UI]
```

## Project Structure

```
voice-agent/
├── app.py
├── stt.py
├── intent.py
├── tools.py
├── memory.py
├── output/
│   └── .gitkeep
├── requirements.txt
└── README.md
```

## Setup

1. Install Ollama from https://ollama.com/download
2. Pull at least one model:
   - `ollama pull llama3`
   - `ollama pull mistral`
3. Create and activate a Python environment.
4. Install dependencies:
   - `pip install -r requirements.txt`
5. Configure environment variables securely:
  - Copy `.env.example` to `.env`
  - Set values in `.env`:
    - `OLLAMA_MODEL=llama3`
    - `GROQ_API_KEY=your_key_here`
    - `STT_INPUT_DEVICE=1` (optional mic index or device-name fragment)
  - Keep `.env` private. It is ignored by git.
6. Run the app:
   - `streamlit run app.py`

## Supported Intents

- `create_file`
  - Example: "create file notes.txt with shopping list"
- `write_code`
  - Example: "write Python code for quicksort in quicksort.py"
- `summarize`
  - Example: "summarize this paragraph"
- `chat`
  - Example: "what is the best way to structure a small API?"
- `compound`
  - Example: "summarize this and save to summary.txt"

## Hardware Workarounds

- If local transcription is slow or fails, STT falls back to Groq Whisper when `GROQ_API_KEY` is set.
- Use `whisper-base` level (`model_size="base"`) for lower resource machines.
- Keep audio clips short (5-20 seconds) for faster turnaround.
- If recording is silent or fails, set `STT_INPUT_DEVICE` in `.env` to the correct mic index/name.

## Safety Constraints

- All file writes are restricted to `./output/` with absolute-path checks.
- Human confirmation is required before write-capable intents execute.
- UI shows graceful errors for unintelligible audio or unsupported mappings.
