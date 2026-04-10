from datetime import datetime
from typing import Dict, List

import streamlit as st

HISTORY_KEY = "voice_agent_history"


def _init_history() -> None:
    if HISTORY_KEY not in st.session_state:
        st.session_state[HISTORY_KEY] = []


def add_entry(transcription: str, intent: str, action: str, result: str) -> None:
    _init_history()
    st.session_state[HISTORY_KEY].append(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "transcription": transcription,
            "intent": intent,
            "action": action,
            "result": result,
        }
    )


def get_history() -> List[Dict[str, str]]:
    _init_history()
    return st.session_state[HISTORY_KEY]


def clear_history() -> None:
    st.session_state[HISTORY_KEY] = []
