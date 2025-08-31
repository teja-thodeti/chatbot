import streamlit as st
import requests
import json
import time

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3"
MAX_RECENT_MESSAGES = 8   

def trim_messages(messages, max_recent=MAX_RECENT_MESSAGES):
    system_msgs = [m for m in messages if m["role"] == "system"]
    other_msgs = [m for m in messages if m["role"] != "system"]
    other_msgs = other_msgs[-max_recent:]
    return system_msgs + other_msgs

st.set_page_config(page_title="Local LLM Chat", page_icon="🤖")
st.title("Local LLM Chat (Ollama + Streamlit)")

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role":"system", "content":"You are a helpful assistant."}
    ]

for m in st.session_state["messages"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Say something"):
    st.session_state["messages"].append({"role":"user","content":prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    payload = {
        "model": MODEL_NAME,
        "messages": trim_messages(st.session_state["messages"])
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, stream=True, timeout=60)
        resp.raise_for_status()
    except Exception as e:
        with st.chat_message("assistant"):
            st.markdown(f"Error contacting Ollama: {e}")
    else:
        assistant_text = ""
        with st.chat_message("assistant"):
            response_area = st.empty()
            for raw in resp.iter_lines(decode_unicode=True):
                if not raw:
                    continue
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                content = data.get("message", {}).get("content")
                if content:
                    assistant_text += content
                    response_area.markdown(assistant_text)
        st.session_state["messages"].append({"role":"assistant", "content": assistant_text})
