import time

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from rag_chain import build_chain
from remote_embeddings import EMBEDDING_URL

HEALTH_URL = f"{EMBEDDING_URL.rstrip('/')}/health"


def _embedding_awake(timeout: float = 3.0) -> bool:
    try:
        return httpx.get(HEALTH_URL, timeout=timeout).status_code == 200
    except httpx.HTTPError:
        return False


def ensure_embedding_ready(slot, max_wait: float = 120.0) -> bool:
    if _embedding_awake():
        slot.empty()
        return True

    deadline = time.monotonic() + max_wait
    slot.info("⏳ Embedding service is waking up… this can take ~30–60s on first load.")
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if _embedding_awake(timeout=min(10.0, remaining)):
            slot.empty()
            return True
        sleep_s = min(2.0, max(0.0, deadline - time.monotonic()))
        if sleep_s > 0:
            time.sleep(sleep_s)

    slot.error("Embedding service did not wake up in time. Please try again.")
    return False

SAMPLE_QUESTIONS = [
    "Why is my mobile internet so slow?",
    "My calls keep dropping — what should I do?",
    "How do I activate international roaming?",
    "Why is my bill higher than usual this month?",
    "My phone shows SIM not detected after a restart",
    "How do I enable Wi-Fi calling?",
    "I was charged for roaming but had a bundle active",
    "How do I unlock my phone for another network?",
]

st.set_page_config(
    page_title="Telecom Support Chat",
    page_icon="📡",
    layout="centered",
)

@st.cache_resource
def get_chain():
    return build_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "embedding_ready" not in st.session_state:
    st.session_state.embedding_ready = False

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📡 Telecom Support")
    st.caption("Powered by RAG · Qwen3-32B on Groq")
    st.divider()

    st.markdown("**Sample questions**")
    st.caption("Click one to send it instantly.")
    for q in SAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True):
            st.session_state.pending_question = q

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []

# ── Main ─────────────────────────────────────────────────────────────────────
st.title("Customer Care Assistant")
st.caption("Ask me anything about your mobile service — connectivity, billing, SIM, roaming, and more.")
status_slot = st.empty()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Resolve question from chat input or sidebar button click
question = st.chat_input("Describe your issue…")
if st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None

checked_this_run = False
if not st.session_state.embedding_ready:
    st.session_state.embedding_ready = ensure_embedding_ready(status_slot)
    checked_this_run = True

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        ready = (
            st.session_state.embedding_ready
            if checked_this_run
            else ensure_embedding_ready(st.empty())
        )
        if not ready:
            st.session_state.embedding_ready = False
            st.stop()
        st.session_state.embedding_ready = True
        chain = get_chain()
        response = st.write_stream(chain.stream(question))

    st.session_state.messages.append({"role": "assistant", "content": response})
