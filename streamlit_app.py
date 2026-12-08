import streamlit as st
import torch

import config as C
from generate import load_model, predict_next, complete_sentence, generate_text

st.set_page_config(page_title="Mini Transformer", page_icon="🤖")
st.title("🤖 Mini Transformer – Text Generator")


@st.cache_resource                      # load the model once, not on every click
def get_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return load_model(device)


if not C.CKPT_PATH.exists():
    st.error("No trained model found. Run `python train.py` first.")
    st.stop()

model, vocab = get_model()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Sidebar controls ----------
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Mode", ["Generate text", "Complete sentence", "Next-word prediction"])
    num_words = st.slider("Words to generate", 20, 200, 100, 10)
    temperature = st.slider("Temperature (creativity)", 0.2, 1.5, 0.8, 0.1)
    top_k = st.slider("Top-k", 1, 30, 10)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    st.caption(f"Vocabulary size: {len(vocab)} words")

# ---------- Show previous messages ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# ---------- New prompt ----------
prompt = st.chat_input("Type a prompt, e.g. the elephant")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    unknown = []
    if mode == "Generate text":
        reply, unknown = generate_text(model, vocab, prompt, num_words, temperature, top_k)
    elif mode == "Complete sentence":
        reply, unknown = complete_sentence(model, vocab, prompt,
                                           temperature=temperature, top_k=top_k)
    else:
        preds = predict_next(model, vocab, prompt, k=5)
        reply = "Most likely next words:\n\n" + "\n".join(
            f"- **{w}** ({p:.1%})" for w, p in preds
        )

    if unknown:
        reply += f"\n\n*Ignored words not in the dataset: {', '.join(unknown)}*"

    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)