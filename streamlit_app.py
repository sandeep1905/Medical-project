"""Minimal Streamlit UI for the medical FAQ RAG assistant.

Run with: streamlit run streamlit_app.py
All the actual RAG logic lives in src/rag.py - this file is just a thin
input/output wrapper around answer_question().
"""
import streamlit as st

from src.rag import answer_question

st.set_page_config(page_title="Medical FAQ Assistant", page_icon="🩺")

st.title("Medical FAQ Assistant")
st.caption("Grounded in a MedQuAD subset (NIH/MedlinePlus). Demo only - not medical advice.")

question = st.text_input("Ask a medical question")

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Retrieving context and generating answer..."):
        result = answer_question(question)

    st.markdown(result["answer"])

    st.subheader("Sources")
    for s in result["sources"]:
        st.markdown(f"**[{s['rank']}]** {s['focus']} (similarity={s['similarity']}) — {s['url']}")
