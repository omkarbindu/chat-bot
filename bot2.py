import streamlit as st
import speech_recognition as sr
import json
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import pipeline
from gtts import gTTS
import tempfile

# ---------------- Load JSON Knowledge Base ----------------
@st.cache_resource
def load_json_qa(file_path="knowledge_base.txt"):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    qa_pairs = [f"Q: {item['question']}\nA: {item['answer']}" for item in data]
    return qa_pairs

# ---------------- Create Vector DB ----------------
@st.cache_resource
def create_vector_store(qa_pairs):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_texts(qa_pairs, embeddings)

# ---------------- Speech-to-Text ----------------
def get_audio_input():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("🎤 Speak now...")
        audio = recognizer.listen(source)
    try:
        return recognizer.recognize_google(audio)
    except sr.UnknownValueError:
        return "❌ Sorry, I could not understand your speech."
    except sr.RequestError:
        return "❌ Speech recognition service error."

# ---------------- RAG Answer ----------------
def rag_answer(vectorstore, query):
    docs = vectorstore.similarity_search(query, k=1)  # fetch closest Q&A
    context = docs[0].page_content

    generator = pipeline("text2text-generation", model="google/flan-t5-small")
    response = generator(
        f"Answer the question based on this context:\n\n{context}\n\nQ: {query}\n\nA:",
        max_length=300,
        do_sample=True,
        temperature=0.7
    )

    return context, response[0]["generated_text"]

# ---------------- Streamlit App ----------------
st.set_page_config(page_title="📚 Q&A Chatbot", layout="wide")
st.title("📚 JSON Knowledge Base Chatbot with Mic 🎤")

# Load JSON knowledge base
qa_pairs = load_json_qa()
vectorstore = create_vector_store(qa_pairs)

# Input controls
st.markdown("### 💬 Ask a Question")
col1, col2 = st.columns([10, 1])

with col1:
    query = st.text_input("Type your question here:")

with col2:
    if st.button("🎙️", help="Ask with your voice"):
        query = get_audio_input()
        st.success(f"✅ You said: {query}")

# Process query
if query:
    with st.spinner("🔎 Thinking..."):
        context, answer = rag_answer(vectorstore, query)

        # Show answer
        st.markdown("### ✅ Answer")
        st.markdown(f"**{answer}**")

        # Speak answer
        tts = gTTS(answer)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmpfile:
            tts.save(tmpfile.name)
            st.audio(tmpfile.name, format="audio/mp3")

        # Show closest match from KB
        st.markdown("### 📌 Closest Match from Knowledge Base")
        st.markdown(context)



