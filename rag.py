import streamlit as st
import speech_recognition as sr
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import pipeline
import re

# -------------------------
# 1. Load PDF & Build Knowledge Base
# -------------------------
def load_pdf(pdf_file):
    pdf_reader = PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() or ""
    return text

def create_vector_store(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_text(text)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(chunks, embeddings)
    return vectorstore

# -------------------------
# 2. Ask Question (Text + Mic)
# -------------------------
def get_audio_input():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("🎤 Speak now...")
        audio = recognizer.listen(source)
    try:
        return recognizer.recognize_google(audio)
    except sr.UnknownValueError:
        return "Sorry, I could not understand your speech."
    except sr.RequestError:
        return "Speech recognition service error."

# -------------------------
# 3. Highlight matched words
# -------------------------
def highlight_text(context, query):
    words = query.split()
    for word in words:
        pattern = re.compile(rf"({re.escape(word)})", re.IGNORECASE)
        context = pattern.sub(r"**\1**", context)  # bold highlight
    return context

# -------------------------
# 4. RAG Pipeline (Retriever + LLM)
# -------------------------
def rag_answer(vectorstore, query):
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 1})
    docs = retriever.get_relevant_documents(query)

    if not docs:
        return "❌ No relevant answer found in the document.", ""

    context = docs[0].page_content
    highlighted_context = highlight_text(context, query)

    generator = pipeline("text2text-generation", model="google/flan-t5-small")
    response = generator(f"Answer the question based only on this context:\n\n{context}\n\nQ: {query}\n\nA:",
                         max_length=200, do_sample=True, temperature=0.7)

    answer = response[0]['generated_text']

    return highlighted_context, answer

# -------------------------
# 5. Streamlit App
# -------------------------
st.title("📄 RAG-based PDF QA Bot with Mic 🎤")

pdf_file = st.file_uploader("Upload a PDF", type="pdf")
query = st.text_input("Ask a question about the PDF:")

if st.button("🎤 Use Microphone"):
    query = get_audio_input()
    st.write(f"**You said:** {query}")

if pdf_file and query:
    with st.spinner("🔎 Searching for the best answer..."):
        text = load_pdf(pdf_file)
        vectorstore = create_vector_store(text)
        context, answer = rag_answer(vectorstore, query)

        st.markdown("### ✅ Answer")
        st.markdown(f"**{answer}**")   # Answer in bold

        st.markdown("### 📌 Found in PDF")
        st.markdown(context)  # Highlighted context
