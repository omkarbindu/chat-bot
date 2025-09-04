import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.memory import ConversationBufferMemory
from transformers import pipeline

# ✅ Hugging Face LLM (No API Key Needed)
hf_pipeline = pipeline("text-generation", model="tiiuae/falcon-7b-instruct", device=-1)

# Streamlit App Title
st.set_page_config(page_title="PDF Chatbot (Hugging Face)", layout="wide")
st.title("📄 AI PDF Chatbot (No API Key Required)")
st.write("Upload a PDF and ask questions. The chatbot will answer using Hugging Face models locally.")

# Sidebar for PDF Upload
with st.sidebar:
    st.subheader("📂 Upload PDF")
    uploaded_pdf = st.file_uploader("Upload your PDF file", type=["pdf"])
    st.markdown("---")

if uploaded_pdf:
    # Step 1: Read PDF
    pdf_reader = PdfReader(uploaded_pdf)
    text = ""
    for page in pdf_reader.pages:
        if page.extract_text():
            text += page.extract_text()

    # Step 2: Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(text)

    # Step 3: Create Hugging Face Embeddings & FAISS Vector DB
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)

    # Step 4: Conversational Memory
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    def custom_llm(prompt):
        """Generate answer using Hugging Face pipeline."""
        response = hf_pipeline(prompt, max_new_tokens=256, do_sample=True, temperature=0.3)
        return response[0]['generated_text']

    def ask_question(question):
        """Retrieve context and generate answer."""
        docs = vector_store.similarity_search(question, k=3)
        context = "\n\n".join([doc.page_content for doc in docs])
        prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        answer = custom_llm(prompt)
        return answer

    # Chat Interface
    st.subheader("💬 Chat with your PDF")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    user_question = st.text_input("Ask a question about your PDF:")
    if user_question:
        answer = ask_question(user_question)
        st.session_state.chat_history.append(("You", user_question))
        st.session_state.chat_history.append(("Bot", answer))

    # Display Chat History
    for speaker, message in st.session_state.chat_history:
        st.markdown(f"**{speaker}:** {message}")

else:
    st.warning("Please upload a PDF to start chatting.")
