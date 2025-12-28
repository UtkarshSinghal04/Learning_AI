import streamlit as st
import os
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# Set your API Key here
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="YouTube RAG Chatbot", page_icon="📺")
st.title("📺 YouTube Video Knowledge Assistant")

# Initialize LLM and Embeddings
@st.cache_resource
def load_resources():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    model = ChatGroq(model="openai/gpt-oss-20b", temperature=0.7)
    return embeddings, model

embeddings, model = load_resources()

# RAG Functions
def get_transcript(url):
    try:
        video_id = url.split("v=")[-1].split("&")[0] if "v=" in url else url.split("/")[-1]
        transcript_list = YouTubeTranscriptApi().fetch(video_id)
        transcript = " ".join(snippet.text for snippet in transcript_list.snippets)
        return transcript
    except Exception as e:
        st.error(f"Error fetching transcript: {e}")
        return None

def process_video(url):
    transcript = get_transcript(url)
    if transcript:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents([transcript])
        vector_store = FAISS.from_documents(chunks, embeddings)
        return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    return None

# Sidebar for Video URL
with st.sidebar:
    st.header("Setup")
    yt_url = st.text_input("Enter YouTube URL:")
    if st.button("Index Video"):
        with st.spinner("Processing video content..."):
            retriever = process_video(yt_url)
            if retriever:
                st.session_state.retriever = retriever
                st.success("Video indexed successfully!")

# Chat Logic
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt_text := st.chat_input("Ask me anything about the video..."):
    if "retriever" not in st.session_state:
        st.warning("Please index a YouTube video first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt_text})
        st.chat_message("user").write(prompt_text)

        # Build Chain
        prompt = ChatPromptTemplate.from_template("""
        You are a helpful assistant.
        Answer precisely only from the context provided.
        If context is insufficient, simply reply with "The data is insufficient to get the information".
        
        Context: {context}
        Question: {question}
        """)
        
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        context = RunnableParallel({
                "context": st.session_state.retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough()
            })
        
        parser = StrOutputParser()

        chain = context|prompt|model|parser

        with st.chat_message("assistant"):
            response = chain.invoke(prompt_text)
            st.write(response)
            st.session_state.messages.append({"role": "assistant", "content": response})