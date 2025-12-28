from fastapi import FastAPI
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langserve import add_routes
import uvicorn
import os
from langchain_community.llms import Ollama
from dotenv import load_dotenv

load_dotenv()

# Set Groq API key
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

app = FastAPI(
    title="Langchain Server",
    version="1.0",
    description="A simple API server"
)

# Using Groq model
model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7
)

prompt1 = ChatPromptTemplate.from_template(
    "Write an essay on {topic} in 100 words"
)

add_routes(
    app,
    prompt1 | model,
    path="/essay"
)

# Using local LLaMA via Ollama
llm = Ollama(model="llama3.2")

prompt2 = ChatPromptTemplate.from_template(
    "Write a rhyming poem on {topic} for a 5 year old kid in 100 lines"
)

add_routes(
    app,
    prompt2 | llm,
    path="/poem"
)

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)
