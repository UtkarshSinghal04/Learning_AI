import streamlit as st
import os
import requests
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage
from dotenv import load_dotenv

load_dotenv()

# Set your API Key here
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="Gen-AI Chatbot", page_icon="🤖")
st.title("🤖 General Purpose AI Agent")

@tool
def get_weather(city:str) -> str:
    """ This function takes lat , lon of a location and then call the api and fetch the current weather"""
    url = f"http://api.weatherapi.com/v1/current.json?key=8f6ac011b01049af82c63217251912&q={city}"
    response = requests.get(url)
    return response.json()

search_tool = DuckDuckGoSearchRun()
tools = [get_weather, search_tool]

def get_agent():
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.4
    )
    
    prompt = SystemMessage(
        content=[
            {
                "type": "text", 
                "text": "You are a general-purpose AI assistant. Reason step-by-step to answer any user query. Use tools only if necessary."
            },
            {
                "type": "text", 
                "text": "Provide a plain text final response. Do not include internal reasoning or tool traces.", 
                "cache_control": {"type": "ephemeral"}
            }
        ]
    )
    return create_agent(llm, tools=tools, system_prompt=prompt)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if user_input := st.chat_input("How can I help you today?"):
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.chat_message("user").write(user_input)

    with st.chat_message("assistant"):
        agent = get_agent()
        response = agent.invoke({'messages': st.session_state.messages})
        final_answer = response["messages"][-1].content
        
        st.write(final_answer)
        st.session_state.messages.append({"role": "assistant", "content": final_answer})