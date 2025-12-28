import asyncio
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage
from langchain.agents import create_agent


load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

SERVERS = {
    "check luck server": {
        "transport": "stdio",
        "command": "C:\\Users\\Utkarsh Singhal\\AppData\\Local\\Programs\\Python\\Python311\\Scripts\\uv.exe",
        "args": [
            "run",
            "--with",
            "fastmcp",
            "fastmcp",
            "run",
            "C:\\Users\\Utkarsh Singhal\\Desktop\\MCP server\\check-luck demo server\\main.py",
        ],
        "env": {},
    },
    "expense": {
        "transport": "streamable_http",
        "url": "https://expenses-tracker-server.fastmcp.app/mcp",
        "headers": {
            "Authorization": "Bearer abcd1234",
        },
    },
}

async def get_agent_response(user_query: str) -> str:
    client = MultiServerMCPClient(SERVERS)
    mcp_tools = await client.get_tools()

    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.4)

    prompt = SystemMessage(
        content=[
            {
                "type": "text",
                "text": (
                    "You are an AI assistant that reasons step by step to answer user queries. "
                    "You have access to external tools. "
                    "For a given user query, decide whether a tool is required. "
                    "If needed, select the appropriate tool, execute it, observe the result, "
                    "and use that observation to refine your reasoning. "
                    "Repeat this process until you reach the final answer."
                ),
            },
            {
                "type": "text",
                "text": (
                    "When you are confident in the result, respond directly to the user. "
                    "The final response must be plain text only. "
                    "Do not include markdown, LaTeX, tool traces, or internal reasoning."
                ),
                "cache_control": {"type": "ephemeral"},
            },
        ]
    )

    agent = create_agent(llm, tools=mcp_tools, system_prompt=prompt)

    answer = await agent.ainvoke(
        {"messages": [{"role": "user", "content": user_query}]}
    )
    final_answer = answer["messages"][-1].content
    return final_answer


def run_async(coro):
    """Small helper to bridge async -> sync for Streamlit."""
    return asyncio.run(coro)


def main():
    st.set_page_config(page_title="MCP Agent", page_icon="🤖")
    st.title("🤖 MCP Agent Assistant")
    st.caption("MCP client with MCP servers")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Show history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("How can I help you today :)"):
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Assistant response
        with st.chat_message("assistant"):
            with st.spinner("Talking to MCP servers..."):
                try:
                    final_answer = run_async(
                        get_agent_response(prompt, st.session_state.messages)
                    )
                    st.markdown(final_answer)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": final_answer}
                    )
                except Exception as e:
                    st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()
