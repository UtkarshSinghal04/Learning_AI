import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage
from langchain.agents import create_agent
from langchain_core.tools import tool
import requests
import os
from dotenv import load_dotenv


load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
MY_SECRET_KEY = os.getenv("MY_SECRET_KEY")

SERVERS = {
    #local server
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

    #remote server
    "expense": {
        "transport": "streamable_http",
        "url": "https://expenses-tracker-server.fastmcp.app/mcp",
        "headers": {
            "Authorization": f"Bearer {MY_SECRET_KEY}" 
        }
    }
}

async def main():
    # Initialize the client inside the async loop
    client = MultiServerMCPClient(SERVERS)
    mcp_tools = await client.get_tools()

    for tool in mcp_tools:
        print(f"tool -> {tool.name}\n")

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

    # Create your agent
    agent = create_agent(llm, tools=mcp_tools, system_prompt=prompt)
    answer = await agent.ainvoke({'messages': [{"role": "user", "content": "Use my expense tracker and get summary for jan 2026"}]})
    final_answer = answer["messages"][-1].content
    print(f"answer from mcp client is : {final_answer}")

if __name__ == "__main__":
    asyncio.run(main())
