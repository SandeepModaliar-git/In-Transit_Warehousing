from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
from langchain.messages import SystemMessage, HumanMessage, ToolMessage
from mcp_server import get_shipment_tracking, get_inventory_status, request_reroute
import json


load_dotenv(override=True)

llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    openai_api_key=os.environ.get("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1"
)


tools = [get_shipment_tracking, get_inventory_status, request_reroute]
agent = create_agent(llm,
                     tools=tools,
                     system_prompt=SystemMessage("You are a Supply Chain Agent and you need to answer the questions asked based on the tools provided to you."),
                     )


# Ask agent to call the correct tool
response = agent.invoke({"messages" : [HumanMessage("Get the tracking info for shipment SHIP-12345")]})
# Get all messages
messages = response["messages"]

# Filter out tool messages
tool_messages = [m for m in messages if isinstance(m, ToolMessage)]

# Check if any tool message exists
if tool_messages:
    # Retrieve the first one (or loop over all)
    tool_msg = tool_messages[0]
    print("Tool called:", tool_msg.name)
    print("Tool output:", tool_msg.content)
else:
    print("No ToolMessage in response")
