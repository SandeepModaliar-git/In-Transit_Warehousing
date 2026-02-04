#!/usr/bin/env python
# coding: utf-8

# In[1]:


import requests
from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode
from IPython.display import Image, display
from typing import Annotated, TypedDict, List
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import os
import json
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv
from mcp_server import get_shipment_tracking, get_inventory_status, request_reroute
from pydantic import BaseModel, Field
from datetime import datetime, timezone
from langchain.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage


# In[2]:


load_dotenv(override=True)
tools = [get_shipment_tracking, get_inventory_status, request_reroute]

llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    openai_api_key=os.environ.get("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1"
).bind_tools(tools)


# In[3]:


def initialize_memory(db_path: str, recreate: bool):
    print(recreate)
    print(db_path)
    if recreate == "Yes" and os.path.exists(db_path):
        print(f"--- 🗑️ Dropping existing memory at {db_path} ---")
        # Option A: Delete the whole file (Cleanest)
        os.remove(db_path)

    # Establish connection
    conn = sqlite3.connect(db_path, check_same_thread=False)

    # Initialize LangGraph memory
    memory = SqliteSaver(conn)
    return memory, conn

# Usage
memory, conn = initialize_memory(os.environ.get("DB_PATH"), os.environ.get("RECREATE_DB"))


# In[4]:


class AgentState(TypedDict):
    shipment_id: str
    inventory_id: str
    status: str
    stock_in_hand: int
    safety_stock: int
    decision: str  # The Orchestrator's choice
    messages: Annotated[list, add_messages]
    reroute_mode : str


# In[5]:


def get_last_active_agent(state: AgentState):
    """Accurately routes tool results back to the calling agent"""
    # Get the last AI message that requested a tool
    last_ai_msg = [m for m in state["messages"] if isinstance(m, AIMessage)][-1]

    # Extract the tool name from the metadata instead of content
    tool_name = last_ai_msg.tool_calls[0]["name"]

    if tool_name == "get_shipment_tracking":
        return "sensing"
    elif tool_name == "get_inventory_status":
        return "thinking"
    else:
        return "executor"


# In[6]:


def sensing_agent(state: AgentState):
    """AGENT 1: The Perceiver - Pulls real-time data correctly"""

    system_prompt = (
        f"You are a Logistics Sensing Agent. To provide the status for {state['shipment_id']}, "
        "you MUST call the 'get_shipment_tracking' tool."
    )

    if not state["messages"] or len(state["messages"]) <= 1:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Track shipment {state['shipment_id']}")
        ]
    else:
        messages = state["messages"]

    if messages and isinstance(messages[-1], ToolMessage):
        # Parse the dictionary returned by get_shipment_tracking
        tool_result = json.loads(messages[-1].content)

        # Assign location and eta to the state
        # These will now be available globally in the graph
        return {
            "status": tool_result.get("status"),
            "eta": tool_result.get("eta"),
            "location": tool_result.get("location"),
            "messages": messages,
            "reroute_mode": tool_result.get("reroute_mode_if_any_disruption")
        }
    response = llm.invoke(messages)

    return {
        "messages": [response]
    }


# In[7]:


def thinking_agent(state: AgentState):
    """AGENT 2: The Analyst - Evaluates risks using mandatory inventory_id"""

    # 1. Grab the mandatory ID from the state
    inv_id = state.get("inventory_id")

    # 2. Define the instruction for this specific inventory check
    instruction = (
        f"You are a Logistics Thinking Agent. Based on the shipment tracking data provided, "
        f"you MUST now check the inventory status for item: {inv_id}. "
        "Use the 'get_inventory_status' tool to proceed."
    )

    # 3. Clean and maintain history sequence
    # We remove old system messages to prevent the 400 error while keeping the ReAct chain
    messages = state["messages"]
    if get_last_active_agent(state)=='thinking':
        # Parse the dictionary returned by get_shipment_tracking
        tool_result = json.loads(messages[-1].content)

        # Assign location and eta to the state
        # These will now be available globally in the graph
        return {
            "stock_in_hand": tool_result["warehouse_qty"],
            "safety_stock": tool_result["safety_stock"],
            "messages": messages
        }

    clean_messages = [m for m in messages if not isinstance(m, SystemMessage)]

    # Prepend the new analyst instruction at index 0
    final_messages = [SystemMessage(content=instruction)] + clean_messages

    response = llm.invoke(final_messages)

    return {
        "messages": [response]
    }


# In[8]:


def orchestrator_agent(state: AgentState):
    """AGENT 3: The Manager - Uses LLM to decide the next move"""
    prompt = f"""
    Analyze the following Supply Chain data:
    - Shipment Status: {state['status']}
    - Stock in hand: {state['stock_in_hand']}
    - Safety stock: {state['safety_stock']}

    If the `shipment status` is 'diverted' or 'delayed' AND `stock in hand` is below `safety stock`, return 'REROUTE'.
    Otherwise, return 'MONITOR'.
    Response must be a single word.
    """
    response = llm.invoke(prompt).content.strip().upper()

    decision = "reroute" if "REROUTE" in response else "monitor"
    return {
        "decision": decision,
        "messages": [f"⚖️ Orchestrator: Shipment ID {state['shipment_id']} : Decision made to {decision.upper()}."]
    }


# In[9]:


def executing_agent(state: AgentState):
    """AGENT 4: The Executor - Performs the actual TMS update via tools"""

    # 1. Capture mandatory parameters from state
    s_id = state.get("shipment_id")
    mode = state.get("reroute_mode") # Ensure this key exists in AgentState!

    system_prompt = (
        f"You are a logistics execution system. "
        f"MANDATORY TASK: Call the 'request_reroute' tool. "
        f"ARGUMENT 1 (shipment_id): '{s_id}' "
        f"ARGUMENT 2 (reroute_mode): '{mode}' "
        "Do not provide a text summary until the tool result is returned."
    )

    # 2. Construct the message list correctly
    # Prepend the system message to ensure the agent knows its specific role
    messages = [SystemMessage(content=system_prompt)] + state["messages"]

    # 3. Invoke the LLM
    # This will trigger a tool_call for 'request_reroute' based on the history
    response = llm.invoke(messages)

    # 4. Return the AIMessage object
    return {
        "messages": [response]
    }


# In[10]:


tool_node = ToolNode(tools)

def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "continue"


# In[11]:


workflow = StateGraph(AgentState)

workflow.add_node("sensing", sensing_agent)
workflow.add_node("thinking", thinking_agent)
workflow.add_node("orchestrator", orchestrator_agent)
workflow.add_node("executor", executing_agent)
workflow.add_node("tools", tool_node)

workflow.set_entry_point("sensing")
workflow.add_conditional_edges(
    "sensing",
    should_continue,
    {
        "tools": "tools",
        "continue": "thinking"
    }
)

workflow.add_conditional_edges(
    "thinking",
    should_continue,
    {
        "tools": "tools",
        "continue": "orchestrator"
    }
)

workflow.add_conditional_edges(
    "executor",
    should_continue,
    {
        "tools": "tools",
        "continue": END
    }
)

# Dynamic Routing
workflow.add_conditional_edges(
    "orchestrator",
    lambda x: x["decision"],
    {
        "reroute": "executor",
        "monitor": END
    }
)

workflow.add_conditional_edges("tools", get_last_active_agent, {"sensing": "sensing", "thinking": "thinking", "executor": "executor"})
workflow.add_edge("executor", END)


# --- 5. PERSISTENCE & EXECUTION ---

# Initialize SQLite Memory
conn = sqlite3.connect("supply_chain_v1.db", check_same_thread=False)
memory = SqliteSaver(conn)

app = workflow.compile(checkpointer=memory)


# In[12]:


shipment_tracking_examples = [
    {"input": "What is the current status of the shipment SHIP-12345 and the inventory LAPTOP-PRO-02", "output": '{"shipment_id": "SHIP-12345", "inventory_id": "LAPTOP-PRO-02"}'},
    {"input": "Can I have the current status of the shipment SHIP-99999 and the inventory LAPTOP-PRO-01", "output": '{"shipment_id": "SHIP-99999", "inventory_id": "LAPTOP-PRO-01"}'},
]

shipment_tracking_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

few_shot_prompt = FewShotChatMessagePromptTemplate(
    examples=shipment_tracking_examples,
    example_prompt=shipment_tracking_prompt,
)

# Combine with a system prompt and the user's input prompt
# Add format instructions to your prompt
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a logistics data extractor. {format_instructions}"),
    few_shot_prompt,
    ("human", "{input}"),
])



# In[13]:


class ShipmentExtraction(BaseModel):
    shipment_id: str = Field(description="The ID of the shipment, e.g., SHIP-12345")
    inventory_id: str = Field(description="The SKU or ID of the inventory item")

# Initialize the parser with the schema
parser = JsonOutputParser(pydantic_object=ShipmentExtraction)


# In[14]:


display(Image(app.get_graph().draw_mermaid_png()))


# In[15]:


def run_simulation(s_id, i_id):
    simulation_response = []
    config = {"configurable": {"thread_id": s_id}}

    # IMPORTANT: Use a HumanMessage object instead of a string to
    # maintain compatibility with the add_messages reducer.
    initial_input = {
        "shipment_id": s_id,
        "inventory_id": i_id,
        "messages": [HumanMessage(content=f"Analyze shipment {s_id} and inventory {i_id}")]
    }

    print(f"🚀 Launching MAS for {s_id}...")

    # The graph will now run through the Sensing -> Tools -> Sensing loop
    final_state = app.invoke(initial_input, config=config)

    print(f"\n📝 FINAL AUDIT TRAIL: {datetime.now(timezone.utc).strftime('%d/%m/%Y %H:%M:%S')}")
    print("-" * 50)

    for msg in final_state["messages"]:
        # Check if it's a standard message or a tool result
        if hasattr(msg, "content") and msg.content:
            # Prefixing with the sender type for the UI
            sender = "🤖 Agent" if isinstance(msg, AIMessage) else "👤 User"
            if isinstance(msg, ToolMessage):
                sender = "🛠️ Tool Result"

            simulation_response.append(f"{sender}: {msg.content}")
    return  simulation_response


# In[16]:


chain = final_prompt | llm | parser



