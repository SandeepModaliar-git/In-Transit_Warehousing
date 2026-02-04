import sqlite3
from typing import Dict
from mcp.server.fastmcp import FastMCP
from  dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import os

load_dotenv(override=True)

llm = ChatOpenAI(
    model="openai/gpt-4o-mini",
    openai_api_key=os.environ.get("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1"
)

mock_db: Dict[str, Dict] = {}

def load_shipment_data():
    global mock_db
    conn = sqlite3.connect("shipment_tracking_db.db")
    conn.row_factory = sqlite3.Row

    rows = conn.execute("SELECT * FROM shipment_tracking").fetchall()
    mock_db["shipments"] = {
        row["shipment_id"]: dict(row) for row in rows
    }

    rows = conn.execute("SELECT * FROM inventory_tracking").fetchall()
    mock_db["inventory"] = {
        row["inventory_id"]: dict(row) for row in rows
    }

    conn.close()

load_shipment_data()

mcp = FastMCP(
    name="SupplyChain Visibility MCP"
)

@mcp.tool()
def get_shipment_tracking(shipment_id: str) -> dict:
    """
    Get real-time shipment tracking information.
    """
    shipment = mock_db["shipments"].get(shipment_id)
    if not shipment:
        return {"error": "Shipment not found"}
    return shipment


@mcp.tool()
def get_inventory_status(sku: str) -> dict:
    """
    Get inventory levels and safety stock for a SKU.
    """
    inventory = mock_db["inventory"].get(sku)
    if not inventory:
        return {"error": "SKU not found"}
    return inventory


@mcp.tool()
def request_reroute(shipment_id: str, new_mode: str) -> dict:
    """
    Request a shipment reroute via a new transportation mode.
    """
    if not shipment_id or not new_mode:
        return {
            "error": "shipment_id and new_mode are required"
        }

    return {
        "message": f"Reroute for {shipment_id} via {new_mode} initiated.",
        "status": "pending_approval"
    }


if __name__ == "__main__":
    mcp.run()
