from flask import Flask, jsonify, request, abort
import sqlite3

mock_db = {}

def load_shipment_data():
    global mock_db
    conn = sqlite3.connect("shipment_tracking_db.db")
    conn.row_factory = sqlite3.Row

    rows = conn.execute("SELECT * FROM shipment_tracking").fetchall()
    mock_db["shipments"] = {row["shipment_id"]: dict(row) for row in rows}

    rows = conn.execute("SELECT * FROM inventory_tracking").fetchall()
    mock_db["inventory"] = {row["inventory_id"]: dict(row) for row in rows}
    conn.close()

def create_app():
    app = Flask(__name__)
    with app.app_context():
        load_shipment_data()
    return app

app = create_app()

# Simulated Database
# mock_db = {
#     "shipments": {
#         "SHIP-12345": {"location": "Atlantic Ocean", "eta": "2026-02-15", "status": "on_time"},
#         "SHIP-99999": {"location": "Red Sea", "eta": "2026-02-20", "status": "diverted"}
#     },
#     "inventory": {
#         "LAPTOP-PRO-01": {"warehouse_qty": 5, "safety_stock": 50},
#         "LAPTOP-PRO-02": {"warehouse_qty": 500, "safety_stock": 50}
#     }
# }

@app.route("/visibility/<shipment_id>", methods=["GET"])
def get_tracking(shipment_id):
    shipment = mock_db["shipments"].get(shipment_id)
    if not shipment:
        abort(404, description="Shipment not found")
    return jsonify(shipment)

@app.route("/erp/inventory/<sku>", methods=["GET"])
def get_inventory(sku):
    inventory = mock_db["inventory"].get(sku)
    if not inventory:
        return jsonify({"error": "SKU not found"}), 404
    return jsonify(inventory)

@app.route("/tms/reroute", methods=["POST"])
def request_reroute():
    shipment_id = request.args.get("shipment_id")
    new_mode = request.args.get("new_mode")

    if not shipment_id or not new_mode:
        return jsonify({"error": "shipment_id and new_mode are required"}), 400

    return jsonify({
        "message": f"Reroute for {shipment_id} via {new_mode} initiated.",
        "status": "pending_approval"
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
