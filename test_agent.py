from agent_v3 import chain, app, parser, run_simulation


response = chain.invoke({
    "input": "What is the status of shipment SHIP-99999 and inventory LAPTOP-PRO-03?",
    "format_instructions": parser.get_format_instructions()
})


simulation_response = run_simulation(response["shipment_id"], response["inventory_id"])
