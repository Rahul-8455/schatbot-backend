import asyncio
import websockets
import json

async def test_ws():
    uri = "ws://127.0.0.1:8000/chat/ws"
    try:
        async with websockets.connect(uri) as websocket:
            print("Connected!")
            
            req = {
                "message": "i want to buy a new machines",
                "customer_type": "new",
                "customer_data": {"email": "test@example.com"}
            }
            await websocket.send(json.dumps(req))
            
            while True:
                response = await websocket.recv()
                data = json.loads(response)
                print("Received:", data["type"])
                if data["type"] in ["done", "error"]:
                    print("Final data:", data)
                    break
                    
            print("\n--- Next message ---\n")
            req2 = {
                "message": "show me all new machines",
                "customer_type": "new",
                "customer_data": {"email": "test@example.com"}
            }
            await websocket.send(json.dumps(req2))
            
            while True:
                response = await websocket.recv()
                data = json.loads(response)
                print("Received:", data["type"])
                if data["type"] in ["done", "error"]:
                    print("Final data:", data)
                    break

    except Exception as e:
        print(f"Error: {e}")

asyncio.run(test_ws())
