"""
Very small A2A-like adapter: pass step outputs as JSON messages between "agents".
In real systems, this could be a message bus or sockets. Here we keep it in-memory.
"""
import json
from typing import Any, Dict

def make_message(sender: str, receiver: str, payload: Dict[str, Any]) -> str:
    return json.dumps({"from": sender, "to": receiver, "payload": payload})

def parse_message(msg: str) -> Dict[str, Any]:
    return json.loads(msg)
