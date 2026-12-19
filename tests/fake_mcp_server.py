"""A minimal MCP server, to test revo's client against the real protocol."""
import json, sys

TOOLS = [{"name": "add",
          "description": "Add two numbers.",
          "inputSchema": {"type": "object",
                          "properties": {"a": {"type": "number"},
                                         "b": {"type": "number"}},
                          "required": ["a", "b"]}},
         {"name": "boom", "description": "Always fails.",
          "inputSchema": {"type": "object", "properties": {}}}]

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n"); sys.stdout.flush()

# a stray log line on stdout, which a real server sometimes emits
sys.stdout.write("starting up\n"); sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    m, rid = msg.get("method"), msg.get("id")
    if m == "initialize":
        send({"jsonrpc": "2.0", "id": rid,
              "result": {"protocolVersion": "2024-11-05", "capabilities": {},
                         "serverInfo": {"name": "fake", "version": "1"}}})
    elif m == "tools/list":
        send({"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOLS}})
    elif m == "tools/call":
        p = msg.get("params") or {}
        name, a = p.get("name"), p.get("arguments") or {}
        if name == "add":
            send({"jsonrpc": "2.0", "id": rid, "result": {"content": [
                {"type": "text", "text": str(a.get("a", 0) + a.get("b", 0))}]}})
        else:
            send({"jsonrpc": "2.0", "id": rid, "result": {
                "content": [{"type": "text", "text": "it broke"}],
                "isError": True}})
    elif rid is not None:
        send({"jsonrpc": "2.0", "id": rid,
              "error": {"code": -32601, "message": f"no method {m}"}})
