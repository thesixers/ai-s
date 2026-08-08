#!/bin/bash
# Starts uvicorn server then immediately runs the load test in one process

WORKSPACE="/home/genesix/Documents/workspace/ais"
cd "$WORKSPACE"

# Kill any old server
pkill -f "uvicorn main:app" 2>/dev/null
sleep 1

# Start server, redirecting output to log file
venv/bin/uvicorn main:app --port 8000 --log-level warning > /tmp/ais_server.log 2>&1 &
SERVER_PID=$!
echo "[launcher] Server PID: $SERVER_PID"

# Wait for server to be ready
for i in $(seq 1 15); do
    sleep 1
    if curl -s http://127.0.0.1:8000/status > /dev/null 2>&1; then
        echo "[launcher] Server ready after ${i}s"
        break
    fi
    echo "[launcher] Waiting for server... (${i}s)"
done

# Show status
echo ""
echo "=== SERVER STATUS ==="
curl -s http://127.0.0.1:8000/status | python3 -m json.tool
echo ""

# Run the test
echo "=== LOAD TEST ==="
venv/bin/python test_load.py

# Show server logs
echo ""
echo "=== SERVER LOG (last 40 lines) ==="
tail -40 /tmp/ais_server.log

# Cleanup
kill $SERVER_PID 2>/dev/null
echo "[launcher] Done."
