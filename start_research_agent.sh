#!/bin/bash
# Start the complete Farzulla Research Agent system

echo "🔬 Starting Farzulla Research Agent System"
echo "=========================================="

# Change to project directory
cd ~/agentic-llm

# Check if Docker services are running
echo ""
echo "Checking Docker services..."
docker compose ps

# Start memory daemon in background
echo ""
echo "Starting memory daemon..."
nohup venv/bin/python memory_daemon.py > memory_daemon.log 2>&1 &
DAEMON_PID=$!
echo "Memory daemon started (PID: $DAEMON_PID)"

# Give it a moment to initialize
sleep 2

echo ""
echo "=========================================="
echo "✓ All systems ready!"
echo ""
echo "Services:"
echo "  - Perplexica:  http://localhost:3000"
echo "  - SearXNG:     http://localhost:8081"
echo "  - Qdrant:      http://localhost:6333"
echo "  - TEI:         http://localhost:8082"
echo "  - Memory:      Running (PID $DAEMON_PID)"
echo ""
echo "Starting Farzulla Agent..."
echo "=========================================="
echo ""

# Start the agent (foreground)
venv/bin/python farzulla_agent.py

# Cleanup on exit
echo ""
echo "Shutting down memory daemon..."
kill $DAEMON_PID 2>/dev/null
echo "Goodbye!"
