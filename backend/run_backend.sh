#!/bin/bash
cd /Users/kms/Documents/claude/stock-tracker/backend
source .venv/bin/activate
exec python -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --log-level warning
