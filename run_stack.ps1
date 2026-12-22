$env:PYTHONPATH = "src"
Write-Host "Starting FastAPI SSE Server on http://127.0.0.1:8003 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$PWD'; `$env:PYTHONPATH='src'; uv run uvicorn wallet_dispute_resolution.api:app --port 8003"
Start-Sleep -Seconds 2
Write-Host "Starting Streamlit Command Center on http://localhost:8503 ..." -ForegroundColor Green
uv run streamlit run src/wallet_dispute_resolution/ui.py --server.port 8503
