@echo off
cd /d "%~dp0"
start /min "" python -m http.server 8001
timeout /t 2 >nul
start "" http://localhost:8001/brujula-uma.html.html
