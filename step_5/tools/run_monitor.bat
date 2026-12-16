@echo off
rem Read-only Pi run monitor. Opens http://localhost:8090 . Pass extra options, e.g. --host 10.10.60.132
cd /d "%~dp0"
start "" http://localhost:8090
python run_monitor.py %*
