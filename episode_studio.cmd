@echo off
cd /d "%~dp0"
python episode_studio.py %*
if errorlevel 1 pause
