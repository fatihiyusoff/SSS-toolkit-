@echo off
rem Double-click to open the Side Scan Sonar Toolkit window.
cd /d "%~dp0"
python -m sidescan gui
if errorlevel 1 (
  echo.
  echo The window could not start. Install the requirements once with:
  echo     pip install numpy scipy pillow matplotlib tifffile
  pause
)
