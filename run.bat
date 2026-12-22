@echo off
title RomanUrduLens — Local Flask Server
echo.
echo ========================================================
echo   RomanUrduLens — Starting local server on port 5000
echo   Open: http://127.0.0.1:5000
echo   Press Ctrl+C to stop.
echo ========================================================
echo.
start "" "http://127.0.0.1:5000"
python app.py
pause
