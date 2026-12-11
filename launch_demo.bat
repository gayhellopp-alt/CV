@echo off
cd /d D:\CV2
echo ========================================================================
echo  SINet-V2 -> Joint Soft-Mask SAM + Adaptive Fallback Interactive Demo
echo  Opening local UI at http://127.0.0.1:7860 ...
echo ========================================================================
start "" http://127.0.0.1:7860
C:\Users\Lenovo\.conda\envs\pytorch\python.exe -u D:\CV2\app_gradio_demo.py --host 127.0.0.1 --port 7860
pause
