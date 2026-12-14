@echo off
chcp 65001 >nul
title AI技术概论智能学习助手 - 启动器
cd /d "%~dp0"

echo.
echo  ==================================================
echo   AI技术概论智能学习助手 - 一键启动
echo  ==================================================
echo.

REM ===== 步骤1：检查 Python =====
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Python。
    echo        请先安装 Python 3.10+，安装时勾选 "Add Python to PATH"。
    echo.
    pause
    exit /b 1
)

REM ===== 步骤2：准备虚拟环境和依赖（首次运行自动安装） =====
if not exist ".venv\Scripts\python.exe" (
    echo [1/4] 首次运行，正在创建虚拟环境 .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [错误] 虚拟环境创建失败。
        pause
        exit /b 1
    )
)

.venv\Scripts\python.exe -c "import streamlit, ollama" >nul 2>&1
if errorlevel 1 (
    echo [2/4] 正在安装依赖，首次运行可能需要几分钟，请耐心等待 ...
    .venv\Scripts\python.exe -m pip install --upgrade pip >nul 2>&1
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [提示] 固定版本安装失败（可能是 Python 3.13 与 streamlit 1.32.2 不兼容），
        echo        正在尝试安装兼容版本 ...
        .venv\Scripts\python.exe -m pip install streamlit ollama
        if errorlevel 1 (
            echo [错误] 依赖安装失败，请检查网络连接，或阅读 README.md 的兼容性说明。
            pause
            exit /b 1
        )
    )
) else (
    echo [2/4] 依赖已就绪
)

REM ===== 步骤3：检查并启动 Ollama 服务 =====
echo [3/4] 检查 Ollama 服务 ...
curl -s --max-time 3 http://127.0.0.1:11434/api/tags >nul 2>&1
if errorlevel 1 (
    echo        Ollama 未运行，正在启动服务窗口 ...
    start "Ollama Server - Do Not Close" ollama serve
    timeout /t 5 /nobreak >nul
) else (
    echo        Ollama 服务已运行
)

REM ===== 步骤4：启动 Streamlit 界面 =====
echo [4/4] 正在启动界面，浏览器将自动打开 ...
echo.
echo  --------------------------------------------------
echo   浏览器地址：http://localhost:8501
echo   停止服务：关闭本窗口 或 按 Ctrl+C
echo   请勿关闭 Ollama 服务窗口
echo  --------------------------------------------------
echo.
.venv\Scripts\python.exe -m streamlit run local_assistant.py

echo.
echo 服务已停止。
pause
