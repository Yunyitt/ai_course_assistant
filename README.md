# 智能学习助手 ·《人工智能技术概论》课程设计

> 基于 **本地 Ollama 大模型 + Streamlit** 的课程学习助手。面向 AI 基础课场景，支持概念问答、模型对比（CNN vs RNN）、知识框架梳理与名词表生成。**不调用任何云端 API，数据全部留在本机。**

## 功能特性

- **5 个本地模型热切换**：Qwen2.5 1.5B / 7B、Gemma3 4B、DeepSeek Coder 6.7B、DeepSeek R1 7B，切换后立即对下一轮提问生效
- **智能模型推荐**：识别编程问题推荐 `deepseek-coder`，复杂推理推荐 `deepseek-r1`，提供一键切换
- **课程导向 Prompt**：回答按「一句话定义 → 展开解释 → 举例 → 延伸学习建议」四段组织，事实性内容附可查证来源建议
- **本地意图过滤**：与课程无关的问题（写诗、菜谱等）直接拒答，不调用模型、零等待
- **流式输出**：逐字渲染，每条助手消息下方显示本次使用的模型名与响应时间
- **会话管理**：保留最近 20 条消息，一键清空

## 技术架构

```
用户输入
  → 本地意图过滤（无关问题直接拒答，零延迟）
  → 模型智能推荐（仅提示，用户可一键切换）
  → 组装 messages = [system prompt] + 历史对话
  → core.chat_stream() → ollama.chat(stream=True)
  → 逐块流式渲染 → 记录模型名与响应时间 → session_state
```

**三层解耦设计**：
- `core.py`（核心引擎层）：封装 Ollama 流式调用、上下文传递，把底层异常统一翻译为中文排查提示
- `prompts.py`（提示词层）：System Prompt 与固定话术集中管理，便于调整无需改主程序
- `local_assistant.py`（交互层）：Streamlit 界面与业务逻辑

## 快速开始

### 环境要求
- Python 3.10+
- [Ollama](https://ollama.com/) 本地服务

### 一键启动（推荐）
双击 `启动智能学习助手.bat`，自动完成创建虚拟环境 → 安装依赖 → 启动 Ollama → 打开浏览器。

### 手动启动
```bash
ollama serve
ollama pull qwen2.5:1.5b-instruct-q4_K_M
pip install -r requirements.txt
streamlit run local_assistant.py
```
浏览器访问 `http://localhost:8501`。

> 注：`requirements.txt` 中 `streamlit==1.32.2` 在 Python 3.13 下可能缺少预编译 wheel，可改用 Python 3.11，或升级为 `streamlit>=1.40`（代码无需改动）。

## 说明

本项目为课程设计作业，重点在于理解本地大模型部署、Prompt 工程、意图识别与流式交互的完整链路。
