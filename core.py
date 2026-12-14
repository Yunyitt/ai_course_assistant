"""
core.py —— Ollama 调用模块（核心引擎层）

设计原则：
1. 只负责与本地 Ollama 服务通信，不包含任何 Streamlit 界面代码；
2. 使用 ollama.chat 接口，通过 messages 列表传递多轮上下文（不拼接 prompt 字符串）；
3. 以 stream=True 流式返回文本片段，由界面层逐块渲染；
4. 把底层网络/SDK 异常统一转换为可直接展示的中文提示（OllamaServiceError）。
"""

import ollama


class OllamaServiceError(Exception):
    """Ollama 服务未启动、模型缺失或请求失败时抛出，message 为中文排查建议。"""


def _friendly_message(error: Exception) -> str:
    """把 SDK / 网络层异常翻译为面向初学者的中文提示。

    Args:
        error: 捕获到的原始异常对象。

    Returns:
        str: 可直接展示给用户的中文说明与排查步骤。
    """
    text = f"{type(error).__name__}: {error}"
    low = text.lower()
    if any(key in low for key in ("connecterror", "connection", "refused", "10061", "11434")):
        return (
            "无法连接到本地 Ollama 服务。请先在另一个终端执行 `ollama serve` 并保持窗口开启，"
            "确认服务监听 11434 端口后再试。"
        )
    if ("not found" in low) or (("model" in low) and ("pull" in low)):
        return (
            "指定的模型在本地不存在。请先执行 `ollama pull <模型名>` 下载，"
            "或用 `ollama list` 查看已安装的模型名（注意大小写与冒号）。"
        )
    if ("timeout" in low) or ("timed out" in low):
        return "模型响应时间过长，请稍后重试；推理型模型（如 deepseek-r1:7b）本身生成较慢。"
    if ("response" in low) and ("error" in low):
        return f"模型返回错误：{text}。请检查模型名称是否与 `ollama list` 完全一致。"
    return f"调用本地模型时出错：{text}。请检查 Ollama 服务状态与模型名称后重试。"


def check_service() -> bool:
    """探测本地 Ollama 服务是否可用（不抛异常）。

    Returns:
        bool: 服务可访问返回 True，否则返回 False。
    """
    try:
        ollama.list()
        return True
    except Exception:
        return False


def _extract_chunk_content(chunk) -> str:
    """从流式响应块中提取文本，兼容 dict 与对象两种 SDK 返回形式。

    Args:
        chunk: ollama.chat(stream=True) 迭代出的单个响应块。

    Returns:
        str: 该块的文本片段，无内容时返回空字符串。
    """
    if isinstance(chunk, dict):
        message = chunk.get("message") or {}
        if isinstance(message, dict):
            return message.get("content", "") or ""
        return getattr(message, "content", "") or ""
    message = getattr(chunk, "message", None)
    return getattr(message, "content", "") or ""


def chat_stream(messages, model, temperature=0.3):
    """以流式方式调用 ollama.chat 生成回答。

    Args:
        messages (list[dict]): 对话消息列表，每项形如
            {"role": "system" | "user" | "assistant", "content": "文本"}；
            system 消息由界面层置于列表开头，用于约束回答风格。
        model (str): 模型名称，必须是 `ollama list` 中已存在的模型。
        temperature (float): 采样温度，0 更稳定、1 更随机，默认 0.3。

    Yields:
        str: 模型逐步生成的文本片段。

    Raises:
        OllamaServiceError: 服务未启动、模型缺失或生成过程出错，携带中文提示。

    说明:
        本函数是生成器，请求在首次迭代时才真正发出；界面层需用
        `for piece in chat_stream(...)` 包裹 try/except 捕获异常。
    """
    try:
        # stream=True 返回可迭代对象，而非一次性完整结果
        stream = ollama.chat(
            model=model,
            messages=messages,
            stream=True,
            options={"temperature": temperature},
        )
    except Exception as exc:
        raise OllamaServiceError(_friendly_message(exc)) from exc

    try:
        for chunk in stream:
            piece = _extract_chunk_content(chunk)
            if piece:
                yield piece
    except OllamaServiceError:
        raise
    except Exception as exc:
        raise OllamaServiceError(_friendly_message(exc)) from exc
