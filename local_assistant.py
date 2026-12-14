"""
local_assistant.py —— 《人工智能技术概论》智能学习助手（Streamlit 主程序）

三层架构对应关系：
- 对话交互层：本文件（侧边栏会话列表、聊天区、输入框、推荐横幅、样式）；
- 核心引擎层：core.py（ollama.chat 流式调用与异常处理）；
- 提示词层：prompts.py（系统提示、拒答话术、准确性提示）。

运行命令：streamlit run local_assistant.py
"""

import time

import streamlit as st

from core import OllamaServiceError, chat_stream, check_service
from prompts import ACCURACY_TIP, OFF_TOPIC_REPLY, SYSTEM_PROMPT


# ---------- 模型清单：严格按 ollama list 硬编码，不假设不存在的模型 ----------
# 每项为 (真实模型名, 下拉框显示文本)
MODELS = [
    ("qwen2.5:1.5b-instruct-q4_K_M", "qwen2.5:1.5b（轻量快速·默认）"),
    ("gemma3:4b", "gemma3:4b（均衡通用）"),
    ("deepseek-coder:6.7b-instruct-q4_K_M", "deepseek-coder:6.7b（代码问题推荐）"),
    ("qwen2.5:7b-instruct-q4_K_M", "qwen2.5:7b（质量最高）"),
    ("deepseek-r1:7b", "deepseek-r1:7b（深度推理·较慢）"),
]
DEFAULT_MODEL = MODELS[0][0]
LABEL_BY_ID = dict(MODELS)

# ---------- 关键词表：用于本地意图过滤与模型推荐 ----------
CODE_KEYWORDS = (
    "代码", "编程", "程序", "python", "java", "c++", "javascript", "sql",
    "html", "css", "函数", "报错", "bug", "调试", "写代码", "算法实现",
    "脚本", "接口", "循环", "爬虫", "前端", "后端",
)
REASON_KEYWORDS = (
    "为什么", "如何", "比较", "区别", "原理", "分析", "推理", "本质",
    "联系", "优缺点", "怎么理解", "深层次", "深入",
)
OFF_TOPIC_KEYWORDS = (
    "写诗", "作诗", "一首诗", "菜谱", "食谱", "红烧", "炒菜", "做饭", "做菜",
    "旅游攻略", "天气预报", "股票推荐", "减肥", "恋爱", "星座", "歌词",
    "讲笑话", "讲个笑话", "生日贺卡", "婚礼策划",
)
AI_TOPIC_KEYWORDS = (
    "人工智能", "ai", "机器学习", "深度学习", "神经网络", "cnn", "rnn",
    "llm", "大模型", "算法", "数据", "模型", "训练", "推理", "nlp",
    "自然语言处理", "计算机视觉", "强化学习", "transformer", "gpt",
    "智能体", "agent", "课程", "概念", "名词", "知识框架", "对比",
    "学习", "考试", "梯度", "卷积", "注意力",
)

MAX_HISTORY = 20  # 每个会话仅保留最近 20 条消息（约 10 轮问答）

# ---------- 样式：让用户消息头像与气泡靠右（仿常见聊天软件） ----------
CHAT_CSS = """
<style>
/* 用户消息：整行左右翻转，头像移到右侧，内容靠右对齐 */
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    flex-direction: row-reverse;
}
div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) > div[data-testid="stChatMessageContent"] {
    align-items: flex-end;
}
/* 助手消息保持左侧不变 */
</style>
"""


# ---------- 会话管理 ----------

def _new_conv_id() -> str:
    """生成一个会话 ID（时间戳 + 递增计数，避免同一毫秒内重复）。"""
    return f"{int(time.time() * 1000)}"


def make_title(history) -> str:
    """用第一条用户问题生成会话标题（截断到 18 字）。"""
    for item in history:
        if item.get("role") == "user":
            text = " ".join(item.get("content", "").split())
            return text[:18] + ("…" if len(text) > 18 else "")
    return "新对话"


def get_history():
    """返回当前会话的消息列表（引用，原地修改即可生效）。"""
    conv_id = st.session_state["current_conv_id"]
    return st.session_state["conversations"][conv_id]["history"]


def create_conversation(title: str = "新对话", history=None):
    """新建一个会话并设为当前会话。"""
    conv_id = _new_conv_id()
    while conv_id in st.session_state["conversations"]:
        conv_id = str(int(conv_id) + 1)
    st.session_state["conversations"][conv_id] = {
        "title": title,
        "history": history if history is not None else [],
        "created": time.time(),
    }
    st.session_state["current_conv_id"] = conv_id
    st.session_state["last_recommendation"] = None
    st.session_state["switch_notice"] = None
    return conv_id


def init_session_state():
    """初始化会话状态，并兼容旧版本的单会话 history 数据。"""
    defaults = {
        "current_model": DEFAULT_MODEL,
        "auto_recommend": True,
        "accuracy_tip": True,
        "temperature": 0.3,
        "last_recommendation": None,   # {"target", "label", "reason"}
        "switch_notice": None,         # 一键切换后的提示文字
        "conversations": {},           # conv_id -> {"title", "history", "created"}
        "current_conv_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # 迁移旧版单会话 history，避免升级后丢失当前对话
    old_history = st.session_state.get("history")
    if old_history and not st.session_state["conversations"]:
        create_conversation(make_title(old_history), old_history)

    # 没有任何会话时，自动建一个空会话
    if not st.session_state["conversations"]:
        create_conversation()

    # 当前会话 ID 失效时，回退到最近一个会话
    if st.session_state["current_conv_id"] not in st.session_state["conversations"]:
        st.session_state["current_conv_id"] = next(
            iter(st.session_state["conversations"])
        )


@st.cache_data(ttl=15)
def check_service_cached() -> bool:
    """带 15 秒缓存的服务探测，避免每次交互都发一次请求。"""
    return check_service()


def _switch(label: str, value: bool) -> bool:
    """兼容式开关：优先使用 st.toggle，旧版 Streamlit 回退到 st.checkbox。"""
    toggle = getattr(st, "toggle", None)
    if callable(toggle):
        return toggle(label, value=value)
    return st.checkbox(label, value=value)


def check_intent(question: str):
    """本地意图过滤：判断问题是否与 AI 课程相关（不调用模型）。

    Args:
        question: 用户原始输入。

    Returns:
        tuple[bool, str]: (是否相关, 判定类别)，类别为 ai / off_topic / general。
    """
    text = question.lower()
    if any(key in text for key in AI_TOPIC_KEYWORDS):
        return True, "ai"
    if any(key in text for key in OFF_TOPIC_KEYWORDS):
        return False, "off_topic"
    # 文学创作类：出现"诗"字且不含 AI 主题词，视为无关请求
    if "诗" in text:
        return False, "off_topic"
    # 模糊问题交给模型，由 System Prompt 负责引导，避免误杀
    return True, "general"


def recommend_model(question: str, current_model: str):
    """根据问题关键词生成推荐（只提示，不自动切换）。

    Args:
        question: 用户输入。
        current_model: 当前选中的模型 ID。

    Returns:
        dict or None: 含 target / label / reason 的推荐信息；无需推荐时返回 None。
    """
    text = question.lower()
    if any(key in text for key in CODE_KEYWORDS):
        target = "deepseek-coder:6.7b-instruct-q4_K_M"
        if target != current_model:
            return {
                "target": target,
                "label": LABEL_BY_ID[target],
                "reason": "检测到编程问题，建议切换到 deepseek-coder（代码专项模型）",
            }
        return None
    # 推理类：问题较长且含 如何/为什么/比较 等特征词
    if len(question) >= 15 and any(key in text for key in REASON_KEYWORDS):
        target = "deepseek-r1:7b"
        if target != current_model:
            return {
                "target": target,
                "label": LABEL_BY_ID[target],
                "reason": (
                    "检测到复杂推理问题，建议切换到 deepseek-r1:7b（推理型，回答较慢），"
                    "也可选择 qwen2.5:7b（质量最高）"
                ),
            }
    return None


def build_api_messages(history):
    """把界面历史转换成 ollama.chat 需要的 messages 列表。

    Args:
        history: 当前会话的消息列表。

    Returns:
        list[dict]: 首项为 system 提示，其后为用户/助手交替的对话历史。
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for item in history:
        messages.append({"role": item["role"], "content": item["content"]})
    return messages


def trim_history():
    """仅保留当前会话最近 MAX_HISTORY 条消息，防止会话状态无限增长。"""
    history = get_history()
    if len(history) > MAX_HISTORY:
        del history[:-MAX_HISTORY]  # 原地删除旧消息，保持引用有效


def render_sidebar():
    """渲染左侧栏：会话列表 + 控制区（模型、开关、温度、清空）。"""
    with st.sidebar:
        # ---- 会话列表（仿 WorkBuddy 的"最近对话"） ----
        st.header("会话")
        if st.button("新建对话", use_container_width=True, key="new_conv"):
            create_conversation()
            st.rerun()

        conv_ids = sorted(
            st.session_state["conversations"].keys(),
            key=lambda cid: st.session_state["conversations"][cid]["created"],
            reverse=True,
        )
        for cid in conv_ids:
            conv = st.session_state["conversations"][cid]
            active = cid == st.session_state["current_conv_id"]
            cols = st.columns([5, 1])
            with cols[0]:
                label = ("当前 · " if active else "") + conv["title"]
                if st.button(label, use_container_width=True, key=f"open_{cid}"):
                    if not active:
                        st.session_state["current_conv_id"] = cid
                        st.session_state["last_recommendation"] = None
                        st.session_state["switch_notice"] = None
                        st.rerun()
            with cols[1]:
                if st.button("×", use_container_width=True, key=f"del_{cid}"):
                    del st.session_state["conversations"][cid]
                    if st.session_state["current_conv_id"] == cid:
                        remaining = list(st.session_state["conversations"].keys())
                        if remaining:
                            st.session_state["current_conv_id"] = remaining[0]
                        else:
                            create_conversation()
                    st.rerun()

        st.divider()

        # ---- 控制中心 ----
        st.header("控制中心")
        if check_service_cached():
            st.success("Ollama 服务：已连接")
        else:
            st.error("Ollama 服务：未连接，请先运行 ollama serve")

        model_ids = [mid for mid, _ in MODELS]
        current = st.session_state["current_model"]
        index = model_ids.index(current) if current in model_ids else 0
        selected = st.selectbox(
            "选择本地模型",
            model_ids,
            index=index,
            format_func=lambda mid: LABEL_BY_ID.get(mid, mid),
            help="切换后立即对下一句提问生效",
        )
        st.session_state["current_model"] = selected

        st.session_state["auto_recommend"] = _switch(
            "自动推荐模型", st.session_state["auto_recommend"]
        )
        st.session_state["accuracy_tip"] = _switch(
            "准确性提示", st.session_state["accuracy_tip"]
        )
        st.session_state["temperature"] = st.slider(
            "温度（temperature）",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["temperature"]),
            step=0.1,
            help="值越低回答越稳定；课程学习建议保持 0.3",
        )

        if st.button("清空当前对话", use_container_width=True):
            conv_id = st.session_state["current_conv_id"]
            st.session_state["conversations"][conv_id]["history"] = []
            st.session_state["conversations"][conv_id]["title"] = "新对话"
            st.session_state["last_recommendation"] = None
            st.session_state["switch_notice"] = None
            st.success("当前对话已清空")
            st.rerun()

        st.caption("模型清单与 ollama list 一致，请勿手动修改模型名。")


def show_switch_notice():
    """显示一键切换模型后的反馈，并在显示后清除标记。"""
    notice = st.session_state.get("switch_notice")
    if notice:
        st.session_state["switch_notice"] = None
        st.success(notice)


def render_history():
    """渲染当前会话的对话历史；助手消息下方显示所用模型与响应时间。"""
    for msg in get_history():
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                st.caption(
                    f"模型：{msg.get('model', '未知')} ｜ "
                    f"响应时间：{msg.get('elapsed', 0)} 秒"
                )
                if st.session_state["accuracy_tip"] and not msg.get("skipped_tip", False):
                    st.caption(ACCURACY_TIP)


def render_recommendation():
    """渲染智能推荐横幅与一键切换按钮（仅在本轮提问后调用一次）。"""
    rec = st.session_state.get("last_recommendation")
    if not rec or rec["target"] == st.session_state["current_model"]:
        return
    with st.container():
        st.info(rec["reason"])
        if st.button(f"一键切换到 {rec['label']}", key="apply_recommendation"):
            st.session_state["current_model"] = rec["target"]
            st.session_state["last_recommendation"] = None
            st.session_state["switch_notice"] = f"已切换到 {rec['label']}，下一句提问立即生效。"
            st.rerun()


def handle_user_input(text: str):
    """处理一次用户输入：意图过滤 -> 推荐 -> 流式生成 -> 记录元数据。

    Args:
        text: 用户在 chat_input 中提交的问题。
    """
    history = get_history()

    # 0) 立即把本轮用户问题渲染成气泡（靠右显示由 CHAT_CSS 控制）
    with st.chat_message("user"):
        st.markdown(text)

    # 1) 本地意图过滤：明显无关的问题直接拒答，不调用模型
    related, _ = check_intent(text)
    history.append({"role": "user", "content": text})
    conv = st.session_state["conversations"][st.session_state["current_conv_id"]]
    if conv["title"] == "新对话":
        conv["title"] = make_title(history)

    if not related:
        with st.chat_message("assistant"):
            st.markdown(OFF_TOPIC_REPLY)
            st.caption("模型：本地意图过滤（未调用模型） ｜ 响应时间：0 秒")
        history.append({
            "role": "assistant",
            "content": OFF_TOPIC_REPLY,
            "model": "本地意图过滤（未调用模型）",
            "elapsed": 0.0,
            "skipped_tip": True,
        })
        st.session_state["last_recommendation"] = None
        trim_history()
        return

    # 2) 智能推荐：只提示，用户点击按钮后才切换
    if st.session_state["auto_recommend"]:
        st.session_state["last_recommendation"] = recommend_model(
            text, st.session_state["current_model"]
        )
    else:
        st.session_state["last_recommendation"] = None

    # 3) 组装上下文：system 提示 + 当前会话最近历史
    model = st.session_state["current_model"]
    api_messages = build_api_messages(history)
    label = LABEL_BY_ID.get(model, model)

    # 4) 流式生成并实时渲染，同时统计端到端响应时间
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_text = ""
        start = time.perf_counter()
        try:
            for piece in chat_stream(api_messages, model, st.session_state["temperature"]):
                full_text += piece
                placeholder.markdown(full_text + "▌")  # 光标动画，模拟打字效果
            elapsed = round(time.perf_counter() - start, 2)
            placeholder.markdown(full_text)
            st.caption(f"模型：{label} ｜ 响应时间：{elapsed} 秒")
            if st.session_state["accuracy_tip"]:
                st.caption(ACCURACY_TIP)
            status = "success"
        except OllamaServiceError as exc:
            elapsed = round(time.perf_counter() - start, 2)
            placeholder.error(str(exc))
            full_text = f"调用失败：{exc}"
            status = "error"

    # 5) 落库：无论成功失败都记录，便于历史区回放
    history.append({
        "role": "assistant",
        "content": full_text,
        "model": label if status == "success" else f"{label}（调用失败）",
        "elapsed": elapsed,
        "skipped_tip": status != "success",
    })
    trim_history()
    render_recommendation()


def main():
    """程序入口：设置页面 -> 注入样式 -> 初始化状态 -> 渲染界面 -> 处理输入。"""
    st.set_page_config(
        page_title="AI 技术概论 · 智能学习助手",
        page_icon=":books:",
        layout="wide",
    )
    st.markdown(CHAT_CSS, unsafe_allow_html=True)
    init_session_state()
    render_sidebar()

    st.title("人工智能技术概论 · 智能学习助手")
    st.caption(
        "面向课程的概念问答 / 概念对比 / 知识框架梳理 —— 基于本地 Ollama，数据不出本机"
    )
    show_switch_notice()
    render_history()

    user_input = st.chat_input("输入你的 AI 课程问题，例如：CNN 和 RNN 有什么区别？")
    if user_input:
        handle_user_input(user_input)


if __name__ == "__main__":
    main()
