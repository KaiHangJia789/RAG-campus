# app.py
#         streamlit run "app.py"

# ⚠️ 必须在所有导入之前设置，否则 BGE 模型下载会直连 huggingface.co 超时
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import shutil
import tempfile
import base64
import json
import glob
import warnings
import logging
from io import BytesIO
from datetime import datetime
import traceback
import streamlit as st
from rag_engine import process_pdf_to_chroma, load_vector_store, answer_question
import config_data as config

# ---- 抑制无关警告 ----
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
logging.getLogger("filelock").setLevel(logging.WARNING)
# ----

# ============================================================
# 对话历史辅助函数
# ============================================================

def _ensure_chat_dir():
    os.makedirs(config.CHAT_HISTORY_DIR, exist_ok=True)


def _extract_title(messages: list) -> str:
    """取第一条用户消息作为对话标题"""
    for m in messages:
        if m.get("role") == "user":
            content = m.get("content", "")
            return content[:30] + ("…" if len(content) > 30 else "")
    return "空对话"


def save_chat(filepath: str, messages: list):
    """将消息列表保存为 JSON 文件"""
    created = datetime.now().strftime("%Y-%m-%d %H:%M")
    # 保留已有的 created_at
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                old = json.load(f)
            created = old.get("created_at", created)
        except Exception:
            pass
    data = {
        "title": _extract_title(messages),
        "created_at": created,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "messages": messages,
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_chat(filepath: str) -> dict:
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def list_chat_files() -> list:
    """返回按修改时间倒序的聊天文件列表 [(标题, 路径), ...]"""
    _ensure_chat_dir()
    files = glob.glob(os.path.join(config.CHAT_HISTORY_DIR, "*.json"))
    files.sort(key=os.path.getmtime, reverse=True)
    result = []
    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
            title = data.get("title", os.path.basename(fp))
            result.append((title, fp))
        except Exception:
            result.append((os.path.basename(fp), fp))
    return result


def _save_current_chat():
    """保存当前对话（如果非空），用于切换对话前"""
    msgs = st.session_state.get("messages", [])
    cur = st.session_state.get("current_chat_file")
    if not msgs:
        return
    if cur:
        save_chat(cur, msgs)
    else:
        _ensure_chat_dir()
        now = datetime.now().strftime("%Y-%m-%d_%H-%M")
        new_path = os.path.join(config.CHAT_HISTORY_DIR, f"{now}.json")
        save_chat(new_path, msgs)

# ============================================================

# 页面配置
st.set_page_config(page_title="校园手册问答助手", layout="wide")
st.title("📚 校园手册智能问答助手")
st.markdown("基于 **DeepSeek + RAG** 的学生手册问答系统")

# ------------------ 初始化聊天历史 -------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_chat_file" not in st.session_state:
    st.session_state.current_chat_file = None   # 当前对话文件路径
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chroma_dir" not in st.session_state:
    st.session_state.chroma_dir = None

# ------------------ 侧边栏: 文件上传与向量库管理 -------------------------
with st.sidebar:
    st.header("📁 手册管理")

    use_default = st.radio(
        "选择手册来源",
        ["使用默认学生手册（student_hardbook.pdf）", "上传新的 PDF 手册"]
    )

    if use_default == "使用默认学生手册（student_hardbook.pdf）":
        chroma_dir = config.CHROMA_PERSIST_DIR
        if st.button("加载默认手册向量库..."):
            vector_store = load_vector_store(chroma_dir)
            if vector_store:
                st.session_state.vectorstore = vector_store   # 统一键名
                st.session_state.chroma_dir = chroma_dir
                st.success("向量库加载成功！")
                # 切换手册前先保存当前对话
                _save_current_chat()
                st.session_state.messages = []
                st.session_state.current_chat_file = None
            else:
                if os.path.exists(config.DEFAULT_PDF_PATH):
                    st.info("向量库不存在，正在构建...")
                    with st.spinner("构建向量库..."):
                        vector_store = process_pdf_to_chroma(
                            config.DEFAULT_PDF_PATH,
                            chroma_dir,
                        )
                        st.session_state.vectorstore = vector_store
                        st.session_state.chroma_dir = chroma_dir
                        st.success("默认手册向量库构建成功！")
                        # 切换手册前先保存当前对话
                        _save_current_chat()
                        st.session_state.messages = []
                        st.session_state.current_chat_file = None
                else:
                    st.error(f"默认手册不存在: {config.DEFAULT_PDF_PATH}，请上传新的手册！")
    else:
        uploaded_file = st.file_uploader("上传新的手册", type=["pdf"])
        if uploaded_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(uploaded_file.getbuffer())
                temp_file_path = temp_file.name
                safe_name = uploaded_file.name.replace(".", "_").replace(" ", "_")
                chroma_dir = os.path.join(config.CHROMA_PERSIST_DIR, safe_name)
                if st.button("构建手册向量库"):
                    with st.spinner(f"正在处理 {uploaded_file.name}，请稍候..."):
                        if os.path.exists(chroma_dir):
                            shutil.rmtree(chroma_dir)
                        vector_store = process_pdf_to_chroma(temp_file_path, chroma_dir)
                        st.session_state.vectorstore = vector_store
                        st.session_state.chroma_dir = chroma_dir
                        st.success(f"手册向量库构建成功！保存在 {chroma_dir}")
                        # 切换手册前先保存当前对话
                        _save_current_chat()
                        st.session_state.messages = []
                        st.session_state.current_chat_file = None
        else:
            st.info("请上传 PDF 文件，然后点击下方按钮构建向量库。")

    if st.session_state.vectorstore:
        st.info(f"✅ 当前激活手册：{st.session_state.chroma_dir}")
    else:
        st.warning("⚠️ 尚未加载任何手册，请先在左侧加载或上传手册。")

    # ---- 对话管理 ----
    st.divider()
    st.header("💬 对话管理")

    if st.button("＋ 新对话", use_container_width=True):
        _save_current_chat()
        st.session_state.messages = []
        st.session_state.current_chat_file = None
        st.rerun()

    # 当前对话状态
    cur = st.session_state.current_chat_file
    if cur:
        st.caption(f"📝 当前：{os.path.basename(cur)}")
    elif st.session_state.messages:
        st.caption("📝 当前：未保存的对话")
    else:
        st.caption("📝 当前：空对话")

    # 历史对话列表
    st.subheader("📋 历史对话")
    chat_list = list_chat_files()
    if not chat_list:
        st.caption("暂无历史对话")
    else:
        for title, fp in chat_list:
            label = title if len(title) <= 22 else f"{title[:22]}…"
            is_active = (cur == fp)
            suffix = "  ◀" if is_active else ""
            if st.button(
                f"{label}{suffix}",
                key=f"hist_{fp}",
                use_container_width=True,
                disabled=is_active,
            ):
                _save_current_chat()
                data = load_chat(fp)
                st.session_state.messages = data.get("messages", [])
                st.session_state.current_chat_file = fp
                st.rerun()

# ----------------------------- 主区域: 问答交互 --------------------------------------------
st.header("💬 向手册提问")

# 显示历史对话
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.write(msg["content"])
    else:
        with st.chat_message("assistant"):
            st.write(msg["content"])
            # 回显存储的图表
            if msg.get("chart_image"):
                image_bytes = base64.b64decode(msg["chart_image"])
                st.image(
                    BytesIO(image_bytes),
                    caption=msg.get("chart_title", "数据图表"),
                    use_container_width=True,
                )
            if "pages" in msg and msg["pages"]:
                pages_str = "、".join(str(p) for p in msg["pages"])
                st.caption(f"📖 答案来自《学生手册》第 {pages_str} 页")
            elif "sources" in msg and msg["sources"]:
                st.caption(msg["sources"])

# 输入框
if question := st.chat_input("请输入你的问题，例如：'奖学金申请条件是什么？'"):
    if not st.session_state.vectorstore:   # 修正：使用 vectorstore
        st.error("未加载手册，请先在左侧加载或上传手册。")
        st.stop()
    
    # 将用户问题添加到界面
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    # 构建历史记录 (从 messages 中提取 user 和 assistant 配对)
    history = []
    for i in range(0, len(st.session_state.messages) - 1, 2):
        if i + 1 < len(st.session_state.messages):
            user_msg = st.session_state.messages[i]["content"]
            assistant_msg = st.session_state.messages[i + 1]["content"]
            history.append((user_msg, assistant_msg))
    
    with st.chat_message("assistant"):
        with st.spinner("正在检索手册并生成答案..."):
            try:
                # rag_engine.answer_question 返回 AnswerResult 对象
                result = answer_question(
                    st.session_state.vectorstore,
                    question,
                    history,
                    k=4,
                )
                st.write(result.answer)

                # 渲染图表（如果有）
                if result.chart_image:
                    image_bytes = base64.b64decode(result.chart_image)
                    st.image(
                        BytesIO(image_bytes),
                        caption=result.chart_title or "数据图表",
                        use_container_width=True,
                    )

                if result.pages:
                    pages_str = "、".join(str(p) for p in result.pages)
                    st.caption(f"📖 答案来自《学生手册》第 {pages_str} 页")
                elif result.sources:
                    st.caption(result.sources)

                # 存储助手消息
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result.answer,
                    "sources": result.sources,
                    "pages": result.pages,
                    "chart_image": result.chart_image,
                    "chart_title": result.chart_title,
                })

                # 自动保存对话到文件
                _ensure_chat_dir()
                cur_file = st.session_state.current_chat_file
                if cur_file is None:
                    now = datetime.now().strftime("%Y-%m-%d_%H-%M")
                    cur_file = os.path.join(config.CHAT_HISTORY_DIR, f"{now}.json")
                    st.session_state.current_chat_file = cur_file
                save_chat(cur_file, st.session_state.messages)

            except Exception as e:
                st.error(f"发生错误: {e}")
                with st.expander("查看详细错误信息"):
                    st.code(traceback.format_exc())