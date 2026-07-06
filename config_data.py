#   config_data.py
import streamlit as st
import  os

BASE_DIR = os.path.dirname(__file__)

# HuggingFace 国内镜像（解决下载模型被墙问题）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# PDF 路径
PDF_PATH = os.path.join(BASE_DIR, "student_hardbook.pdf")
# 文本提取保存路径
STUDENT_HARDBOOK = os.path.join(BASE_DIR, "handbook_full_text.txt")

# 向量数据库存储目录
CHROMA_PERSIST_DIR = os.path.join(BASE_DIR, "chroma_db")

# ========== 临时上传文件配置 ==========
# 默认 PDF 路径
DEFAULT_PDF_PATH = PDF_PATH
# 临时上传文件的向量库目录（每次上传会新建）
TEMP_CHROMA_DIR = os.path.join(BASE_DIR, "temp_chroma")

# ========== 对话历史存储 ==========
CHAT_HISTORY_DIR = os.path.join(BASE_DIR, "chat_history")

# ========== Embedding 模型配置（本地 BGE，免费）==========
BGE_MODEL_NAME = "BAAI/bge-large-zh-v1.5"
BGE_DEVICE = "cpu"
HF_ENDPOINT = "https://hf-mirror.com"  # 国内镜像，加速下载

# ========== DeepSeek API 配置 ==========
DEEPSEEK_API_KEY = st.secrets.get("DEEPSEEK_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_CHAT_MODEL = "deepseek-chat"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# ========== 文本分块参数 ==========
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]

#========= 对话历史保留次数 ==========
MAX_HISTORY_LENGTH = 20