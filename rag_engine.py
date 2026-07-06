#  rag_engine.py

import logging
import os
from dataclasses import dataclass
from typing import List, Tuple, Optional

from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

import config_data as config
import chart_generator

from extract_table import extract_table_descriptions
# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================
# 数据结构
# ============================================================

@dataclass
class AnswerResult:
    """问答结果，包含可选的图表数据。便于未来扩展新字段。"""
    answer: str
    sources: str
    pages: List[int]
    chart_image: Optional[str] = None     # base64 PNG，前端用 st.image 渲染
    chart_title: Optional[str] = None      # 图表标题


def get_embeddings():
    """获取本地 BGE 中文嵌入模型（免费，无需 API）"""
    return HuggingFaceEmbeddings(
        model_name=config.BGE_MODEL_NAME,
        model_kwargs={"device": config.BGE_DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )


def process_pdf_to_chroma(pdf_path: str, chroma_dir: str) -> Chroma:
    """处理 PDF  文件：加载、分块、生成 embeddings、存入 Chroma"""
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    logger.info(f"成功加载 {len(pages)} 页")

    splitter =  RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=config.SEPARATORS,
        length_function=len,
    )

    # 1. 普通文本块
    chunks = []
    for page_number, page in enumerate(pages, 1):
        page_chunks = splitter.split_text(page.page_content)
        for chunk_text in page_chunks:
            chunks.append(
                Document(
                    page_content=chunk_text,
                    metadata={
                        "source": os.path.basename(pdf_path),
                        "page": page_number,
                        "type": "text"
                    }
                )
            )

    # 2. 表格描述块（新增）
    table_descriptions = extract_table_descriptions(pdf_path)
    logger.info(f"从 PDF 中提取到 {len(table_descriptions)} 条表格描述")
    for desc in table_descriptions:
        # 描述的格式是 "(第3页) xxx" ，简单提取页码
        page = "未知"
        if desc.startswith("(第") and "页)" in desc:
            try:
                page_str = desc.split("(第")[1].split("页)")[0]
                page = int(page_str)
            except:
                pass
        chunks.append(
            Document(
                page_content=desc,
                metadata={
                    "source": os.path.basename(pdf_path),
                    "page": page,
                    "type": "table"
                }
            )
        )

    logger.info(f"总共生成 {len(chunks)} 个块（含表格描述）")

    embeddings = get_embeddings()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=chroma_dir,
    )
    vector_store.persist()
    logger.info(f"成功将 {len(chunks)} 个块存入向量库 {chroma_dir}")
    return vector_store


def load_vector_store(chroma_dir: str) -> Optional[Chroma]:
    """从指定目录加载已存在的向量库"""
    if not os.path.exists(chroma_dir) or not os.listdir(chroma_dir):
        return None
    embeddings = get_embeddings()
    try:
        vector_store = Chroma(
            persist_directory=chroma_dir,
            embedding_function=embeddings,
        )
        _ = vector_store._collection.count()
        logger.info(f"已成功加载向量库 {chroma_dir}")
        return vector_store
    except Exception as e:
        logger.error(f"加载向量库失败: {e}")
        return None


def retrieve_documents(vector_store: Chroma, query: str, k: int = 4) -> List[Document]:
    """检索最相关的 k 个文档"""
    docs = vector_store.similarity_search(query=query, k=k)
    return docs



def format_history(history: List[Tuple[str, str]]) -> str:
    """格式化历史记录"""
    if not history:
        return ""
    #只保留最近 MAX_HISTORY_LENGTH 条记录
    history = history[-config.MAX_HISTORY_LENGTH:]
    formatted = "\n [对话历史] \n"
    for user_msg,assistant_msg in history:
        formatted +=f"[用户] {user_msg}\n[助手] {assistant_msg}\n\n"
        formatted +=" [当前对话]\n"
    return formatted



def build_prompt_with_history(context: str, question: str,history: List[Tuple[str,str]] = None) -> str:
    """构建提示词"""
    history_text = format_history(history) if history else ""
    template = PromptTemplate(
        input_variables=["context", "question"],
        template="""你是一位校园助手，只能根据《学生手册》中的内容回答问题。
如果无法从提供的上下文中找到答案，请直接说“手册中没有相关信息”，不要编造答案。
{history_text}
参考资料：
{context}

用户问题：{question}

请基于上述参考资料给出准确、简洁的答案。"""
    )
    return template.format(history_text = history_text ,context=context, question=question)


def generate_answer(llm, prompt: str) -> str:
    """调用 LLM 生成答案（支持流式输出）"""
    try:
        full_answer = ""
        for chunk in llm.stream(prompt):
            if chunk.content:
                full_answer += chunk.content
        return full_answer
    except Exception as e:
        logger.error(f"LLM 调用失败: {e}")
        return "生成答案失败，请检查 API Key 或网络连接。"


def get_llm():
    """获取 DeepSeek Chat 实例（OpenAI 兼容接口）"""
    return ChatOpenAI(
        model=config.DEEPSEEK_CHAT_MODEL,
        api_key=config.DEEPSEEK_API_KEY,
        base_url=config.DEEPSEEK_BASE_URL,
        temperature=0.1,
    )


def format_sources(docs: List[Document]) -> str:
    """返回 (来源文本, 页码列表) 用于前端显示"""
    sources = []
    pages = set()
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get("page", "未知")
        source_file = doc.metadata.get("source", "学生手册")
        sources.append(f"[来源{i}] {source_file} | 第 {page} 页")
        if page != "未知":
            pages.add(int(page))
    return "\n".join(sources), sorted(pages)

def answer_question(
    vector_store: Chroma,
    question: str,
    history: List[Tuple[str, str]] = None,
    k: int = 4,
) -> AnswerResult:
    """
    完整问答流程：检索 -> 生成答案 -> (可选)图表生成 -> 返回 AnswerResult
    """
    # 1. 检索
    docs = retrieve_documents(vector_store, question, k)
    if not docs:
        return AnswerResult(answer="没找到相关的手册内容", sources="", pages=[])

    context = "\n\n".join([doc.page_content for doc in docs])
    prompt = build_prompt_with_history(context, question, history)

    # 2. 生成文字答案
    llm = get_llm()
    answer = generate_answer(llm, prompt)
    sources_text, pages = format_sources(docs)

    # 3. 图表生成（非关键路径，失败不影响问答）
    chart_image = None
    chart_title = None
    if chart_generator.should_generate(question):
        try:
            spec = chart_generator.extract_chart_spec(context, llm)
            if spec:
                chart_image = chart_generator.render_chart(spec)
                chart_title = spec.title
                logger.info(f"图表生成成功: {spec.chart_type} - {spec.title}")
        except Exception as e:
            logger.warning(f"图表生成失败（不影响问答）: {e}")

    return AnswerResult(
        answer=answer,
        sources=sources_text,
        pages=pages,
        chart_image=chart_image,
        chart_title=chart_title,
    )