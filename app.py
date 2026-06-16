"""
企业知识库 RAG 问答系统 — Streamlit 前端

功能：
  - PDF 上传与管理
  - 一键构建/重建知识库
  - 自然语言问答
  - 来源引用展示
  - 全流程耗时统计

启动方式:
    streamlit run app.py
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

# ---- 页面配置（必须位于最前） ----
st.set_page_config(
    page_title="企业知识库 RAG 问答系统",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- 环境变量（macOS FAISS + PyTorch 兼容） ----
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# ---- 路径常量 ----
PDF_DIR = Path("data/pdfs")
VECTOR_STORE_DIR = Path("data/vector_store")
PDF_DIR.mkdir(parents=True, exist_ok=True)

# ---- 日志 ----
logging.getLogger("modules").setLevel(logging.WARNING)


# ======================================================================
# CSS 样式
# ======================================================================
def inject_css() -> None:
    """注入自定义 CSS，提升页面美观度。"""
    st.markdown(
        """
        <style>
        /* 主色调与全局 */
        :root {
            --primary: #2563eb;
            --primary-light: #eff6ff;
            --success: #059669;
            --warning: #d97706;
            --danger: #dc2626;
        }

        /* 标题样式 */
        .main-title {
            font-size: 2rem;
            font-weight: 700;
            color: #1e293b;
            margin-bottom: 0.25rem;
        }
        .subtitle {
            font-size: 0.95rem;
            color: #64748b;
            margin-bottom: 1.5rem;
        }

        /* 指标卡片 */
        .metric-grid {
            display: flex;
            gap: 1rem;
            flex-wrap: wrap;
            margin: 1rem 0;
        }
        .metric-card {
            background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            flex: 1;
            min-width: 120px;
            text-align: center;
        }
        .metric-card .value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #1e293b;
        }
        .metric-card .label {
            font-size: 0.8rem;
            color: #64748b;
            margin-top: 0.25rem;
        }

        /* 来源引用卡片 */
        .source-card {
            background: #f8fafc;
            border-left: 4px solid #2563eb;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin: 0.5rem 0;
            font-size: 0.9rem;
        }
        .source-card .source-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.4rem;
        }
        .source-card .source-file {
            font-weight: 600;
            color: #1e293b;
        }
        .source-card .source-score {
            background: #dbeafe;
            color: #1e40af;
            padding: 0.15rem 0.5rem;
            border-radius: 12px;
            font-size: 0.8rem;
            font-weight: 500;
        }
        .source-card .source-content {
            color: #475569;
            line-height: 1.5;
            max-height: 80px;
            overflow-y: auto;
        }

        /* 回答区域 */
        .answer-box {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            margin: 1rem 0;
            line-height: 1.7;
            font-size: 1rem;
        }

        /* 聊天消息 */
        .chat-message {
            display: flex;
            gap: 0.75rem;
            margin: 1rem 0;
            animation: fadeIn 0.3s ease;
        }
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        .chat-avatar {
            width: 36px;
            height: 36px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.2rem;
            flex-shrink: 0;
        }
        .chat-avatar.user    { background: #dbeafe; }
        .chat-avatar.assistant { background: #dcfce7; }
        .chat-bubble {
            flex: 1;
            padding: 0.75rem 1rem;
            border-radius: 12px;
            font-size: 0.95rem;
            line-height: 1.6;
        }
        .chat-bubble.user {
            background: #eff6ff;
            border: 1px solid #bfdbfe;
        }
        .chat-bubble.assistant {
            background: #f0fdf4;
            border: 1px solid #bbf7d0;
        }

        /* 隐藏 Streamlit 默认元素 */
        #MainMenu          { visibility: hidden; }
        footer             { visibility: hidden; }
        .stDeployButton   { display: none !important; }

        /* 按钮 */
        .stButton button {
            border-radius: 8px;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ======================================================================
# Session State 初始化
# ======================================================================
def init_session() -> None:
    """初始化 session_state 中的持久化对象。"""
    defaults = {
        "embedder": None,
        "vector_store": None,
        "qa_chat": None,
        "chat_history": [],
        "kb_ready": False,
        "kb_stats": None,
        "uploaded_files": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ======================================================================
# 侧边栏：配置 & 知识库管理
# ======================================================================
def render_sidebar() -> Dict[str, Any]:
    """渲染侧边栏，返回用户配置字典。"""
    with st.sidebar:
        st.markdown("## ⚙️ 配置")

        # ---- API 配置 ----
        with st.expander("🔑 Qwen API 设置", expanded=True):
            api_key = st.text_input(
                "API Key",
                type="password",
                value=os.getenv("QWEN_API_KEY", ""),
                placeholder="sk-xxxxxxxxxxxxxxxx",
                help="阿里云 DashScope API Key",
            )
            if api_key:
                os.environ["QWEN_API_KEY"] = api_key

            model_name = st.selectbox(
                "模型",
                ["qwen-turbo", "qwen-plus", "qwen-max"],
                index=0,
                help="Qwen 模型版本",
            )

            base_url = st.text_input(
                "API 端点（可选）",
                value=os.getenv("QWEN_BASE_URL", ""),
                placeholder="默认：DashScope",
            )

        # ---- 切块配置 ----
        with st.expander("✂️ 文本切块参数", expanded=False):
            chunk_size = st.slider(
                "块大小",
                min_value=200,
                max_value=1500,
                value=500,
                step=50,
                help="每个文本块的最大字符数",
            )
            chunk_overlap = st.slider(
                "块重叠",
                min_value=0,
                max_value=300,
                value=100,
                step=10,
                help="相邻文本块之间的重叠字符数",
            )

        # ---- 检索配置 ----
        with st.expander("🔍 检索参数", expanded=False):
            top_k = st.slider(
                "Top-K",
                min_value=1,
                max_value=20,
                value=5,
                step=1,
                help="检索返回的最大文档数",
            )
            min_score = st.slider(
                "最低相似度",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
                help="低于此阈值的文档将被过滤",
            )

        st.divider()

        # ---- PDF 上传 ----
        st.markdown("## 📄 PDF 管理")
        uploaded = st.file_uploader(
            "上传 PDF 文件",
            type=["pdf"],
            accept_multiple_files=True,
            help="支持同时上传多个 PDF",
            label_visibility="collapsed",
        )

        # 保存上传的文件
        if uploaded:
            saved = []
            for f in uploaded:
                dest = PDF_DIR / f.name
                dest.write_bytes(f.getbuffer())
                saved.append(f.name)
            st.session_state.uploaded_files = saved
            st.success(f"✅ 已上传 {len(saved)} 个文件")

        # 显示已有文件
        pdf_files = sorted(PDF_DIR.glob("*.pdf"))
        if pdf_files:
            st.markdown(f"**📂 现有 PDF ({len(pdf_files)} 个):**")
            for pf in pdf_files[:10]:
                st.markdown(f"  - {pf.name}")
            if len(pdf_files) > 10:
                st.markdown(f"  - ... 以及 {len(pdf_files) - 10} 个文件")

        st.divider()

        # ---- 构建按钮 ----
        st.markdown("## 🏗️ 知识库")
        col_build, col_clear = st.columns(2)
        with col_build:
            build_clicked = st.button(
                "🔨 构建/重建",
                use_container_width=True,
                type="primary",
                disabled=not pdf_files,
                help="解析 PDF → 切块 → 向量化 → 构建 FAISS 索引",
            )
        with col_clear:
            clear_clicked = st.button(
                "🗑️ 清空记录",
                use_container_width=True,
                help="清除对话历史",
            )

        if clear_clicked:
            st.session_state.chat_history = []
            st.rerun()

        # 知识库状态
        if st.session_state.kb_ready:
            stats = st.session_state.kb_stats or {}
            st.success(
                f"✅ 知识库就绪 — {stats.get('documents', '?')} 篇文档, "
                f"{stats.get('chunks', '?')} 个文本块"
            )

        st.divider()

        # ---- 底部信息 ----
        st.markdown(
            """
            <div style="font-size:0.8rem; color:#94a3b8; text-align:center;">
            🏢 企业知识库 RAG 系统<br>
            BGE-small-zh + FAISS + Qwen
            </div>
            """,
            unsafe_allow_html=True,
        )

    return {
        "api_key": api_key,
        "model_name": model_name,
        "base_url": base_url,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "top_k": top_k,
        "min_score": min_score,
        "build_clicked": build_clicked,
    }


# ======================================================================
# 知识库构建流程
# ======================================================================
@st.cache_resource(show_spinner=False)
def get_embedder() -> Any:
    """缓存 Embedder 实例（避免重复加载模型）。"""
    from modules.embedder import Embedder
    return Embedder()


def build_knowledge_base(config: Dict[str, Any]) -> Dict[str, Any]:
    """执行完整的知识库构建流水线。

    流程: PDF 加载 → 文本切块 → Embedding 向量化 → FAISS 索引 → 持久化
    """
    from modules.pdf_loader import PDFLoader
    from modules.chunker import TextChunker
    from modules.retriever import VectorStore

    stats = {}
    progress = st.progress(0, "正在加载 PDF 文件...")
    t_total_start = time.perf_counter()

    # ---- Step 1: PDF 加载 ----
    loader = PDFLoader(str(PDF_DIR))
    documents = loader.load()
    stats["documents"] = len({d.metadata.get("source", "") for d in documents})
    stats["pages"] = len(documents)

    progress.progress(20, f"已加载 {stats['documents']} 个 PDF, 共 {stats['pages']} 页")

    # ---- Step 2: 文本切块 ----
    chunker = TextChunker(
        chunk_size=config["chunk_size"],
        chunk_overlap=config["chunk_overlap"],
    )
    chunks = chunker.split(documents)
    stats["chunks"] = len(chunks)

    progress.progress(40, f"已切分为 {stats['chunks']} 个文本块")

    # ---- Step 3: Embedding ----
    embedder = get_embedder()
    chunks = embedder.embed(chunks)

    progress.progress(70, "向量化完成，正在构建 FAISS 索引...")

    # ---- Step 4: FAISS 索引 ----
    store = VectorStore(dim=embedder.output_dim)
    store.add_documents(chunks)
    store.save(str(VECTOR_STORE_DIR))
    stats["vectors"] = store.count

    progress.progress(90, "索引已保存")

    # ---- Step 5: 初始化 QA 模块 ----
    qa = _init_qa(config)
    st.session_state.qa_chat = qa

    t_total = time.perf_counter() - t_total_start
    stats["build_time"] = round(t_total, 1)

    progress.progress(100, f"✅ 知识库构建完成！耗时 {t_total:.1f} 秒")
    time.sleep(0.5)
    progress.empty()

    return stats


def _init_qa(config: Dict[str, Any]) -> Any:
    """初始化 QAChat 实例。"""
    from modules.qa_chain import QAChat

    kwargs = {"model_name": config["model_name"]}
    if config.get("api_key"):
        kwargs["api_key"] = config["api_key"]
    if config.get("base_url"):
        kwargs["base_url"] = config["base_url"]
    return QAChat(**kwargs)


# ======================================================================
# 问答执行
# ======================================================================
def run_query(
    query: str,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """执行单次 RAG 问答并返回结果。"""
    from modules.retriever import VectorStore

    # 加载向量库
    if st.session_state.vector_store is None:
        store = VectorStore.load(str(VECTOR_STORE_DIR))
        st.session_state.vector_store = store

    store = st.session_state.vector_store
    embedder = get_embedder()
    qa = st.session_state.qa_chat or _init_qa(config)

    t_start = time.perf_counter()
    result = qa.ask(
        query,
        store,
        embedder,
        k=config["top_k"],
        min_score=config["min_score"],
    )
    result["elapsed"] = round(time.perf_counter() - t_start, 2)
    return result


# ======================================================================
# 主界面
# ======================================================================
def render_main(config: Dict[str, Any]) -> None:
    """渲染主界面区域。"""
    # ---- 头部 ----
    st.markdown(
        '<div class="main-title">📚 企业知识库 RAG 问答系统</div>'
        '<div class="subtitle">基于 BGE-small-zh 向量检索 + Qwen 大语言模型的智能问答</div>',
        unsafe_allow_html=True,
    )

    # ---- 状态指示器 ----
    col_status1, col_status2, col_status3 = st.columns(3)
    with col_status1:
        kb_status = "🟢 就绪" if st.session_state.kb_ready else "⚪ 待构建"
        st.metric("知识库状态", kb_status)
    with col_status2:
        stats = st.session_state.kb_stats or {}
        st.metric("文档/文本块", f"{stats.get('documents', 0)}/{stats.get('chunks', 0)}")
    with col_status3:
        st.metric("API", "🟢" if config.get("api_key") else "⚪")

    st.divider()

    # ---- 聊天记录 ----
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            role = msg["role"]
            avatar = "👤" if role == "user" else "🤖"
            bubble_class = "user" if role == "user" else "assistant"
            st.markdown(
                f"""
                <div class="chat-message">
                    <div class="chat-avatar {bubble_class}">{avatar}</div>
                    <div class="chat-bubble {bubble_class}">{msg['content']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            # 如果是 assistant 消息且有来源，展开显示
            if role == "assistant" and msg.get("sources"):
                with st.expander("📎 查看引用来源", expanded=False):
                    render_sources(msg["sources"])
                    if msg.get("elapsed"):
                        st.caption(f"⏱ 耗时 {msg['elapsed']} 秒")

    # ---- 输入区 ----
    st.divider()
    col_input, col_send = st.columns([6, 1])
    with col_input:
        query = st.text_input(
            "💬 请输入您的问题",
            placeholder="例如：什么是RAG系统？请根据知识库内容回答...",
            label_visibility="collapsed",
            key="query_input",
        )
    with col_send:
        send = st.button("发送 ➤", use_container_width=True, type="primary")

    if send and query.strip():
        # 验证条件
        if not st.session_state.kb_ready:
            st.warning("⚠️ 请先在侧边栏构建知识库")
            return
        if not config.get("api_key"):
            st.warning("⚠️ 请先在侧边栏配置 Qwen API Key")
            return

        # 添加用户消息
        st.session_state.chat_history.append({
            "role": "user",
            "content": query.strip(),
        })

        # 执行问答
        with st.spinner("🤔 正在检索知识库并生成回答..."):
            result = run_query(query, config)

        # 添加助手消息
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "elapsed": result["elapsed"],
        })

        st.rerun()


# ======================================================================
# 来源展示组件
# ======================================================================
def render_sources(sources: List[Dict[str, Any]]) -> None:
    """渲染引用来源卡片列表。"""
    if not sources:
        st.info("未找到引用来源")
        return

    # 按相似度降序
    sorted_sources = sorted(sources, key=lambda x: x.get("score", 0), reverse=True)

    for i, src in enumerate(sorted_sources, start=1):
        file_name = src.get("file", "unknown")
        page = src.get("page", "?")
        score = src.get("score", 0)
        content = src.get("content", "")

        st.markdown(
            f"""
            <div class="source-card">
                <div class="source-header">
                    <span class="source-file">📎 [来源:{i}] {file_name} — 第{page}页</span>
                    <span class="source-score">相关度 {score:.4f}</span>
                </div>
                <div class="source-content">{content[:300]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ======================================================================
# 主入口
# ======================================================================
def main() -> None:
    """应用主入口。"""
    inject_css()
    init_session()
    config = render_sidebar()

    # ---- 处理知识库构建 ----
    if config["build_clicked"]:
        if not PDF_DIR.glob("*.pdf"):
            st.sidebar.error("请先上传至少一个 PDF 文件")
        else:
            with st.spinner("🔨 正在构建知识库，首次运行需下载 Embedding 模型..."):
                try:
                    stats = build_knowledge_base(config)
                    st.session_state.kb_stats = stats
                    st.session_state.kb_ready = True
                    st.session_state.chat_history = []
                    st.sidebar.success(f"✅ 构建完成！耗时 {stats['build_time']} 秒")
                    time.sleep(1)
                    st.rerun()
                except Exception as e:
                    st.sidebar.error(f"❌ 构建失败: {e}")
                    logging.exception("知识库构建失败")

    # ---- 自动检测已构建的知识库 ----
    if not st.session_state.kb_ready:
        index_file = VECTOR_STORE_DIR / "index.faiss"
        docs_file = VECTOR_STORE_DIR / "documents.pkl"
        if index_file.exists() and docs_file.exists():
            try:
                from modules.retriever import VectorStore
                store = VectorStore.load(str(VECTOR_STORE_DIR))
                st.session_state.vector_store = store
                st.session_state.kb_stats = {
                    "documents": "?",
                    "chunks": store.count,
                }
                st.session_state.kb_ready = True
                st.session_state.qa_chat = _init_qa(config)
            except Exception:
                pass

    # ---- 渲染主界面 ----
    render_main(config)


if __name__ == "__main__":
    main()
