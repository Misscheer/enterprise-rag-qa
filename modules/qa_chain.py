"""
RAG 问答模块 — 企业知识库 RAG 项目第五步。

接入 Qwen API（通过 OpenAI 兼容端点），结合向量检索引擎，
实现检索增强生成问答。支持来源引用、自定义提示词模板和
流式输出。

API 端点：
  - 阿里云 DashScope: https://dashscope.aliyuncs.com/compatible-mode/v1
  - 本地代理 / 第三方: 通过 base_url 自定义

返回格式:
    {
        "answer":  "生成的回答文本",
        "sources": [
            {"file": "doc.pdf", "page": 3, "score": 0.95, "content": "..."},
            ...
        ]
    }

Usage:
    from modules.embedder import Embedder
    from modules.retriever import VectorStore
    from modules.qa_chain import QAChat

    embedder = Embedder()
    store = VectorStore.load("data/vector_store")

    qa = QAChat()
    result = qa.ask("什么是RAG系统？", store, embedder)
    print(result["answer"])
    for src in result["sources"]:
        print(f"  [{src['file']}] p{src['page']} — {src['score']:.2f}")
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnablePassthrough

from langchain_openai import ChatOpenAI

from modules.pdf_loader import Document
from modules.retriever import VectorStore

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(_handler)


# ---------------------------------------------------------------------------
# 默认系统提示词（中文 RAG 优化）
# ---------------------------------------------------------------------------
RAG_SYSTEM_PROMPT = """你是一个企业知识库助手。请根据提供的参考资料回答用户问题。

要求：
1. 回答必须基于参考资料，不得编造信息
2. 如果参考资料不足以回答问题，请明确说明
3. 回答时用 [来源:N] 标注引用的资料编号（N 为参考资料的编号）
4. 回答应简洁、准确、专业
5. 使用中文回答"""

RAG_USER_PROMPT = """参考资料：
{context}

问题：{question}

请回答（引用资料时标注 [来源:N]）："""

# 简短版（token 更少）
RAG_PROMPT_COMPACT = """参考资料：
{context}

基于以上资料回答问题，引用时标注 [来源:N]：
{question}"""


# ---------------------------------------------------------------------------
# 来源信息
# ---------------------------------------------------------------------------
@dataclass
class SourceInfo:
    """单条引用来源的结构化信息。"""

    file: str
    page: int
    score: float
    content: str
    chunk_index: int = -1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file": self.file,
            "page": self.page,
            "score": round(self.score, 4),
            "content": self.content,
            "chunk_index": self.chunk_index,
        }


# ---------------------------------------------------------------------------
# QAChat
# ---------------------------------------------------------------------------
class QAChat:
    """基于 Qwen API 的 RAG 问答链。

    将向量检索与大语言模型结合，实现检索增强生成。
    支持来源追踪、自定义提示词、可选流式输出。

    Args:
        model_name: Qwen 模型名称，默认 "qwen-turbo"。
        api_key: API 密钥，优先从环境变量 QWEN_API_KEY 读取。
        base_url: API 端点地址，默认使用 DashScope 兼容端点。
        temperature: LLM 温度参数，默认 0.3（低温度保证事实准确性）。
        max_tokens: 生成最大 token 数。
        system_prompt: 自定义系统提示词。
        verbose: 是否输出详细日志。
    """

    # Qwen 默认 API 配置
    _DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    _ENV_API_KEY = "QWEN_API_KEY"
    _ENV_BASE_URL = "QWEN_BASE_URL"

    def __init__(
        self,
        model_name: str = "qwen-turbo",
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
        system_prompt: Optional[str] = None,
        verbose: bool = False,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

        # 密钥获取优先级：参数 > 环境变量
        resolved_key = api_key or os.getenv(self._ENV_API_KEY)
        resolved_url = base_url or os.getenv(self._ENV_BASE_URL) or self._DEFAULT_BASE_URL

        if not resolved_key:
            logger.warning(
                "未提供 QWEN_API_KEY。请设置环境变量或在参数中传入 api_key。"
                "可在此获取: https://dashscope.console.aliyun.com/apiKey"
            )

        self._api_key = resolved_key
        self._base_url = resolved_url

        # 提示词
        self._system_prompt = system_prompt or RAG_SYSTEM_PROMPT

        # 构建 LLM
        self._llm: Optional[BaseChatModel] = None
        if resolved_key:
            self._llm = ChatOpenAI(
                model=model_name,
                api_key=resolved_key,
                base_url=resolved_url,
                temperature=temperature,
                max_tokens=max_tokens,
                verbose=verbose,
            )
            logger.info(
                "QAChat 初始化 — 模型: %s, 端点: %s, 温度: %.2f",
                model_name,
                resolved_url,
                temperature,
            )
        else:
            logger.warning("QAChat 初始化 — LLM 未配置（缺少 API key）")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def ask(
        self,
        query: str,
        vector_store: VectorStore,
        embedder: Any,  # Embedder 实例，用于查询向量化
        *,
        k: int = 5,
        min_score: Optional[float] = 0.0,
        return_context: bool = False,
    ) -> Dict[str, Any]:
        """执行 RAG 问答。

        完整流程：查询向量化 → FAISS 检索 → 构建上下文 → LLM 生成。

        Args:
            query: 用户问题。
            vector_store: 已加载的向量存储。
            embedder: Embedder 实例，提供 embed_query() 方法。
            k: 检索文档数量。
            min_score: 最低相似度阈值。
            return_context: 是否在结果中包含完整上下文文本。

        Returns:
            {
                "answer":   str,          # 生成的回答
                "sources":  List[dict],   # 引用来源列表
                "query":    str,          # 原始问题
                "model":    str,          # 使用的模型
                "context":  str,          # (可选) 完整上下文
            }
        """
        if not query or not query.strip():
            logger.warning("查询为空")
            return self._empty_result(query, "查询为空")

        if vector_store is None:
            return self._empty_result(query, "向量存储未提供")

        t_start = time.perf_counter()

        # ---- Step 1: 检索（先执行，无论 LLM 是否可用） ----
        q_vector = embedder.embed_query(query) if embedder else None
        if q_vector is None:
            return self._empty_result(query, "向量化模块未提供")

        search_results = vector_store.search(q_vector, k=k, min_score=min_score)

        # ---- Step 2: 构建上下文与来源列表 ----
        sources: List[SourceInfo] = []
        context_parts: List[str] = []

        for i, sr in enumerate(search_results, start=1):
            meta = sr.document.metadata
            sources.append(
                SourceInfo(
                    file=meta.get("file_name", meta.get("source", "unknown")),
                    page=meta.get("page", 0),
                    score=sr.score,
                    content=sr.document.page_content,
                    chunk_index=meta.get("chunk_index", -1),
                )
            )
            context_parts.append(
                f"[来源:{i}]\n{sr.document.page_content}"
            )

        context_text = "\n\n".join(context_parts)
        logger.debug("上下文长度: %d 字符, %d 个来源", len(context_text), len(sources))

        # ---- Step 3: LLM 生成（如果可用） ----
        if not search_results:
            logger.warning("未检索到相关内容")
            answer = "未在知识库中找到与问题相关的资料，请尝试重新表述问题。"
        elif not self._llm:
            # 仅返回检索结果拼接，不进行 LLM 改写
            answer = self._format_retrieval_only(query, sources)
        else:
            answer = self._generate(query, context_text)

        t_elapsed = time.perf_counter() - t_start

        logger.info(
            "问答完成 — 查询: %r, 检索: %d 条, 回答: %d 字符, 耗时: %.1f 秒",
            query[:60],
            len(sources),
            len(answer),
            t_elapsed,
        )

        result: Dict[str, Any] = {
            "answer": answer,
            "sources": [s.to_dict() for s in sources],
            "query": query,
            "model": self.model_name,
        }
        if return_context:
            result["context"] = context_text

        return result

    def ask_stream(
        self,
        query: str,
        vector_store: VectorStore,
        embedder: Any,
        *,
        k: int = 5,
        min_score: Optional[float] = 0.0,
    ):
        """流式 RAG 问答（生成器）。

        Yields:
            str 片段，最后一条为完整的来源信息字典。
        """
        if not query or not query.strip():
            yield self._empty_result(query, "查询为空")["answer"]
            return

        if not self._llm:
            yield self._empty_result(query, "LLM 未配置")["answer"]
            return

        # 检索
        q_vector = embedder.embed_query(query)
        search_results = vector_store.search(q_vector, k=k, min_score=min_score)

        if not search_results:
            yield self._empty_result(
                query, "未在知识库中找到相关资料。"
            )["answer"]
            return

        # 构建上下文
        sources: List[SourceInfo] = []
        context_parts: List[str] = []
        for i, sr in enumerate(search_results, start=1):
            meta = sr.document.metadata
            sources.append(
                SourceInfo(
                    file=meta.get("file_name", meta.get("source", "unknown")),
                    page=meta.get("page", 0),
                    score=sr.score,
                    content=sr.document.page_content,
                    chunk_index=meta.get("chunk_index", -1),
                )
            )
            context_parts.append(f"[来源:{i}]\n{sr.document.page_content}")

        context_text = "\n\n".join(context_parts)

        # 构建消息
        messages = [
            SystemMessage(content=self._system_prompt),
            HumanMessage(
                content=RAG_USER_PROMPT.format(
                    context=context_text,
                    question=query,
                )
            ),
        ]

        # 流式生成
        full_answer: List[str] = []
        try:
            for chunk in self._llm.stream(messages):
                content = chunk.content if hasattr(chunk, "content") else str(chunk)
                if content:
                    full_answer.append(content)
                    yield content
        except Exception:
            logger.exception("流式生成出错")
            yield "\n[生成中断]"

        # 最后一条: 来源信息
        yield {
            "sources": [s.to_dict() for s in sources],
            "query": query,
            "model": self.model_name,
        }

        logger.info(
            "流式问答完成 — %d 字符, %d 个来源",
            len("".join(full_answer)),
            len(sources),
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _format_retrieval_only(self, query: str, sources: List[SourceInfo]) -> str:
        """无 LLM 时，将检索结果拼接为可读的参考回答。"""
        lines = [
            "（LLM 未配置，以下为检索结果原文，仅供参考）",
            f"问题：{query}",
            "",
        ]
        for i, src in enumerate(sources, start=1):
            lines.append(
                f"[来源:{i}] {src.file} (第{src.page}页, 相关度:{src.score:.2f})"
            )
            lines.append(f"  {src.content}")
            lines.append("")
        return "\n".join(lines)

    def _generate(self, query: str, context: str) -> str:
        """调用 LLM 生成回答。"""
        prompt_text = RAG_USER_PROMPT.format(
            context=context,
            question=query,
        )

        messages = [
            SystemMessage(content=self._system_prompt),
            HumanMessage(content=prompt_text),
        ]

        try:
            response = self._llm.invoke(messages)
            return response.content if hasattr(response, "content") else str(response)
        except Exception:
            logger.exception("LLM 调用失败")
            return "抱歉，生成回答时出错，请稍后重试。"

    def _empty_result(self, query: str, message: str) -> Dict[str, Any]:
        """构建空结果字典。"""
        return {
            "answer": message,
            "sources": [],
            "query": query,
            "model": self.model_name,
        }

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def is_ready(self) -> bool:
        """LLM 是否已配置并可用。"""
        return self._llm is not None

    @property
    def llm(self) -> Optional[BaseChatModel]:
        """底层 LangChain ChatModel 实例。"""
        return self._llm


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------
def ask_knowledge_base(
    query: str,
    vector_store_path: str = "data/vector_store",
    *,
    model_name: str = "qwen-turbo",
    api_key: Optional[str] = None,
    k: int = 5,
) -> Dict[str, Any]:
    """一站式 RAG 问答（便捷函数）。

    从持久化的向量库加载索引，执行完整的检索+生成流程。

    Args:
        query: 用户问题。
        vector_store_path: FAISS 向量库目录。
        model_name: Qwen 模型名。
        api_key: API 密钥，默认从环境变量读取。
        k: 检索数量。

    Returns:
        {"answer": str, "sources": List[dict], ...}

    Example:
        >>> result = ask_knowledge_base("什么是RAG？")
        >>> print(result["answer"])
    """
    from modules.embedder import Embedder
    from modules.retriever import VectorStore

    # 加载向量库
    store = VectorStore.load(vector_store_path)

    # 初始化 Embedder
    embedder = Embedder()

    # 问答
    qa = QAChat(model_name=model_name, api_key=api_key)
    return qa.ask(query, store, embedder, k=k)


# ---------------------------------------------------------------------------
# Quick smoke test（接口验证，不触发 API 调用）
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.getLogger("modules.qa_chain").setLevel(logging.DEBUG)

    print("=" * 60)
    print("RAG 问答模块 — 自检运行")
    print("=" * 60)

    # ---- 阶段 A: 模块接口检查 ----
    print("\n>>> 阶段 A: 模块接口")

    assert hasattr(QAChat, "ask"),        "缺少 ask 方法"
    assert hasattr(QAChat, "ask_stream"), "缺少 ask_stream 方法"
    assert hasattr(QAChat, "is_ready"),   "缺少 is_ready 属性"
    print("  ✅ QAChat API: ask, ask_stream, is_ready")

    from modules.qa_chain import ask_knowledge_base
    import inspect
    sig = inspect.signature(ask_knowledge_base)
    assert "query" in sig.parameters
    assert "vector_store_path" in sig.parameters
    print(f"  ✅ ask_knowledge_base 便捷函数可用")

    # ---- 阶段 B: SourceInfo 结构 ----
    print("\n>>> 阶段 B: SourceInfo 数据结构")

    src = SourceInfo(
        file="doc.pdf",
        page=3,
        score=0.9523,
        content="这是引用内容",
        chunk_index=7,
    )
    d = src.to_dict()
    assert d["file"] == "doc.pdf"
    assert d["page"] == 3
    assert d["score"] == 0.9523
    assert d["content"] == "这是引用内容"
    print(f"  ✅ SourceInfo: {d}")

    # ---- 阶段 C: 提示词模板 ----
    print("\n>>> 阶段 C: 提示词模板")

    assert "{context}" in RAG_USER_PROMPT
    assert "{question}" in RAG_USER_PROMPT
    assert "来源" in RAG_SYSTEM_PROMPT
    print(f"  ✅ 用户提示词模板: {RAG_USER_PROMPT[:50]}...")
    print(f"  ✅ 系统提示词: {RAG_SYSTEM_PROMPT[:50]}...")

    # 模拟填充
    filled = RAG_USER_PROMPT.format(
        context="[来源:1]\n示例文本",
        question="测试问题？",
    )
    assert "[来源:1]" in filled
    assert "测试问题？" in filled
    print(f"  ✅ 提示词填充: {filled[:60]}...")

    # ---- 阶段 D: 空查询/未配置边界测试 ----
    print("\n>>> 阶段 D: 边界测试")

    # 无 API key 的 QAChat（应在 ask 时返回空结果）
    qa = QAChat(api_key=None)
    assert not qa.is_ready
    print(f"  ✅ 无 API key: is_ready={qa.is_ready}")

    result = qa.ask("test", None, None)
    assert result["answer"]
    assert result["sources"] == []
    assert result["query"] == "test"
    print(f"  ✅ 未配置返回: answer={result['answer'][:40]}...")

    # 空查询
    result = qa.ask("  ", None, None)
    assert "查询为空" in result["answer"]
    print(f"  ✅ 空查询返回: {result['answer']}")

    # SourceInfo 列表序列化
    sources_dict = [
        SourceInfo("a.pdf", 1, 0.9, "text A", 0).to_dict(),
        SourceInfo("b.pdf", 2, 0.8, "text B", 1).to_dict(),
    ]
    assert len(sources_dict) == 2
    assert sources_dict[0]["file"] == "a.pdf"
    print(f"  ✅ 多来源序列化: {len(sources_dict)} 条")

    print(f"\n{'='*50}")
    print(f"✅ RAG 问答模块 — 接口验证全部通过")
    print(f"⚠️  实际 API 调用需设置: export QWEN_API_KEY=your-key")
    print(f"{'='*50}")
