"""
文本切块模块 — 企业知识库 RAG 项目第二步。

基于 LangChain 的 RecursiveCharacterTextSplitter 对上一步
PDF 解析模块产生的 Document 对象进行语义切块，为后续向量化
和检索做准备。

Usage:
    from modules.pdf_loader import PDFLoader
    from modules.chunker import TextChunker

    loader = PDFLoader("data/pdfs")
    documents = loader.load()

    chunker = TextChunker(chunk_size=500, chunk_overlap=100)
    chunks = chunker.split(documents)
    print(f"共产生 {len(chunks)} 个文本块")
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from modules.pdf_loader import Document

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
# TextChunker
# ---------------------------------------------------------------------------
class TextChunker:
    """使用 RecursiveCharacterTextSplitter 对 Document 列表进行切块。

    切块策略（递归字符分割）：
      1. 首先尝试按段落分隔符（\\n\\n）切分
      2. 段落过长则按句子分隔符（句号、问号等）切分
      3. 句子仍过长则按空格/单字符切分
    这种层级递减策略能最大程度保留语义完整性。

    Args:
        chunk_size: 每个文本块的目标最大字符数，默认 500。
        chunk_overlap: 相邻文本块之间的重叠字符数，默认 100。
        separators: 自定义递归分隔符列表；为 None 时使用 LangChain 默认值。
        add_chunk_metadata: 是否在 metadata 中添加块级别信息（chunk_index 等）。
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        *,
        separators: Optional[List[str]] = None,
        add_chunk_metadata: bool = True,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size 必须为正整数，收到 {chunk_size}")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap 必须 >= 0，收到 {chunk_overlap}")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) 必须小于 chunk_size ({chunk_size})"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.add_chunk_metadata = add_chunk_metadata

        # 自定义分隔符：中文优先，再回退到 LangChain 默认
        self._separators = separators or [
            "\n\n",     # 段落
            "\n",       # 换行
            "。",       # 中文句号
            "！",       # 中文感叹号
            "？",       # 中文问号
            "；",       # 中文分号
            "，",       # 中文逗号
            ".",        # 英文句号
            "!",        # 英文感叹号
            "?",        # 英文问号
            ";",        # 英文分号
            " ",        # 空格
            "",         # 逐字符
        ]

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self._separators,
            length_function=len,
            is_separator_regex=False,
        )

        logger.info(
            "TextChunker 初始化 — chunk_size=%d, chunk_overlap=%d, separators=%d 级",
            self.chunk_size,
            self.chunk_overlap,
            len(self._separators),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def split(self, documents: List[Document]) -> List[Document]:
        """对 Document 列表进行切块。

        每个原始 Document 按 chunk_size/chunk_overlap 切分为
        多个小块，每块保留原 metadata 并追加块索引信息。

        Args:
            documents: 待切块的 Document 对象列表。

        Returns:
            切块后的 Document 对象列表。输入为空时返回空列表。
        """
        if not documents:
            logger.warning("输入 Document 列表为空，无数据可切分")
            return []

        # 统计信息
        total_chars_before = sum(len(doc.page_content) for doc in documents)
        logger.info(
            "开始切块 — %d 个 Document, 总计 %d 字符",
            len(documents),
            total_chars_before,
        )

        try:
            chunks = self._splitter.split_documents(documents)
        except Exception:
            logger.exception("切块过程中发生异常")
            return []

        # 为每个 chunk 补充元数据
        if self.add_chunk_metadata:
            total_chunks = len(chunks)
            for idx, chunk in enumerate(chunks):
                chunk.metadata.update({
                    "chunk_index": idx,
                    "chunk_total": total_chunks,
                })

        # 输出统计
        total_chars_after = sum(len(chunk.page_content) for chunk in chunks)
        avg_chunk_size = (
            total_chars_after / len(chunks) if chunks else 0
        )

        logger.info("切块完成 — 共产生 %d 个文本块", len(chunks))
        logger.info(
            "  平均块大小: %.0f 字符 | 总字符: %d → %d | 重叠: %d 字符",
            avg_chunk_size,
            total_chars_before,
            total_chars_after,
            self.chunk_overlap,
        )

        # 控制台友好输出
        print(f"\n{'='*50}")
        print(f"  文本切块结果")
        print(f"{'='*50}")
        print(f"  输入 Document 数:     {len(documents):>6}")
        print(f"  输出文本块数:         {len(chunks):>6}")
        print(f"  块大小 / 重叠:        {self.chunk_size} / {self.chunk_overlap}")
        print(f"  平均块大小:           {avg_chunk_size:>6.0f} 字符")
        print(f"  输入总字符:           {total_chars_before:>6}")
        print(f"  输出总字符 (含重叠):  {total_chars_after:>6}")
        print(f"{'='*50}\n")

        return chunks

    def split_single(self, document: Document) -> List[Document]:
        """对单个 Document 进行切块（便捷方法）。

        Args:
            document: 单个 Document 对象。

        Returns:
            切块后的 Document 列表。
        """
        return self.split([document])

    def split_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Document]:
        """对裸文本进行切块（便捷方法）。

        Args:
            text: 待切分的文本字符串。
            metadata: 可选的元数据字典。

        Returns:
            Document 对象列表。
        """
        doc = Document(page_content=text, metadata=metadata or {})
        return self.split_single(doc)

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------
    @property
    def config(self) -> Dict[str, Any]:
        """返回当前切块配置。"""
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "separators": self._separators,
            "add_chunk_metadata": self.add_chunk_metadata,
        }


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------
def chunk_documents(
    documents: List[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[Document]:
    """对 Document 列表进行切块（便捷函数）。

    Args:
        documents: 待切块的 Document 列表。
        chunk_size: 块大小，默认 500。
        chunk_overlap: 块重叠，默认 100。

    Returns:
        切块后的 Document 列表。

    Example:
        >>> from modules.pdf_loader import load_pdfs
        >>> from modules.chunker import chunk_documents
        >>> docs = load_pdfs("data/pdfs")
        >>> chunks = chunk_documents(docs)
        >>> len(chunks)
        128
    """
    chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return chunker.split(documents)


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.getLogger("modules.chunker").setLevel(logging.DEBUG)

    from modules.pdf_loader import load_pdfs

    print("=" * 60)
    print("文本切块模块 — 自检运行")
    print("=" * 60)

    # 加载 PDF
    docs = load_pdfs("data/pdfs")
    if not docs:
        print("\n⚠️  未找到任何 PDF 文件，使用模拟数据进行测试。\n")
        # 模拟一段中文文本用于测试
        sample_text = (
            "企业知识库RAG系统是一种结合检索增强生成技术的智能问答系统。"
            "它通过将企业内部的文档资料进行向量化处理，建立高效的检索索引。"
            "当用户提出问题时，系统首先从知识库中检索相关文档片段，"
            "然后将这些片段作为上下文提供给大语言模型，生成准确的回答。"
            "这种方式能够有效减少模型的幻觉问题，提高回答的可靠性。\n\n"
            "文本切块是RAG系统中的关键步骤。切块的大小直接影响检索效果："
            "块太大则检索精度下降，块太小则丢失上下文信息。"
            "通常推荐的块大小为500字符左右，重叠100字符可以保证语义连贯性。"
            "RecursiveCharacterTextSplitter通过递归方式按照段落、句子、"
            "短语的层级进行切分，能够最大程度保留文本的语义结构。"
        )
        docs = [Document(page_content=sample_text, metadata={"source": "demo"})]

    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=100)

    if chunks:
        print("前 3 个切块预览：\n")
        for i, chunk in enumerate(chunks[:3]):
            print(f"--- Chunk {i} (source={chunk.metadata.get('source', '?')}) ---")
            print(chunk.page_content[:120])
            print()
