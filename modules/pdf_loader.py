"""
PDF 解析模块 — 企业知识库 RAG 项目第一步。

使用 PyMuPDF (fitz) 读取指定目录下的所有 PDF 文件，
提取文本内容，并返回统一的 Document 对象列表。

Usage:
    from modules.pdf_loader import PDFLoader

    loader = PDFLoader("data/pdfs")
    documents = loader.load()
    for doc in documents:
        print(doc.page_content[:200])
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF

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
# Document
# ---------------------------------------------------------------------------
@dataclass
class Document:
    """统一的文档对象，兼容 LangChain Document 接口。

    Attributes:
        page_content: 提取的文本内容。
        metadata: 文档元数据（来源文件、页码、总页数等）。
    """

    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        src = self.metadata.get("source", "unknown")
        page = self.metadata.get("page", "?")
        preview = self.page_content[:80].replace("\n", " ")
        return f"Document(source={src!r}, page={page}, content={preview!r}...)"


# ---------------------------------------------------------------------------
# PDFLoader
# ---------------------------------------------------------------------------
class PDFLoader:
    """从指定目录批量加载 PDF 文件，提取文本并返回 Document 列表。

    Args:
        directory: PDF 文件所在的目录路径，默认为 "data/pdfs"。
        recursive: 是否递归搜索子目录，默认 False。
        password: 用于加密 PDF 的解密密码（所有文件共用），默认 None。
        extract_metadata: 是否提取 PDF 文档级元数据（标题、作者等），默认 True。
    """

    SUPPORTED_SUFFIX = ".pdf"

    def __init__(
        self,
        directory: str = "data/pdfs",
        *,
        recursive: bool = False,
        password: Optional[str] = None,
        extract_metadata: bool = True,
    ) -> None:
        self.directory = Path(directory).resolve()
        self.recursive = recursive
        self.password = password
        self.extract_metadata = extract_metadata

        logger.info(
            "PDFLoader 初始化 — 目录: %s, 递归: %s, 提取元数据: %s",
            self.directory,
            self.recursive,
            self.extract_metadata,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def load(self) -> List[Document]:
        """加载目录下所有 PDF 文件，返回 Document 列表。

        Returns:
            Document 对象列表。如果目录不存在或没有有效 PDF，返回空列表。

        Raises:
            FileNotFoundError: 指定目录不存在。
        """
        if not self.directory.exists():
            msg = f"目录不存在: {self.directory}"
            logger.error(msg)
            raise FileNotFoundError(msg)

        if not self.directory.is_dir():
            msg = f"路径不是目录: {self.directory}"
            logger.error(msg)
            raise NotADirectoryError(msg)

        pdf_paths = self._collect_pdf_paths()
        if not pdf_paths:
            logger.warning("在 %s 中未找到任何 PDF 文件", self.directory)
            return []

        logger.info("共发现 %d 个 PDF 文件，开始解析...", len(pdf_paths))

        all_documents: List[Document] = []
        success_count = 0
        fail_count = 0

        for pdf_path in pdf_paths:
            try:
                docs = self._extract_from_pdf(pdf_path)
                if docs:
                    all_documents.extend(docs)
                    success_count += 1
                    logger.info(
                        "✓ %s — %d 页, %d 个 Document 对象",
                        pdf_path.name,
                        len(docs),
                        len(docs),
                    )
                else:
                    fail_count += 1
                    logger.warning("✗ %s — 未提取到任何文本内容", pdf_path.name)
            except Exception:
                fail_count += 1
                logger.exception("✗ %s — 解析失败", pdf_path.name)

        logger.info(
            "PDF 解析完成 — 成功: %d, 失败: %d, 共产生 %d 个 Document",
            success_count,
            fail_count,
            len(all_documents),
        )
        return all_documents

    def load_file(self, file_path: str) -> List[Document]:
        """加载单个 PDF 文件。

        Args:
            file_path: PDF 文件的绝对或相对路径。

        Returns:
            Document 对象列表。
        """
        path = Path(file_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")
        if path.suffix.lower() != self.SUPPORTED_SUFFIX:
            raise ValueError(f"不支持的文件类型: {path.suffix}，仅支持 {self.SUPPORTED_SUFFIX}")
        return self._extract_from_pdf(path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _collect_pdf_paths(self) -> List[Path]:
        """收集目录下所有 PDF 文件路径，按文件名排序以便稳定输出。"""
        glob_pattern = f"**/*{self.SUPPORTED_SUFFIX}" if self.recursive else f"*{self.SUPPORTED_SUFFIX}"
        paths = sorted(
            p for p in self.directory.glob(glob_pattern)
            if p.is_file() and p.suffix.lower() == self.SUPPORTED_SUFFIX
        )
        logger.debug("收集到 %d 个 PDF 路径", len(paths))
        return paths

    def _extract_from_pdf(self, pdf_path: Path) -> List[Document]:
        """从单个 PDF 文件中提取所有页面的文本。

        每页生成一个独立的 Document 对象，便于后续按页检索和引用。
        """
        documents: List[Document] = []
        doc_handle: Optional[fitz.Document] = None

        try:
            # 打开 PDF
            doc_handle = fitz.open(str(pdf_path))

            # 处理加密 PDF
            if doc_handle.is_encrypted:
                if self.password is None:
                    logger.warning(
                        "%s 是加密 PDF 且未提供密码，跳过", pdf_path.name
                    )
                    return documents
                auth_ok = doc_handle.authenticate(self.password)
                if not auth_ok:
                    logger.error("%s — 密码错误，无法解密", pdf_path.name)
                    return documents
                logger.info("%s — 已使用密码解密", pdf_path.name)

            # 提取文档级元数据
            doc_metadata: Dict[str, Any] = {}
            if self.extract_metadata:
                doc_metadata = dict(doc_handle.metadata or {})
                # 过滤掉值为 None 或空字符串的字段
                doc_metadata = {k: v for k, v in doc_metadata.items() if v}

            total_pages = len(doc_handle)

            if total_pages == 0:
                logger.warning("%s — PDF 没有页面", pdf_path.name)
                return documents

            # 逐页提取文本
            for page_index in range(total_pages):
                try:
                    page = doc_handle[page_index]
                    text = page.get_text(sort=True)  # sort=True 保证阅读顺序

                    if not text or not text.strip():
                        # 可能是纯图片页面，跳过空页
                        logger.debug(
                            "%s 第 %d 页 — 无文本内容（可能为纯图片）",
                            pdf_path.name,
                            page_index + 1,
                        )
                        continue

                    metadata: Dict[str, Any] = {
                        "source": str(pdf_path),
                        "file_name": pdf_path.name,
                        "page": page_index + 1,          # 1-indexed
                        "page_zero_indexed": page_index,  # 0-indexed
                        "total_pages": total_pages,
                    }
                    # 合并文档级元数据（不覆盖基础字段）
                    for k, v in doc_metadata.items():
                        if k not in metadata:
                            metadata[k] = v

                    documents.append(
                        Document(
                            page_content=text.strip(),
                            metadata=metadata,
                        )
                    )

                    logger.debug(
                        "%s 第 %d/%d 页 — %d 字符",
                        pdf_path.name,
                        page_index + 1,
                        total_pages,
                        len(text),
                    )

                except Exception:
                    logger.exception(
                        "%s 第 %d 页 — 提取文本时出错",
                        pdf_path.name,
                        page_index + 1,
                    )

        except fitz.FileDataError:
            logger.exception("%s — 文件已损坏或格式无效", pdf_path.name)
        except fitz.FileNotFoundError:
            logger.exception("%s — 文件无法读取", pdf_path.name)
        except Exception:
            logger.exception("%s — 解析时发生未预期错误", pdf_path.name)
        finally:
            if doc_handle is not None:
                try:
                    doc_handle.close()
                except Exception:
                    logger.debug("%s — 关闭文件句柄时出错", pdf_path.name)

        return documents


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------
def load_pdfs(
    directory: str = "data/pdfs",
    *,
    recursive: bool = False,
    password: Optional[str] = None,
) -> List[Document]:
    """加载指定目录下所有 PDF 并返回 Document 列表（便捷函数）。

    Args:
        directory: PDF 文件目录。
        recursive: 是否递归搜索子目录。
        password: 加密 PDF 的密码。

    Returns:
        Document 对象列表。

    Example:
        >>> docs = load_pdfs("data/pdfs")
        >>> len(docs)
        42
    """
    loader = PDFLoader(
        directory,
        recursive=recursive,
        password=password,
    )
    return loader.load()


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # 将日志级别设为 DEBUG 以查看详细信息
    logging.getLogger("modules.pdf_loader").setLevel(logging.DEBUG)

    print("=" * 60)
    print("PDF 解析模块 — 自检运行")
    print("=" * 60)

    docs = load_pdfs("data/pdfs")

    if not docs:
        print("\n⚠️  未找到任何 PDF 文件。请将 PDF 放入 data/pdfs/ 目录后重试。")
    else:
        print(f"\n✅ 成功加载 {len(docs)} 个 Document 对象\n")
        for i, doc in enumerate(docs[:5]):
            print(f"[{i}] {doc}")
        if len(docs) > 5:
            print(f"... 以及另外 {len(docs) - 5} 个 Document")
