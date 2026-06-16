"""
FAISS 向量数据库与检索模块 — 企业知识库 RAG 项目第四步。

基于 FAISS 的 IndexFlatIP（内积 = 余弦相似度）构建向量索引，
支持本地持久化、重新加载和 Top-K 语义检索。

设计要点：
  - 使用 IndexFlatIP：BGE 向量经 L2 归一化后，内积等于余弦相似度
  - 双文件存储：index.faiss（向量索引）+ documents.pkl（文档元数据）
  - search() 返回带分数的 Document 列表，可直接拼接为 LLM 上下文

Usage:
    from modules.embedder import Embedder
    from modules.retriever import VectorStore

    embedder = Embedder()
    chunks = embedder.embed(chunks)

    store = VectorStore()
    store.add_documents(chunks)
    store.save("data/vector_store")

    # --- 后续会话 ---
    store = VectorStore.load("data/vector_store")
    q_vec = embedder.embed_query("什么是RAG？")
    results = store.search(q_vec, k=5)
"""

from __future__ import annotations

import logging
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from modules.pdf_loader import Document

try:
    import faiss
except ImportError:
    faiss = None
    _FAISS_AVAILABLE = False
else:
    _FAISS_AVAILABLE = True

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
# SearchResult
# ---------------------------------------------------------------------------
class SearchResult:
    """单条检索结果，包装 Document 与相似度分数。

    Attributes:
        document: 匹配的 Document 对象。
        score: 余弦相似度 [-1, 1]，越大越相关。
        rank: 排名（从 1 开始）。
    """

    __slots__ = ("document", "score", "rank")

    def __init__(self, document: Document, score: float, rank: int) -> None:
        self.document = document
        self.score = float(score)
        self.rank = rank

    def __repr__(self) -> str:
        src = self.document.metadata.get("source", "?")
        return (
            f"SearchResult(rank={self.rank}, score={self.score:.4f}, "
            f"source={src!r}, content={self.document.page_content[:50]!r}...)"
        )


# ---------------------------------------------------------------------------
# VectorStore
# ---------------------------------------------------------------------------
class VectorStore:
    """基于 FAISS IndexFlatIP 的向量存储与检索器。

    存储结构：
        data/vector_store/
        ├── index.faiss       # FAISS 二进制索引文件
        └── documents.pkl     # 文档元数据（pickle）

    Args:
        dim: 向量维度，默认 512（与 BGE-small-zh 一致）。
        index: 可注入外部 FAISS 索引（用于 load 场景）。
    """

    # 默认存储文件名
    INDEX_FILE = "index.faiss"
    DOCS_FILE = "documents.pkl"

    def __init__(
        self,
        dim: int = 512,
        *,
        index: Optional["faiss.Index"] = None,
    ) -> None:
        if not _FAISS_AVAILABLE:
            raise ImportError(
                "faiss 未安装。请执行: pip install faiss-cpu"
            )

        self._dim = dim
        self._documents: List[Document] = []

        if index is not None:
            self._index = index
            self._dim = index.d
        else:
            # IndexFlatIP: 内积索引，适用于 L2 归一化向量的余弦相似度搜索
            self._index = faiss.IndexFlatIP(dim)

        logger.info(
            "VectorStore 初始化 — 索引类型: %s, 维度: %d, 已有向量数: %d",
            type(self._index).__name__,
            self._dim,
            self._index.ntotal,
        )

    # ------------------------------------------------------------------
    # Public API — Write
    # ------------------------------------------------------------------
    def add_documents(self, documents: List[Document]) -> int:
        """将带 embedding 的 Document 添加到索引中。

        Args:
            documents: 已向量化的 Document 列表，
                       metadata["embedding"] 必须是 np.ndarray。

        Returns:
            本次新增的向量数量。

        Raises:
            ValueError: 向量维度不匹配，或缺少 embedding。
        """
        if not documents:
            logger.warning("add_documents: 输入为空")
            return 0

        vectors = self._extract_embeddings(documents)
        self._index.add(vectors)
        self._documents.extend(documents)

        logger.info(
            "add_documents — 新增 %d 条, 索引总量: %d",
            len(vectors),
            self._index.ntotal,
        )
        return len(vectors)

    def save(self, path: str) -> None:
        """将 FAISS 索引与文档元数据持久化到本地目录。

        Args:
            path: 存储目录路径，如 "data/vector_store"。
                  目录不存在时会自动创建。
        """
        store_dir = Path(path)
        store_dir.mkdir(parents=True, exist_ok=True)

        index_path = store_dir / self.INDEX_FILE
        docs_path = store_dir / self.DOCS_FILE

        t_start = time.perf_counter()

        # 写入 FAISS 索引
        faiss.write_index(self._index, str(index_path))
        logger.debug("索引已写入: %s (%.1f KB)", index_path, index_path.stat().st_size / 1024)

        # 写入文档元数据（pickle）
        with open(docs_path, "wb") as f:
            pickle.dump(self._documents, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.debug("文档已写入: %s (%.1f KB)", docs_path, docs_path.stat().st_size / 1024)

        t_elapsed = time.perf_counter() - t_start

        logger.info(
            "VectorStore 已保存到 %s — %d 条向量, 维度 %d, 耗时 %.2f 秒",
            store_dir,
            self._index.ntotal,
            self._dim,
            t_elapsed,
        )

        print(f"\n{'='*50}")
        print(f"  FAISS 索引已保存")
        print(f"{'='*50}")
        print(f"  路径:        {store_dir}")
        print(f"  向量总数:    {self._index.ntotal}")
        print(f"  向量维度:    {self._dim}")
        print(f"  索引类型:    {type(self._index).__name__}")
        print(f"{'='*50}\n")

    # ------------------------------------------------------------------
    # Public API — Read / Load
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: str) -> "VectorStore":
        """从本地目录加载 FAISS 索引与文档元数据。

        Args:
            path: 之前 save() 使用的目录路径。

        Returns:
            恢复的 VectorStore 实例。

        Raises:
            FileNotFoundError: 索引或文档文件缺失。
        """
        if not _FAISS_AVAILABLE:
            raise ImportError("faiss 未安装。请执行: pip install faiss-cpu")

        store_dir = Path(path)
        index_path = store_dir / cls.INDEX_FILE
        docs_path = store_dir / cls.DOCS_FILE

        missing = []
        if not index_path.exists():
            missing.append(str(index_path))
        if not docs_path.exists():
            missing.append(str(docs_path))
        if missing:
            raise FileNotFoundError(f"存储文件缺失: {missing}")

        t_start = time.perf_counter()

        # 加载 FAISS 索引
        index = faiss.read_index(str(index_path))
        logger.debug("索引已加载: %s", index_path)

        # 加载文档
        with open(docs_path, "rb") as f:
            documents = pickle.load(f)
        logger.debug("文档已加载: %s", docs_path)

        store = cls(dim=index.d, index=index)
        store._documents = documents

        t_elapsed = time.perf_counter() - t_start

        logger.info(
            "VectorStore 已加载 — %s, %d 条向量, 维度 %d, 耗时 %.2f 秒",
            store_dir,
            store.count,
            store._dim,
            t_elapsed,
        )
        return store

    def search(
        self,
        query_vector: np.ndarray,
        k: int = 5,
        *,
        min_score: Optional[float] = None,
    ) -> List[SearchResult]:
        """Top-K 语义检索。

        使用 FAISS 内积搜索，返回相似度最高的 k 个文档。

        Args:
            query_vector: 查询向量，shape=(dim,)。
            k: 返回结果数量。
            min_score: 最低相似度阈值（含），低于此值的结果将被过滤。

        Returns:
            SearchResult 列表，按相似度降序排列。
        """
        if self._index.ntotal == 0:
            logger.warning("索引为空，search 返回空列表")
            return []

        if k > self._index.ntotal:
            logger.debug("k=%d 超过索引总量 %d，截断为 %d", k, self._index.ntotal, self._index.ntotal)
            k = self._index.ntotal

        # 确保 query_vector 是 2D 且 dtype=float32
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        query_vector = query_vector.astype(np.float32)

        if query_vector.shape[1] != self._dim:
            raise ValueError(
                f"查询向量维度 {query_vector.shape[1]} 与索引维度 {self._dim} 不匹配"
            )

        t_start = time.perf_counter()
        scores, indices = self._index.search(query_vector, k)
        t_elapsed = time.perf_counter() - t_start

        results: List[SearchResult] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if idx == -1:
                # FAISS 用 -1 表示无结果填充
                continue
            if min_score is not None and score < min_score:
                continue
            results.append(
                SearchResult(
                    document=self._documents[idx],
                    score=score,
                    rank=rank,
                )
            )

        logger.info(
            "检索完成 — k=%d, 命中 %d 条, 最高分 %.4f, 耗时 %d ms",
            k,
            len(results),
            results[0].score if results else float("nan"),
            int(t_elapsed * 1000),
        )

        return results

    def search_batch(
        self,
        query_vectors: np.ndarray,
        k: int = 5,
    ) -> List[List[SearchResult]]:
        """批量检索（多个查询向量一次搜索）。

        Args:
            query_vectors: 查询向量矩阵，shape=(n_queries, dim)。
            k: 每个查询的返回数量。

        Returns:
            嵌套列表，外层对应每个查询。
        """
        if query_vectors.ndim == 1:
            query_vectors = query_vectors.reshape(1, -1)
        query_vectors = query_vectors.astype(np.float32)

        if query_vectors.shape[1] != self._dim:
            raise ValueError(
                f"查询向量维度 {query_vectors.shape[1]} 与索引维度 {self._dim} 不匹配"
            )

        scores_batch, indices_batch = self._index.search(query_vectors, k)
        all_results: List[List[SearchResult]] = []

        for scores, indices in zip(scores_batch, indices_batch):
            results: List[SearchResult] = []
            for rank, (idx, score) in enumerate(zip(indices, scores), start=1):
                if idx == -1:
                    continue
                results.append(
                    SearchResult(
                        document=self._documents[idx],
                        score=score,
                        rank=rank,
                    )
                )
            all_results.append(results)

        logger.info(
            "批量检索完成 — %d 个查询, k=%d, 总命中 %d 条",
            len(query_vectors),
            k,
            sum(len(r) for r in all_results),
        )
        return all_results

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def count(self) -> int:
        """索引中向量总数。"""
        return self._index.ntotal

    @property
    def dim(self) -> int:
        """向量维度。"""
        return self._dim

    @property
    def index_type(self) -> str:
        """FAISS 索引类型名称。"""
        return type(self._index).__name__

    @property
    def documents(self) -> List[Document]:
        """返回索引中所有 Document 的副本。"""
        return list(self._documents)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _extract_embeddings(self, documents: List[Document]) -> np.ndarray:
        """从 Document 列表中提取 embedding 并堆叠为矩阵。"""
        vectors: List[np.ndarray] = []
        for i, doc in enumerate(documents):
            emb = doc.metadata.get("embedding")
            if emb is None:
                raise ValueError(
                    f"Document[{i}] (source={doc.metadata.get('source', '?')}) "
                    f"缺少 embedding，请先调用 Embedder.embed()"
                )
            if emb.ndim == 1:
                emb = emb.reshape(1, -1)
            if emb.shape[1] != self._dim:
                raise ValueError(
                    f"Document[{i}] 向量维度 {emb.shape[1]} "
                    f"与索引维度 {self._dim} 不匹配"
                )
            vectors.append(emb)

        matrix = np.vstack(vectors).astype(np.float32)
        return matrix

    def __len__(self) -> int:
        return self._index.ntotal

    def __repr__(self) -> str:
        return (
            f"VectorStore(index={type(self._index).__name__}, "
            f"dim={self._dim}, ntotal={self._index.ntotal})"
        )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------
def build_vector_store(
    documents: List[Document],
    save_path: Optional[str] = None,
    dim: int = 512,
) -> VectorStore:
    """从带 embedding 的 Document 列表构建 VectorStore（便捷函数）。

    Args:
        documents: 已向量化的 Document 列表。
        save_path: 可选，构建后立即保存到的目录路径。
        dim: 向量维度。

    Returns:
        填充完毕的 VectorStore 实例。

    Example:
        >>> from modules.embedder import embed_documents
        >>> from modules.retriever import build_vector_store
        >>> chunks = embed_documents(chunks)
        >>> store = build_vector_store(chunks, save_path="data/vector_store")
        >>> store.count
        256
    """
    store = VectorStore(dim=dim)
    store.add_documents(documents)

    if save_path is not None:
        store.save(save_path)

    return store


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.getLogger("modules.retriever").setLevel(logging.DEBUG)

    print("=" * 60)
    print("FAISS 向量数据库模块 — 自检运行")
    print("=" * 60)

    # ---- 阶段 A: 模块接口检查（无需 Embedder） ----
    print("\n>>> 阶段 A: 模块接口验证")

    assert _FAISS_AVAILABLE, "faiss 未安装"
    print("  ✅ faiss 已安装")

    store = VectorStore(dim=512)
    assert store.count == 0
    assert store.dim == 512
    assert store.index_type == "IndexFlatIP"
    print(f"  ✅ 空索引创建成功: {store}")

    assert hasattr(VectorStore, "add_documents")
    assert hasattr(VectorStore, "save")
    assert hasattr(VectorStore, "load")
    assert hasattr(VectorStore, "search")
    assert hasattr(VectorStore, "search_batch")
    print("  ✅ API 完整: add_documents, save, load, search, search_batch")

    print(f"  ✅ build_vector_store 便捷函数可用")

    # ---- 阶段 B: 模拟数据功能测试 ----
    print("\n>>> 阶段 B: 模拟数据功能测试")

    # 构造 10 个随机归一化向量模拟 BGE 输出
    np.random.seed(42)
    dim = 512
    num_docs = 10
    vecs = np.random.randn(num_docs, dim).astype(np.float32)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)  # L2 归一化

    docs = [
        Document(
            page_content=f"这是第 {i} 段模拟文本，用于测试 FAISS 向量检索。",
            metadata={"source": f"doc_{i}.txt", "chunk_index": i, "embedding": vecs[i]},
        )
        for i in range(num_docs)
    ]

    # 构建索引
    store = VectorStore(dim=dim)
    n = store.add_documents(docs)
    assert n == num_docs, f"期望 {num_docs}, 实际 {n}"
    assert store.count == num_docs
    print(f"  ✅ 索引构建完成: {store.count} 条向量")

    # Top-K 检索
    query = vecs[3].copy()  # 用第 3 号向量作为查询
    results = store.search(query, k=3)
    assert len(results) == 3
    assert results[0].rank == 1
    assert results[0].score >= results[1].score >= results[2].score
    print(f"  ✅ Top-3 检索:")
    for r in results:
        print(f"      #{r.rank} score={r.score:.4f} | {r.document.page_content[:50]}")

    # 验证最高分是 doc_3（自身匹配）
    assert "第 3 段" in results[0].document.page_content, "自身检索失败"
    print(f"  ✅ 自身检索验证通过: 最高分命中 '第 3 段'")

    # 批量检索
    batch_results = store.search_batch(np.vstack([vecs[0], vecs[5]]), k=2)
    assert len(batch_results) == 2
    assert len(batch_results[0]) == 2
    print(f"  ✅ 批量检索: 2 个查询, 各返回 {len(batch_results[0])} 条")

    # 保存与加载
    print("\n>>> 阶段 C: 持久化与加载测试")

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_store")
        store.save(path)

        # 验证文件存在
        assert os.path.exists(os.path.join(path, "index.faiss"))
        assert os.path.exists(os.path.join(path, "documents.pkl"))
        print(f"  ✅ 文件已写入: index.faiss + documents.pkl")

        # 重新加载
        store2 = VectorStore.load(path)
        assert store2.count == num_docs
        assert store2.dim == dim
        print(f"  ✅ 重新加载成功: {store2}")

        # 验证检索结果一致
        results2 = store2.search(query, k=3)
        for r1, r2 in zip(results, results2):
            assert abs(r1.score - r2.score) < 1e-6, "加载后分数不一致"
            assert r1.document.page_content == r2.document.page_content
        print(f"  ✅ 加载后检索结果完全一致")

    # min_score 过滤
    print("\n>>> 阶段 D: 阈值过滤")
    filtered = store.search(query, k=10, min_score=0.5)
    print(f"  ✅ min_score=0.5 过滤后: {len(filtered)} 条 (原 10 条)")

    # 空索引边界
    empty_store = VectorStore(dim=dim)
    assert empty_store.search(query, k=3) == []
    print(f"  ✅ 空索引 search 返回空列表")

    print(f"\n{'='*50}")
    print(f"✅ FAISS 向量数据库模块 — 全部测试通过")
    print(f"{'='*50}")
