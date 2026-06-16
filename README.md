# 📚 企业知识库 RAG 问答系统

基于 **检索增强生成（RAG）** 架构的智能问答系统。上传企业 PDF 文档，一键构建知识库，用自然语言提问获取精准回答。

## 🏗️ 系统架构

```
┌─────────────┐    ┌──────────┐    ┌───────────┐    ┌──────────┐    ┌───────────┐
│  PDF 文档    │───▶│ 文本切块  │───▶│ 向量化    │───▶│ FAISS    │───▶│ RAG 问答  │
│  pdf_loader │    │ chunker  │    │ embedder  │    │ retriever│    │ qa_chain  │
└─────────────┘    └──────────┘    └───────────┘    └──────────┘    └───────────┘
     Step 1           Step 2          Step 3           Step 4          Step 5
```

| 步骤 | 模块 | 技术栈 | 说明 |
|------|------|--------|------|
| 1 | `pdf_loader.py` | PyMuPDF | PDF 解析，提取文本 |
| 2 | `chunker.py` | LangChain RecursiveCharacterTextSplitter | 500 字符/块，100 字符重叠 |
| 3 | `embedder.py` | BAAI/bge-small-zh-v1.5 | 中文优化，512 维向量 |
| 4 | `retriever.py` | FAISS IndexFlatIP | 余弦相似度检索，本地持久化 |
| 5 | `qa_chain.py` | Qwen (通义千问) API | 检索增强生成，来源引用 |

```
┌────────────────────────────────────────────────────────────┐
│                    Streamlit 前端 (app.py)                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌───────────┐  │
│  │ PDF 上传  │  │ 知识库构建│  │ 提问输入  │  │ 答案+来源 │  │
│  └──────────┘  └──────────┘  └──────────┘  └───────────┘  │
└────────────────────────────────────────────────────────────┘
```

## 🚀 快速开始

### 环境要求

- Python 3.10+
- macOS / Linux / Windows

### 安装

```bash
# 克隆项目
git clone <your-repo-url>
cd AIbot

# 安装依赖
pip install -r requirements.txt
```

### 配置

```bash
# 必需：阿里云 DashScope API Key（获取地址见下方）
export QWEN_API_KEY=sk-xxxxxxxxxxxxxxxx

# macOS 必需（避免 FAISS 与 PyTorch 的 OpenMP 冲突）
export KMP_DUPLICATE_LIB_OK=TRUE

# 可选：自定义 API 端点
export QWEN_BASE_URL=https://your-proxy.com/v1
```

> 🔑 **获取 API Key**：[阿里云 DashScope 控制台](https://dashscope.console.aliyun.com/apiKey) → 创建 API Key → 开通 Qwen 模型服务

### 启动

```bash
streamlit run app.py
```

浏览器访问 `http://localhost:8501`

## 📖 使用指南

### 第一步：上传 PDF

在左侧边栏上传企业文档（支持多文件同时上传）。

### 第二步：构建知识库

点击 **「🔨 构建/重建」** 按钮，系统自动执行：

1. 解析所有 PDF → 提取文本
2. 递归切分为 500 字符的文本块（100 字符重叠）
3. 使用 BGE-small-zh 模型向量化
4. 构建 FAISS 索引并持久化到 `data/vector_store/`

首次运行会下载 Embedding 模型（约 24MB），之后从缓存加载。

### 第三步：提问

在底部输入框输入问题，点击发送。系统会：

1. 将问题向量化
2. 在 FAISS 索引中检索最相关的 Top-K 个文本块
3. 将检索结果作为上下文提供给 Qwen 大模型
4. 返回带来源引用的答案

## 📁 项目结构

```
AIbot/
├── app.py                    # Streamlit 前端界面
├── requirements.txt          # Python 依赖清单
├── README.md                 # 本文件
├── data/
│   ├── pdfs/                 # 上传的 PDF 文件存储
│   └── vector_store/         # FAISS 索引持久化
│       ├── index.faiss       # 向量索引文件
│       └── documents.pkl     # 文档元数据
└── modules/
    ├── __init__.py
    ├── pdf_loader.py         # PDF 解析模块
    ├── chunker.py            # 文本切块模块
    ├── embedder.py           # Embedding 向量化模块
    ├── retriever.py          # FAISS 向量数据库模块
    └── qa_chain.py           # RAG 问答链模块
```

## 🔧 模块详解

### pdf_loader.py — PDF 解析

```python
from modules.pdf_loader import PDFLoader, load_pdfs

# 批量加载
docs = load_pdfs("data/pdfs")

# 或使用配置加载器
loader = PDFLoader("data/pdfs", recursive=True, password="encrypt_pass")
docs = loader.load()
```

**特性**：加密 PDF 支持、损坏文件跳过、纯图片页自动跳过、文档级元数据提取

### chunker.py — 文本切块

```python
from modules.chunker import TextChunker, chunk_documents

chunker = TextChunker(chunk_size=500, chunk_overlap=100)
chunks = chunker.split(documents)
```

**切块策略**：段落 (`\n\n`) → 换行 → 中文标点 → 英文标点 → 空格 → 逐字符

### embedder.py — 向量化

```python
from modules.embedder import Embedder, embed_documents

embedder = Embedder()  # 自动选择 CPU/CUDA/MPS
chunks = embedder.embed(chunks)

# 查询向量化（自动添加 BGE 指令前缀）
q_vec = embedder.embed_query("什么是RAG？")
```

**模型**：`BAAI/bge-small-zh-v1.5`，512 维，中文优化，L2 归一化

### retriever.py — 向量检索

```python
from modules.retriever import VectorStore, build_vector_store

# 构建索引
store = VectorStore(dim=512)
store.add_documents(chunks)
store.save("data/vector_store")

# 加载与检索
store = VectorStore.load("data/vector_store")
results = store.search(q_vec, k=5)

# 批量检索
batch_results = store.search_batch(query_matrix, k=3)
```

**索引类型**：`IndexFlatIP`（内积 = 余弦相似度），精确搜索

### qa_chain.py — 问答生成

```python
from modules.qa_chain import QAChat, ask_knowledge_base

# 方式一：完整问答
qa = QAChat(model_name="qwen-turbo")
result = qa.ask("什么是RAG？", store, embedder, k=5)

# 方式二：便捷函数
result = ask_knowledge_base("什么是RAG？", "data/vector_store")
```

**返回格式**：

```python
{
    "answer": "RAG（检索增强生成）是一种结合了信息检索与... [来源:1]",
    "sources": [
        {
            "file": "rag_intro.pdf",
            "page": 1,
            "score": 0.9523,
            "content": "原始文本内容...",
            "chunk_index": 0
        }
    ],
    "query": "什么是RAG？",
    "model": "qwen-turbo"
}
```

## ⚙️ 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| 模型 | `qwen-turbo` | 可选 `qwen-plus`、`qwen-max` |
| 块大小 | 500 | 每个文本块的最大字符数 |
| 块重叠 | 100 | 相邻文本块之间的重叠字符数 |
| Top-K | 5 | 检索返回的最大文档数 |
| 最低相似度 | 0.0 | 低于此阈值的文档被过滤 |

## 🖥️ 界面预览

启动后界面布局：

```
┌────────────┬─────────────────────────────────────────┐
│  侧边栏     │  主界面                                  │
│            │                                          │
│ ⚙️ 配置    │  📚 企业知识库 RAG 问答系统               │
│ 🔑 API Key │                                          │
│ 模型选择    │  🟢 知识库就绪 │ 5 文档/128 块 │ 🟢 API  │
│            │  ─────────────────────────────────       │
│ ✂️ 切块参数 │  👤 什么是RAG？                          │
│ 块大小:500 │  🤖 RAG是检索增强生成的缩写... [来源:1]   │
│ 重叠:100   │     📎 查看引用来源                       │
│            │  ─────────────────────────────────       │
│ 🔍 检索参数 │  💬 请输入您的问题...    [发送 ➤]        │
│ Top-K:5   │                                          │
│            │                                          │
│ 📄 PDF管理 │                                          │
│ [上传PDF]  │                                          │
│            │                                          │
│ 🏗️ 知识库  │                                          │
│ [🔨 构建]  │                                          │
└────────────┴─────────────────────────────────────────┘
```

## ❓ 常见问题

<details>
<summary><b>Q: 模型下载失败怎么办？</b></summary>

设置 HuggingFace 镜像：
```bash
export HF_ENDPOINT=https://hf-mirror.com
```
或手动下载模型后指定本地路径：
```python
from modules.embedder import Embedder
embedder = Embedder(model_name="/path/to/bge-small-zh-v1.5")
```
</details>

<details>
<summary><b>Q: 启动报错 OMP/OpenMP 相关错误？</b></summary>

设置环境变量：
```bash
export KMP_DUPLICATE_LIB_OK=TRUE
```
</details>

<details>
<summary><b>Q: 如何切换其他 LLM？</b></summary>

任何兼容 OpenAI API 的端点都可以使用，在侧边栏「API 端点」填入地址即可。例如：
- 本地模型：`http://localhost:8000/v1`
- 其他云服务：对应的兼容端点
</details>

<details>
<summary><b>Q: 知识库支持增量更新吗？</b></summary>

目前每次构建是全量重建。上传新 PDF 后点击「构建/重建」即可重建整个索引。
</details>

## 📄 License

MIT
