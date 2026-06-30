"""
AABB Knowledge Base — Streamlit Cloud Demo
Features: RAG Q&A · File Upload & Index · Meeting Minutes Generator
Reference: rag-streamlit project
"""
import streamlit as st
import os
import io
import re
import uuid
import hashlib
import tempfile
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

import requests
import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.utils import embedding_functions

# ── Page Config ──
st.set_page_config(
    page_title="AABB 知识库 Demo",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Logging ──
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kb-demo")

# ═══════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════

# CherryIN API (from Streamlit secrets or env vars)
def _get_secret(key: str, default: str = "") -> str:
    """Get config from st.secrets first, then env var."""
    try:
        return st.secrets.get(key, os.getenv(key, default))
    except Exception:
        return os.getenv(key, default)

CHERRYIN_BASE_URL = _get_secret("CHERRYIN_BASE_URL", "https://open.cherryin.net/v1")
CHERRYIN_API_KEY = _get_secret("CHERRYIN_API_KEY", "")
CHERRYIN_LLM_MODEL = _get_secret("CHERRYIN_LLM_MODEL", "agent/deepseek-v4-flash")
CHERRYIN_EMBED_MODEL = _get_secret("CHERRYIN_EMBED_MODEL", "qwen/qwen3-embedding-4b")
DEMO_PASSWORD = _get_secret("DEMO_PASSWORD", "demo123")

# ChromaDB persistence directory
CHROMA_DIR = Path(__file__).parent / "chroma_db"
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════
# LLM & EMBEDDING CLIENTS
# ═══════════════════════════════════════════════════════════

def llm_chat(messages: List[Dict], temperature: float = 0.3, max_tokens: int = 2048) -> str:
    """Call CherryIN LLM (OpenAI-compatible API)."""
    if not CHERRYIN_API_KEY:
        return "⚠️ 请先在 Secrets 中配置 CHERRYIN_API_KEY"

    headers = {
        "Authorization": f"Bearer {CHERRYIN_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": CHERRYIN_LLM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    try:
        resp = requests.post(
            f"{CHERRYIN_BASE_URL}/chat/completions",
            headers=headers, json=payload, timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        return f"❌ LLM 调用失败: {e}"


def get_embedding(text: str) -> List[float]:
    """Get embedding vector for text via CherryIN API."""
    if not CHERRYIN_API_KEY:
        return []

    headers = {
        "Authorization": f"Bearer {CHERRYIN_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": CHERRYIN_EMBED_MODEL,
        "input": text,
    }
    try:
        resp = requests.post(
            f"{CHERRYIN_BASE_URL}/embeddings",
            headers=headers, json=payload, timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["data"][0]["embedding"]
    except Exception as e:
        logger.error(f"Embedding failed: {e}")
        return []


# ═══════════════════════════════════════════════════════════
# VECTOR STORE (ChromaDB)
# ═══════════════════════════════════════════════════════════

@st.cache_resource
def get_vector_store():
    """Initialize ChromaDB with persistence."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        collection = client.get_collection("kb_collection")
    except Exception:
        collection = client.create_collection(
            name="kb_collection",
            metadata={"hnsw:space": "cosine"},
        )
    return collection


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """Split text into overlapping chunks."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        # Try to break at sentence boundary
        if end < len(text):
            for sep in ["\n\n", "\n", "。", "！", "？", ". ", "! ", "? "]:
                last = chunk.rfind(sep)
                if last > chunk_size // 2:
                    end = start + last + len(sep)
                    break

        chunks.append(text[start:end].strip())
        start = end - overlap
    return [c for c in chunks if c]


def add_to_kb(doc_id: str, title: str, text: str) -> int:
    """Chunk and index text into ChromaDB. Returns number of chunks added."""
    collection = get_vector_store()
    chunks = chunk_text(text)

    if not chunks:
        return 0

    # Generate embeddings via API
    embeddings = []
    valid_chunks = []
    for chunk in chunks:
        emb = get_embedding(chunk)
        if emb:
            embeddings.append(emb)
            valid_chunks.append(chunk)

    if not valid_chunks:
        return 0

    ids = [f"{doc_id}_chunk_{i}" for i in range(len(valid_chunks))]
    metadatas = [{"doc_id": doc_id, "title": title, "chunk_idx": i} for i in range(len(valid_chunks))]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=valid_chunks,
        metadatas=metadatas,
    )
    return len(valid_chunks)


def search_kb(query: str, top_k: int = 5) -> List[Dict]:
    """Search knowledge base with embedding similarity."""
    collection = get_vector_store()
    if collection.count() == 0:
        return []

    query_emb = get_embedding(query)
    if not query_emb:
        return []

    results = collection.query(
        query_embeddings=[query_emb],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    docs = []
    if results["ids"] and results["ids"][0]:
        for i in range(len(results["ids"][0])):
            docs.append({
                "content": results["documents"][0][i],
                "title": results["metadatas"][0][i].get("title", ""),
                "doc_id": results["metadatas"][0][i].get("doc_id", ""),
                "score": round(1 - results["distances"][0][i], 4),
            })
    return docs


def get_kb_stats() -> Dict:
    """Get KB statistics."""
    collection = get_vector_store()
    try:
        return {"total_chunks": collection.count()}
    except Exception:
        return {"total_chunks": 0}


def delete_from_kb(doc_id: str):
    """Delete all chunks for a document."""
    collection = get_vector_store()
    try:
        # Find all chunk IDs for this doc
        results = collection.get(where={"doc_id": doc_id})
        if results["ids"]:
            collection.delete(ids=results["ids"])
    except Exception:
        pass

# ═══════════════════════════════════════════════════════════
# FILE PARSING
# ═══════════════════════════════════════════════════════════

def parse_file(file_bytes: bytes, filename: str) -> str:
    """Parse uploaded file to text."""
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        return _parse_pdf(file_bytes)
    elif suffix == ".docx":
        return _parse_docx(file_bytes)
    elif suffix in [".txt", ".md", ".json", ".yaml", ".yml", ".html", ".htm"]:
        return file_bytes.decode("utf-8", errors="replace")
    elif suffix in [".py", ".js", ".ts", ".sh", ".sql"]:
        return file_bytes.decode("utf-8", errors="replace")
    else:
        return f"[不支持的文件格式: {suffix}]"


def _parse_pdf(file_bytes: bytes) -> str:
    """Parse PDF to text."""
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        texts = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                texts.append(t)
        return "\n\n".join(texts)
    except Exception as e:
        return f"[PDF 解析失败: {e}]"


def _parse_docx(file_bytes: bytes) -> str:
    """Parse DOCX to text."""
    try:
        from docx import Document
        doc = Document(io.BytesIO(file_bytes))
        texts = [p.text for p in doc.paragraphs if p.text.strip()]
        # Also extract tables
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    texts.append(" | ".join(cells))
        return "\n\n".join(texts)
    except Exception as e:
        return f"[DOCX 解析失败: {e}]"

# ═══════════════════════════════════════════════════════════
# MEETING MINUTES
# ═══════════════════════════════════════════════════════════

MEETING_SUMMARY_PROMPT = """你是一位专业的会议纪要秘书。请根据以下会议内容，生成一份结构化的会议纪要。

要求：
1. **会议概览**：用 2-3 句话总结会议核心内容
2. **讨论要点**：列出 3-5 个主要讨论议题，每个议题附关键观点
3. **决策/结论**：列出会议达成的共识和决策
4. **行动计划**：以表格形式列出待办事项（负责人、任务、截止时间）
5. **待确认事项**：列出需要后续跟进或确认的问题

会议内容：
{content}

请用 Markdown 格式输出，确保层次分明、重点突出。"""


def generate_meeting_minutes(content: str) -> str:
    """Generate structured meeting minutes from raw content."""
    if not content.strip():
        return "⚠️ 请输入会议内容"

    prompt = MEETING_SUMMARY_PROMPT.format(content=content[:8000])
    messages = [
        {"role": "system", "content": "你是一位专业的会议纪要秘书，擅长从会议对话中提取关键信息并生成结构化纪要。"},
        {"role": "user", "content": prompt},
    ]
    return llm_chat(messages, temperature=0.3, max_tokens=4096)

# ═══════════════════════════════════════════════════════════
# AUTH
# ═══════════════════════════════════════════════════════════

def check_password() -> bool:
    """Simple password gate for demo deployment."""

    if "auth_ok" not in st.session_state:
        st.session_state.auth_ok = False

    if st.session_state.auth_ok:
        return True

    # Clean UI for login
    st.markdown(
        "<style>#MainMenu, footer, header {visibility: hidden;}</style>",
        unsafe_allow_html=True,
    )

    _, col, _ = st.columns([1, 1, 1])
    with col:
        st.markdown("## 🔐 Demo 演示登录")
        st.markdown("---")
        pwd = st.text_input("请输入演示密码", type="password", placeholder="demo123")
        if st.button("登录", type="primary", use_container_width=True):
            if pwd == DEMO_PASSWORD:
                st.session_state.auth_ok = True
                st.rerun()
            else:
                st.error("密码错误，请重试")
        st.markdown("---")
        st.caption(f"默认密码: `{DEMO_PASSWORD}` — 可在 Streamlit Secrets 中修改")

    return False

# ═══════════════════════════════════════════════════════════
# UI COMPONENTS
# ═══════════════════════════════════════════════════════════

def init_session():
    """Initialize session state."""
    defaults = {
        "messages": [],
        "pending_summary": None,
        "kb_docs": {},  # {doc_id: {"title": str, "chunks": int}}
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_qa_tab():
    """Q&A tab with RAG."""
    st.header("💬 知识问答")

    # Search mode
    use_kb = st.checkbox("🔍 使用知识库检索 (RAG)", value=True,
                          help="从已上传文档中检索相关上下文再回答")

    # Chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📚 参考来源"):
                    for s in msg["sources"]:
                        st.caption(f"**{s['title']}** (相关度: {s['score']})")
                        st.text(s["content"][:300] + ("..." if len(s["content"]) > 300 else ""))

    # Input
    if prompt := st.chat_input("输入你的问题..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_response = ""

            # RAG retrieval
            sources = []
            if use_kb:
                with st.spinner("🔍 检索知识库..."):
                    sources = search_kb(prompt, top_k=5)

            # Build context
            context = ""
            if sources:
                context = "\n\n".join([
                    f"[参考文档: {s['title']}]\n{s['content']}"
                    for s in sources[:3]
                ])

            # Build messages for LLM
            system_msg = "你是一个专业的知识助手。请基于提供的参考文档回答问题。如果文档内容不足以回答，请诚实说明。"
            if context:
                system_msg += f"\n\n参考文档：\n{context}"

            llm_messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": prompt},
            ]

            # Stream response (simulated)
            try:
                response = llm_chat(llm_messages, temperature=0.3, max_tokens=2048)
                placeholder.markdown(response)
                full_response = response
            except Exception as e:
                placeholder.error(f"请求失败: {e}")

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "sources": sources if sources else None,
            })

    # Sidebar: KB stats
    with st.sidebar:
        st.divider()
        stats = get_kb_stats()
        st.metric("知识库文档块", stats["total_chunks"])
        if st.button("🗑️ 清空对话", use_container_width=True):
            st.session_state.messages = []
            st.rerun()


def render_upload_tab():
    """File upload & management tab."""
    st.header("📄 文档上传与管理")

    # Upload
    st.subheader("上传新文档")
    uploaded_files = st.file_uploader(
        "选择文件",
        type=["pdf", "docx", "txt", "md", "json", "html", "py", "js", "ts", "yaml", "yml"],
        accept_multiple_files=True,
        help="支持 PDF、Word、文本文件等格式",
    )

    if uploaded_files:
        for f in uploaded_files:
            if st.button(f"📤 上传并索引: {f.name}", key=f"upload_{f.name}"):
                with st.spinner(f"处理中: {f.name}..."):
                    text = parse_file(f.getvalue(), f.name)
                    if text.startswith("["):
                        st.error(text)
                    else:
                        doc_id = hashlib.md5(f"{f.name}_{datetime.now().isoformat()}".encode()).hexdigest()[:12]
                        n = add_to_kb(doc_id, f.name, text)
                        if n > 0:
                            st.session_state.kb_docs[doc_id] = {"title": f.name, "chunks": n}
                            st.success(f"✅ {f.name} — 已索引 {n} 个文本块")
                        else:
                            st.error(f"❌ {f.name} — 索引失败（请检查 API 配置）")

    # Document list
    st.divider()
    st.subheader("已索引文档")

    if st.session_state.kb_docs:
        for doc_id, info in st.session_state.kb_docs.items():
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                st.write(f"📄 {info['title']}")
            with col2:
                st.caption(f"{info['chunks']} 块")
            with col3:
                if st.button("🗑️", key=f"del_{doc_id}"):
                    delete_from_kb(doc_id)
                    del st.session_state.kb_docs[doc_id]
                    st.rerun()
    else:
        st.info("暂无已索引文档，请上传文件")

    # Batch text input
    st.divider()
    st.subheader("📝 直接录入文本")
    with st.form("text_input_form", clear_on_submit=True):
        title = st.text_input("标题", placeholder="如：项目技术方案")
        content = st.text_area("文本内容", height=200, placeholder="粘贴需要索引的文本内容...")
        if st.form_submit_button("📥 录入知识库"):
            if title and content.strip():
                doc_id = hashlib.md5(f"{title}_{datetime.now().isoformat()}".encode()).hexdigest()[:12]
                n = add_to_kb(doc_id, title, content.strip())
                if n > 0:
                    st.session_state.kb_docs[doc_id] = {"title": title, "chunks": n}
                    st.success(f"✅ 已录入: {title}（{n} 个文本块）")
                else:
                    st.error("录入失败")
            else:
                st.error("标题和内容不能为空")


def render_meeting_tab():
    """Meeting minutes generator tab."""
    st.header("📋 会议纪要生成")

    st.markdown("粘贴会议录音转写稿或会议记录，AI 自动生成结构化会议纪要。")

    with st.form("meeting_form", clear_on_submit=True):
        meeting_title = st.text_input("会议标题", placeholder="如：项目周会 / 客户需求讨论")
        meeting_content = st.text_area(
            "会议内容",
            height=300,
            placeholder="粘贴会议录音转写结果或会议记录原文...\n\n格式示例：\n[00:05] 张三：今天我们讨论一下新版本上线计划...\n[00:15] 李四：目前的进度是后端已经完成80%...",
        )
        submitted = st.form_submit_button("🤖 生成会议纪要", type="primary", use_container_width=True)

        if submitted:
            if not meeting_content.strip():
                st.error("请输入会议内容")
            else:
                with st.spinner("正在分析会议内容，生成结构化纪要..."):
                    summary = generate_meeting_minutes(meeting_content)
                    st.session_state.pending_summary = {
                        "title": meeting_title or "未命名会议",
                        "content": summary,
                        "raw": meeting_content,
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    }
                    st.rerun()

    # Display pending summary
    pending = st.session_state.get("pending_summary")
    if pending:
        st.divider()
        st.subheader(f"📋 {pending['title']}")

        # Action buttons
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("🔄 重新生成", use_container_width=True):
                with st.spinner("重新生成中..."):
                    pending["content"] = generate_meeting_minutes(pending["raw"])
                    st.rerun()
        with col2:
            if st.button("📥 存入知识库", use_container_width=True):
                kb_text = f"【会议纪要】{pending['title']}\n时间：{pending['time']}\n\n{pending['content']}"
                doc_id = hashlib.md5(kb_text.encode()).hexdigest()[:12]
                n = add_to_kb(doc_id, pending['title'], kb_text)
                if n > 0:
                    st.session_state.kb_docs[doc_id] = {"title": f"📋 {pending['title']}", "chunks": n}
                    st.success("✅ 会议纪要已存入知识库，可在问答中检索")
                else:
                    st.error("存入失败")
        with col3:
            # Export as markdown
            md_content = f"# {pending['title']}\n\n**时间：** {pending['time']}\n\n{pending['content']}"
            st.download_button(
                "📥 下载 Markdown",
                md_content,
                file_name=f"{pending['title']}_{pending['time'].replace(' ', '_')}.md",
                mime="text/markdown",
                use_container_width=True,
            )

        st.markdown("---")
        st.markdown(pending["content"])


def render_settings_tab():
    """Settings & status tab."""
    st.header("⚙️ 系统设置")

    # API Status
    st.subheader("API 连接状态")
    col1, col2 = st.columns(2)
    with col1:
        if CHERRYIN_API_KEY:
            st.success(f"✅ LLM: `{CHERRYIN_LLM_MODEL}`")
        else:
            st.error("❌ LLM API Key 未配置")
    with col2:
        if CHERRYIN_API_KEY:
            st.success(f"✅ Embedding: `{CHERRYIN_EMBED_MODEL}`")
        else:
            st.error("❌ Embedding API Key 未配置")

    # KB Stats
    st.subheader("知识库统计")
    stats = get_kb_stats()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("文档块总数", stats["total_chunks"])
    with col2:
        st.metric("已索引文档", len(st.session_state.kb_docs))
    with col3:
        st.metric("对话轮次", len(st.session_state.messages) // 2)

    # Config instructions
    st.divider()
    st.subheader("📝 Streamlit Cloud 部署配置")
    st.markdown("""
    在 Streamlit Cloud 的 **Settings → Secrets** 中添加：

    ```toml
    # CherryIN API 配置
    CHERRYIN_BASE_URL = "https://open.cherryin.net/v1"
    CHERRYIN_API_KEY = "sk-your-api-key"
    CHERRYIN_LLM_MODEL = "agent/deepseek-v4-flash"
    CHERRYIN_EMBED_MODEL = "qwen/qwen3-embedding-4b"

    # Demo 登录密码
    DEMO_PASSWORD = "demo123"
    ```
    """)

    st.divider()
    st.subheader("关于")
    st.markdown("""
    **AABB 知识库 Demo** — 基于 Streamlit Cloud 部署

    功能：
    - 💬 RAG 知识问答（向量检索 + LLM 生成）
    - 📄 多格式文档上传与自动索引
    - 📋 会议纪要 AI 生成
    - 🔐 Demo 演示密码保护

    GitHub: 待关联
    """)


# ═══════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════

def main():
    init_session()

    # Auth gate
    if not check_password():
        st.stop()

    # Header
    col_left, col_right = st.columns([4, 1])
    with col_left:
        st.markdown("# 📚 AABB 知识库 Demo")
    with col_right:
        st.markdown("")
        st.markdown("")
        if st.button("🚪 退出"):
            st.session_state.auth_ok = False
            st.rerun()

    st.markdown("---")

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["💬 知识问答", "📄 文档管理", "📋 会议纪要", "⚙️ 设置"])

    with tab1:
        render_qa_tab()
    with tab2:
        render_upload_tab()
    with tab3:
        render_meeting_tab()
    with tab4:
        render_settings_tab()


if __name__ == "__main__":
    main()
