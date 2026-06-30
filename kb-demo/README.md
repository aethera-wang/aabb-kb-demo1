# AABB Knowledge Base Demo

> 基于 Streamlit Cloud 的轻量知识库 Demo — RAG 问答 · 文档管理 · 会议纪要生成

## 🚀 一键部署到 Streamlit Cloud

1. **Fork 此仓库** 到你的 GitHub 账号
2. 打开 [Streamlit Cloud](https://share.streamlit.io/)
3. 点击 **New app** → 选择此仓库 → 主文件路径填 `app.py`
4. 在 **Settings → Secrets** 中添加 API 配置（见下方）
5. 点击 **Deploy!**

## 🔑 Secrets 配置

在 Streamlit Cloud 的 App Settings → Secrets 中添加：

```toml
# CherryIN API 配置
CHERRYIN_BASE_URL = "https://open.cherryin.net/v1"
CHERRYIN_API_KEY = "sk-your-api-key-here"
CHERRYIN_LLM_MODEL = "agent/deepseek-v4-flash"
CHERRYIN_EMBED_MODEL = "qwen/qwen3-embedding-4b"

# Demo 登录密码
DEMO_PASSWORD = "demo123"
```

## 🏗️ 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## ✨ 功能

| 功能 | 说明 |
|------|------|
| 💬 知识问答 | 基于 RAG 的智能问答，先检索文档再生成回答 |
| 📄 文档管理 | 上传 PDF/Word/TXT/MD 文件，自动分块索引 |
| 📋 会议纪要 | 粘贴会议内容，AI 自动生成结构化纪要 |
| 🔐 密码保护 | Demo 演示环境密码登录 |

## 📁 项目结构

```
kb-demo/
├── app.py              # Streamlit 主应用
├── requirements.txt    # Python 依赖
├── .gitignore
├── chroma_db/          # 向量数据库（自动创建，不提交）
└── README.md
```

## 🛠️ 技术栈

- **框架**: Streamlit
- **向量数据库**: ChromaDB
- **LLM**: CherryIN API (DeepSeek V4 Flash)
- **Embedding**: CherryIN API (Qwen3 Embedding 4B)
- **文档解析**: PyPDF2, python-docx
