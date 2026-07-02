# Talk to Your Document

基于 **LlamaIndex**（RAG 索引 & 问答）+ **Streamlit**（前端交互）的文档问答小工具。

## 功能
- 支持上传 PDF / TXT / DOCX / MD 文档（多文件）
- 自动切分、向量化并构建索引（VectorStoreIndex）
- 基于聊天记忆的多轮问答（ChatMemoryBuffer）
- 回答附带引用来源片段和相似度分数
- 可在侧边栏调整 chunk size、检索 top-k、模型等参数

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
streamlit run app.py
```

启动后在浏览器打开 `http://localhost:8501`，在左侧栏填入 OpenAI API Key，上传文档并点击「构建索引」即可开始提问。

## 后续可扩展方向
1. **本地模型**：把 `OpenAI` / `OpenAIEmbedding` 换成 `llama-index-llms-ollama` + 本地 embedding，实现完全离线运行。
2. **向量库**：默认使用内存版 SimpleVectorStore，数据量大时可换成 Chroma / Qdrant / Milvus（`llama-index-vector-stores-xxx`）。
3. **多用户/持久化会话**：结合 Streamlit 的 `st.session_state` 与外部数据库保存不同用户的索引和对话记录。
4. **检索策略**：可以换成 `chat_mode="condense_plus_context"`，先用 LLM 改写问题再检索，处理指代消解更好。
5. **文件类型扩展**：LlamaIndex 的 `SimpleDirectoryReader` 天然支持更多格式（pptx、csv、图片 OCR 等），按需加装 reader 插件。

## 目录结构
```
talk-to-doc/
├── app.py              # Streamlit 主程序
├── requirements.txt    # 依赖
├── README.md
├── uploaded_files/      # 运行时生成，存放上传文件
└── storage/             # 运行时生成，索引持久化目录
```
