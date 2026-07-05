# Talk to Your Document

A document Q&A tool built with **LlamaIndex** (RAG indexing & retrieval) + **Streamlit** (frontend UI).

## Features
- Upload PDF / TXT / DOCX / MD documents (multiple files supported)
- Automatic chunking, embedding, and index construction (VectorStoreIndex)
- Multi-turn chat with conversation memory (ChatMemoryBuffer)
- Answers include source citations with similarity scores
- Adjustable chunk size, retrieval top-k, and model settings in the sidebar

## Installation

```bash
pip install -r requirements.txt
```

## Running the app

```bash
streamlit run app.py
```

Once started, open `http://localhost:8501` in your browser. Enter your OpenAI API Key in the sidebar, upload a document, and click "Build Index" to start asking questions.

## Ideas for further improvement
1. **Local models**: Swap `OpenAI` / `OpenAIEmbedding` for `llama-index-llms-ollama` plus a local embedding model to run fully offline — useful when data cannot leave your own infrastructure.
2. **Vector store**: Currently uses the in-memory `SimpleVectorStore`. For larger datasets, swap in Chroma / Qdrant / Milvus (`llama-index-vector-stores-xxx`).
3. **Multi-user / persistence**: Combine Streamlit's `st.session_state` with an external database to store different users' indexes and chat history.
4. **Retrieval strategy**: Switch to `chat_mode="condense_plus_context"`, which has the LLM rewrite the question using conversation history before retrieval — better at handling pronouns and follow-up questions.
5. **More file types**: LlamaIndex's `SimpleDirectoryReader` natively supports more formats (pptx, csv, OCR on images, etc.) — just install the relevant reader plugin.

## Project structure
```
talk-to-doc/
├── app.py              # Main Streamlit app
├── requirements.txt    # Dependencies
├── README.md
├── uploaded_files/      # Created at runtime, stores uploaded files
└── storage/             # Created at runtime, index persistence directory
```
