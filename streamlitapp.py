"""
Talk to Your Document
Backend: LlamaIndex (vector index + RAG Q&A)
Frontend: Streamlit
"""

import os
import shutil

import streamlit as st

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
)
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# ----------------------------------------------------------------------------
# Basic config
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Talk to Your Document", page_icon="📄", layout="wide")

PERSIST_DIR = "./storage"        # index persistence directory
UPLOAD_DIR = "./uploaded_files"  # where uploaded files are saved

if "chat_engine" not in st.session_state:
    st.session_state.chat_engine = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "index_built" not in st.session_state:
    st.session_state.index_built = False


# ----------------------------------------------------------------------------
# Sidebar: API key, model settings, file upload
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    api_key = st.text_input("OpenAI API Key", type="password", value=os.environ.get("OPENAI_API_KEY", ""))

    llm_model = st.selectbox("Chat model", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"], index=0)
    embed_model_name = st.selectbox("Embedding model", ["text-embedding-3-small", "text-embedding-3-large"], index=0)

    chunk_size = st.slider("Chunk size", 256, 2048, 512, step=128)
    chunk_overlap = st.slider("Chunk overlap", 0, 200, 50, step=10)
    top_k = st.slider("Retrieval top-k", 1, 10, 3)



    st.divider()
    uploaded_files = st.file_uploader(
        "Upload documents (PDF / TXT / DOCX / MD)",
        type=["pdf", "txt", "docx", "md"],
        accept_multiple_files=True,
    )

    build_btn = st.button("🔨 Build / Rebuild Index", use_container_width=True)

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        if st.session_state.chat_engine is not None:
            st.session_state.chat_engine.reset()


# 

# ----------------------------------------------------------------------------
# Build the index
# ----------------------------------------------------------------------------
def build_index(files):
    if not api_key:
        st.error("Please enter your OpenAI API Key in the sidebar first")
        st.stop()

    # Configure global LLM / embedding model
    Settings.llm = OpenAI(model=llm_model, api_key=api_key, temperature=0.1)
    Settings.embed_model = OpenAIEmbedding(model=embed_model_name, api_key=api_key)
    Settings.chunk_size = chunk_size
    Settings.chunk_overlap = chunk_overlap

    # Save uploaded files to a local temp folder
    if os.path.exists(UPLOAD_DIR):
        shutil.rmtree(UPLOAD_DIR)
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    for f in files:
        with open(os.path.join(UPLOAD_DIR, f.name), "wb") as out:
            out.write(f.getbuffer())

    with st.spinner("Parsing documents and building the vector index..."):
        documents = SimpleDirectoryReader(UPLOAD_DIR).load_data()
        index = VectorStoreIndex.from_documents(documents)

        # Persist to disk so it can be reloaded later (optional)
        if os.path.exists(PERSIST_DIR):
            shutil.rmtree(PERSIST_DIR)
        index.storage_context.persist(persist_dir=PERSIST_DIR)

    memory = ChatMemoryBuffer.from_defaults(token_limit=4000)
    chat_engine = index.as_chat_engine(
        chat_mode="context",  # retrieve context every turn and feed it into the prompt
        memory=memory,
        similarity_top_k=top_k,
        system_prompt=(
            "You are a document Q&A assistant. Answer the user's question using "
            "ONLY the provided context. If the context does not contain relevant "
            "information, honestly say you don't know instead of making things up. "
            "Keep answers concise and accurate."
        ),
    )

    st.session_state.chat_engine = chat_engine
    st.session_state.index_built = True
    st.session_state.messages = []
    st.success(f"Index built successfully! Processed {len(documents)} document chunk(s).")


if build_btn:
    if not uploaded_files:
        st.warning("Please upload at least one document first")
    else:
        build_index(uploaded_files)


# ----------------------------------------------------------------------------
# Main area: chat
# ----------------------------------------------------------------------------
st.title("📄 Talk to Your Document")
st.caption("Upload a document → build the index → start asking questions (LlamaIndex + Streamlit)")

if not st.session_state.index_built:
    st.info("👈 Upload a document in the sidebar and click 'Build Index' to get started")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask your document something...")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            response = st.session_state.chat_engine.stream_chat(user_input)
            full_text = ""
            for token in response.response_gen:
                full_text += token
                placeholder.markdown(full_text + "▌")
            placeholder.markdown(full_text)

            # Show source citations
            if response.source_nodes:
                with st.expander("📎 Sources"):
                    for i, node in enumerate(response.source_nodes, 1):
                        fname = node.node.metadata.get("file_name", "Unknown file")
                        st.markdown(f"**[{i}] {fname}** (similarity: {node.score:.3f})")
                        st.text(node.node.text[:300] + "...")

        st.session_state.messages.append({"role": "assistant", "content": full_text})