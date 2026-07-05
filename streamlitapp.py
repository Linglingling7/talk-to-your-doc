"""
Talk to Your Document
Backend: LlamaIndex (vector index + RAG Q&A)
Frontend: Streamlit
"""

import os
import shutil
from pathlib import Path

import streamlit as st

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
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

    # Fix #5: offer to reload a previously persisted index without re-uploading
    if os.path.exists(PERSIST_DIR) and not st.session_state.index_built:
        if st.button("♻️ Load Existing Index", use_container_width=True):
            if not api_key:
                st.error("Please enter your OpenAI API Key first")
                st.stop()
            try:
                with st.spinner("Loading existing index..."):
                    llm = OpenAI(model=llm_model, api_key=api_key, temperature=0.1)
                    embed_model = OpenAIEmbedding(model=embed_model_name, api_key=api_key)

                    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
                    index = load_index_from_storage(storage_context, embed_model=embed_model)

                    memory = ChatMemoryBuffer.from_defaults(token_limit=4000)
                    chat_engine = index.as_chat_engine(
                        chat_mode="context",
                        memory=memory,
                        similarity_top_k=top_k,
                        llm=llm,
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
                st.success("Existing index loaded!")
            except Exception as e:
                st.error(f"Failed to load existing index: {e}")

    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        if st.session_state.chat_engine is not None:
            st.session_state.chat_engine.reset()


# ----------------------------------------------------------------------------
# Build the index
# ----------------------------------------------------------------------------
def build_index(files):
    if not api_key:
        st.error("Please enter your OpenAI API Key in the sidebar first")
        st.stop()

    try:
        # Fix #2: build LLM/embedding objects explicitly instead of mutating
        # the global Settings singleton (which is unsafe with multiple
        # concurrent users on a shared deployment).
        llm = OpenAI(model=llm_model, api_key=api_key, temperature=0.1)
        embed_model = OpenAIEmbedding(model=embed_model_name, api_key=api_key)

        # Save uploaded files to a local temp folder
        if os.path.exists(UPLOAD_DIR):
            shutil.rmtree(UPLOAD_DIR)
        os.makedirs(UPLOAD_DIR, exist_ok=True)

        for f in files:
            # Fix #4: sanitize filename before writing to disk
            safe_name = Path(f.name).name
            with open(os.path.join(UPLOAD_DIR, safe_name), "wb") as out:
                out.write(f.getbuffer())

        with st.spinner("Parsing documents and building the vector index..."):
            documents = SimpleDirectoryReader(UPLOAD_DIR).load_data()

            # apply chunk size/overlap explicitly via node parser at build time
            from llama_index.core.node_parser import SentenceSplitter
            splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            index = VectorStoreIndex.from_documents(
                documents,
                embed_model=embed_model,
                transformations=[splitter],
            )

            # Persist to disk so it can be reloaded later
            if os.path.exists(PERSIST_DIR):
                shutil.rmtree(PERSIST_DIR)
            index.storage_context.persist(persist_dir=PERSIST_DIR)

        memory = ChatMemoryBuffer.from_defaults(token_limit=4000)
        chat_engine = index.as_chat_engine(
            chat_mode="context",  # retrieve context every turn and feed it into the prompt
            memory=memory,
            similarity_top_k=top_k,
            llm=llm,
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

    except Exception as e:
        # Fix #1: surface a readable error instead of an unhandled traceback
        st.error(f"Failed to build index: {e}")
        return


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
            full_text = ""
            try:
                # Fix #1: wrap the streaming call so a network/API error
                # doesn't crash the whole app with a raw traceback
                response = st.session_state.chat_engine.stream_chat(user_input)
                for token in response.response_gen:
                    full_text += token
                    placeholder.markdown(full_text + "▌")
                placeholder.markdown(full_text)

                # Show source citations
                if response.source_nodes:
                    with st.expander("📎 Sources"):
                        for i, node in enumerate(response.source_nodes, 1):
                            fname = node.node.metadata.get("file_name", "Unknown file")
                            # Fix #3: node.score can be None depending on retriever
                            score_str = f"{node.score:.3f}" if node.score is not None else "N/A"
                            st.markdown(f"**[{i}] {fname}** (similarity: {score_str})")
                            st.text(node.node.text[:300] + "...")

            except Exception as e:
                full_text = f"⚠️ Something went wrong while generating the answer: {e}"
                placeholder.markdown(full_text)

        st.session_state.messages.append({"role": "assistant", "content": full_text})