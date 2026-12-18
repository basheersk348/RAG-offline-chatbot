"""Streamlit UI for the RAG-based College Information Chatbot."""

import streamlit as st

from rag_utils import (
    OLLAMA_MODEL_NAME,
    check_ollama_status,
    clear_knowledge_base,
    generate_answer,
    get_chroma_client,
    get_chroma_collection,
    get_indexed_documents,
    load_embedding_model,
    process_and_store_pdfs,
    search_similar_chunks,
)

st.set_page_config(
    page_title="College Information Chatbot",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def cached_embedding_model():
    """Load the SentenceTransformer model once and reuse it across reruns."""
    return load_embedding_model()


@st.cache_resource
def cached_chroma_client():
    """Create a persistent ChromaDB client once across reruns."""
    return get_chroma_client()


def format_sources(chunks: list[dict]) -> list[str]:
    """Return unique 'filename (Page X)' source labels in retrieval order."""
    seen: set[tuple[str, int | str]] = set()
    labels: list[str] = []
    for chunk in chunks:
        key = (chunk["source"], chunk["page"])
        if key not in seen:
            seen.add(key)
            labels.append(f"`{chunk['source']}` (Page {chunk['page']})")
    return labels


def render_assistant_sources(sources: list[str], chunks: list[dict]) -> None:
    """Display the source filenames, page numbers, and optional text excerpts."""
    if sources:
        st.markdown("**Sources:** " + ", ".join(sources))
    if chunks:
        with st.expander("View retrieved PDF excerpts"):
            for chunk in chunks:
                st.markdown(f"**{chunk['source']} — Page {chunk['page']}**")
                st.caption(chunk["text"])


def main() -> None:
    st.title("🎓 College Information Chatbot")
    st.caption(
        "Upload college PDFs (brochures, handbooks, syllabi, fee notices) and ask questions. "
        "Answers are generated strictly from your uploaded documents using Gemma 3 1B."
    )

    # Initialize shared resources and chat history.
    embedding_model = cached_embedding_model()
    chroma_client = cached_chroma_client()
    collection = get_chroma_collection(chroma_client)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # ---------------- Sidebar: PDF Upload & Document Processing ----------------
    with st.sidebar:
        st.header("📄 Upload & Process PDFs")

        uploaded_files = st.file_uploader(
            "Choose college PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if st.button("Process & Index PDFs", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one PDF file first.")
            else:
                with st.spinner("Extracting text, chunking, and storing embeddings..."):
                    stats = process_and_store_pdfs(
                        uploaded_files=uploaded_files,
                        collection=collection,
                        embedding_model=embedding_model,
                    )

                if stats["files_processed"] > 0:
                    st.success(
                        f"Indexed {stats['files_processed']} PDF(s): "
                        f"{stats['pages_extracted']} page(s), {stats['chunks_stored']} chunk(s) stored."
                    )
                if stats["empty_files"]:
                    st.warning(
                        "No selectable text was found in: " + ", ".join(stats["empty_files"])
                    )

        st.divider()
        st.subheader("📚 Indexed Documents")
        indexed_docs = get_indexed_documents(collection)
        if indexed_docs:
            for filename, chunk_count in indexed_docs.items():
                st.write(f"- **{filename}** ({chunk_count} chunks)")
        else:
            st.info("No documents indexed yet. Upload PDFs above to get started.")

        if indexed_docs and st.button("Clear Knowledge Base", use_container_width=True):
            collection = clear_knowledge_base(chroma_client)
            st.session_state.messages = []
            st.success("Knowledge base cleared.")
            st.rerun()

        st.divider()
        st.subheader("🤖 Model Status")
        is_running, has_model, status_msg = check_ollama_status(OLLAMA_MODEL_NAME)
        if is_running and has_model:
            st.success(status_msg)
        elif is_running:
            st.warning(status_msg)
        else:
            st.error(status_msg)

    # ---------------- Main Area: Chat Section ----------------
    st.subheader("💬 Ask a Question")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_assistant_sources(
                    message.get("sources", []),
                    message.get("chunks", []),
                )

    question = st.chat_input("Ask something about your uploaded college PDFs...")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if collection.count() == 0:
                reply = "Please upload and process at least one PDF document in the sidebar before asking questions."
                st.warning(reply)
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "sources": [], "chunks": []}
                )
            else:
                with st.spinner("Searching documents and generating answer..."):
                    retrieved_chunks = search_similar_chunks(
                        query=question,
                        collection=collection,
                        embedding_model=embedding_model,
                        top_k=4,
                    )
                    try:
                        answer = generate_answer(
                            question=question,
                            retrieved_chunks=retrieved_chunks,
                            model_name=OLLAMA_MODEL_NAME,
                        )
                        sources = format_sources(retrieved_chunks)
                        st.markdown(answer)
                        render_assistant_sources(sources, retrieved_chunks)
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": sources,
                                "chunks": retrieved_chunks,
                            }
                        )
                    except Exception as exc:
                        error_msg = (
                            f"Could not generate an answer with Ollama (`{OLLAMA_MODEL_NAME}`). "
                            f"Make sure Ollama is running and the model is pulled (`ollama pull {OLLAMA_MODEL_NAME}`).\n\n"
                            f"Error details: `{exc}`"
                        )
                        st.error(error_msg)
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": error_msg,
                                "sources": [],
                                "chunks": [],
                            }
                        )


if __name__ == "__main__":
    main()
