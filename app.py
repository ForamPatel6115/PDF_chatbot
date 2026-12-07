
import os
import tempfile
import streamlit as st

from typing import List

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from langchain_community.vectorstores import FAISS

from langchain_huggingface import (
    HuggingFaceEmbeddings,
    HuggingFacePipeline
)

from transformers import pipeline


# --------------------------------------------------
# Load Environment Variables
# --------------------------------------------------

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "huggingface")

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "microsoft/Phi-3-mini-4k-instruct"
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 3


# --------------------------------------------------
# PDF Processing
# --------------------------------------------------
file_path = "python_basic_questions_answers.pdf"
def load_and_split_pdf(file_path: str) -> List[Document]:

    """Load PDF and split it into chunks."""

    loader = PyPDFLoader(file_path)

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(documents)

    return chunks


# --------------------------------------------------
# Hugging Face Embeddings
# --------------------------------------------------

@st.cache_resource
def get_embeddings():

    """Load local Hugging Face embedding model."""

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True
        }
    )


# --------------------------------------------------
# Hugging Face LLM
# --------------------------------------------------

@st.cache_resource
def get_llm():

    text_generation = pipeline(
        "text-generation",
        model=LLM_MODEL,
        tokenizer=LLM_MODEL,
        max_new_tokens=120,
        do_sample=False,
        repetition_penalty=1.15,
        return_full_text=False,
        device=-1
    )

    return HuggingFacePipeline(
        pipeline=text_generation
    )


# --------------------------------------------------
# Format Retrieved Documents
# --------------------------------------------------

def format_docs(docs: List[Document]) -> str:

    """Format retrieved PDF chunks with page numbers."""

    formatted_docs = []

    for doc in docs:

        page_number = doc.metadata.get("page", 0) + 1

        content = doc.page_content.strip()

        formatted_docs.append(
            f"[Page {page_number}]\n{content}"
        )

    return "\n\n".join(formatted_docs)


# --------------------------------------------------
# RAG Chain
# --------------------------------------------------


def create_rag_chain(vectorstore: FAISS):

    """Create concise PDF question-answering RAG chain."""

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are a question-answering assistant.

Answer the user's question directly.

RULES:

1. Understand what the user is specifically asking.
2. Use the PDF context if it contains relevant information.
3. If the PDF does not contain enough information,
   use your general knowledge to complete the answer.
4. Never say that information is unavailable.
5. Do not summarize the PDF.
6. Do not list unrelated topics from the PDF.
7. Do not include information that is unrelated
   to the user's question.
8. Keep the answer concise, normally 2-4 sentences.
9. For definition questions, provide only the definition
   and important details.
10. For list questions, provide only the requested list.
11. Do not repeat the question.
12. Do not generate follow-up questions.
13. Do not generate suggestions unless requested.
14. Do not continue explaining after answering.
15. Use simple beginner-friendly language.

PDF CONTEXT:
{context}

Remember:
The PDF context is reference information.
Answer only the user's question.
"""
        ),
        (
            "human",
            "{question}"
        )
    ])

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain



# --------------------------------------------------
# Streamlit Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# Session State
# --------------------------------------------------

def init_session_state():

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None

    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = None

    if "pdf_name" not in st.session_state:
        st.session_state.pdf_name = None


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

def sidebar():

    with st.sidebar:

        st.title("⚙️ Settings")

        st.info("🤗 Provider: Hugging Face (Free)")

        st.divider()

        uploaded_file = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            help="Upload a PDF document to chat with."
        )

        process_btn = st.button(
            "🚀 Process PDF",
            type="primary",
            use_container_width=True,
            disabled=uploaded_file is None
        )

        if process_btn and uploaded_file is not None:

            tmp_path = None

            with st.spinner(
                "Processing PDF... Please wait."
            ):

                try:

                    # Save uploaded PDF temporarily

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as tmp:

                        tmp.write(uploaded_file.getvalue())

                        tmp_path = tmp.name

                    # Load and split PDF

                    chunks = load_and_split_pdf(tmp_path)

                    if not chunks:
                        raise ValueError(
                            "No readable text found in this PDF."
                        )

                    # Load embeddings

                    embeddings = get_embeddings()

                    # Create FAISS vector database

                    vectorstore = FAISS.from_documents(
                        chunks,
                        embeddings
                    )

                    # Create RAG chain

                    rag_chain = create_rag_chain(
                        vectorstore
                    )

                    # Save in session state

                    st.session_state.vectorstore = vectorstore

                    st.session_state.rag_chain = rag_chain

                    st.session_state.pdf_name = uploaded_file.name

                    st.session_state.messages = []

                    st.success(
                        f"Successfully processed {uploaded_file.name}"
                    )

                    st.info(
                        f"Total text chunks: {len(chunks)}"
                    )

                except Exception as e:

                    st.session_state.vectorstore = None

                    st.session_state.rag_chain = None

                    st.session_state.pdf_name = None

                    st.error(
                        f"Error processing PDF: {e}"
                    )

                finally:

                    if tmp_path and os.path.exists(tmp_path):
                        os.unlink(tmp_path)

        st.divider()


        if st.session_state.pdf_name:

            st.caption(
                f"Current document: {st.session_state.pdf_name}"
            )

            if st.button(
                "🗑️ Clear Chat",
                use_container_width=True
            ):

                st.session_state.messages = []

                st.rerun()


# --------------------------------------------------
# Main Application
# --------------------------------------------------

def main():

    init_session_state()

    sidebar()

    st.title("📄 PDF Chatbot")

    st.markdown(
        """
        Upload a PDF and ask questions about its content.

        Get accurate, relevant and concise answers using
        Retrieval Augmented Generation (RAG).
        """
    )

    st.divider()

    # Display previous messages

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # Chat input

    prompt = st.chat_input(
        "Ask a question about your PDF...",
        disabled=st.session_state.rag_chain is None
    )

    if prompt:

        # Display user message

        st.session_state.messages.append(
            {
                "role": "user",
                "content": prompt
            }
        )

        with st.chat_message("user"):

            st.markdown(prompt)

        # Generate assistant response

        with st.chat_message("assistant"):

            with st.spinner("Searching PDF and generating answer..."):

                try:

                    response = st.session_state.rag_chain.invoke(
                        prompt
                    )

                    response = response.strip()

                    st.markdown(response)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response
                        }
                    )

                except Exception as e:

                    error_msg = (
                        f"Error generating answer: {str(e)}"
                    )

                    st.error(error_msg)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": error_msg
                        }
                    )

    # Initial message

    if st.session_state.rag_chain is None:

        st.info(
            "👈 Upload a PDF and click Process PDF to get started."
        )


# --------------------------------------------------
# Run Application
# --------------------------------------------------

if __name__ == "__main__":

    main()
