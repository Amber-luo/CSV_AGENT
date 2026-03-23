import os
import tempfile
import uuid

from openai import OpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_core.embeddings import Embeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter


DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


class DashScopeEmbeddings(Embeddings):
    def __init__(self, api_key, model="text-embedding-v2"):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=DASHSCOPE_BASE_URL)

    def embed_documents(self, texts):
        clean_texts = [text if isinstance(text, str) else str(text) for text in texts]
        response = self.client.embeddings.create(
            model=self.model,
            input=clean_texts,
        )
        return [item.embedding for item in response.data]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def load_pdf(uploaded_file):
    temp_path = None
    should_cleanup = False

    if hasattr(uploaded_file, "read"):
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        file_content = uploaded_file.read()
        suffix = os.path.splitext(getattr(uploaded_file, "name", "upload.pdf"))[1] or ".pdf"
        temp_dir = os.path.join(tempfile.gettempdir(), "pdf_qa_tool")
        os.makedirs(temp_dir, exist_ok=True)
        temp_path = os.path.join(temp_dir, f"{uuid.uuid4().hex}{suffix}")
        with open(temp_path, "wb") as temp_file:
            temp_file.write(file_content)
        should_cleanup = True
    else:
        temp_path = str(uploaded_file)

    try:
        loader = PyPDFLoader(temp_path)
        return loader.load()
    finally:
        if should_cleanup and temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except PermissionError:
                pass


def build_retriever(docs, api_key):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", "? ", "! ", ", ", " ", ""],
    )
    texts = text_splitter.split_documents(docs)

    embeddings_model = DashScopeEmbeddings(api_key=api_key)
    db = FAISS.from_documents(texts, embeddings_model)
    return db.as_retriever()


def call_model(
    api_key,
    uploaded_file,
    memory,
    question,
    chat_model="qwen-plus",
):
    if not api_key:
        raise ValueError("API key is empty. Please provide your DashScope API key.")

    retriever = build_retriever(load_pdf(uploaded_file), api_key)
    llm = ChatOpenAI(
        model=chat_model,
        api_key=api_key,
        base_url=DASHSCOPE_BASE_URL,
        temperature=0,
        max_tokens=200
    )

    qa = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
    )
    return qa.invoke({"question": question})


if __name__ == "__main__":
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
    )
    with open("api_key.text", "r", encoding="utf-8") as file:
        api_key = file.read().strip()

    result = call_model(
        api_key,
        "temp.pdf",
        memory,
        "Which model uses the transformer architecture?",
    )
    print(result["answer"])
