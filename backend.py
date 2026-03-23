import os
import tempfile
import uuid
from typing import List, Tuple

import faiss
import numpy as np
from openai import OpenAI
from pypdf import PdfReader


DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


class ConversationMemory:
    def __init__(self):
        self.messages: List[dict] = []

    def add_user_message(self, content: str):
        self.messages.append({"role": "user", "content": content})

    def add_ai_message(self, content: str):
        self.messages.append({"role": "assistant", "content": content})

    def as_pairs(self) -> List[Tuple[str, str]]:
        pairs: List[Tuple[str, str]] = []
        pending_user = None
        for message in self.messages:
            if message["role"] == "user":
                pending_user = message["content"]
            elif message["role"] == "assistant" and pending_user is not None:
                pairs.append((pending_user, message["content"]))
                pending_user = None
        return pairs


class DashScopeEmbeddings:
    def __init__(self, api_key: str, model: str = "text-embedding-v2"):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=DASHSCOPE_BASE_URL)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        clean_texts = [text if isinstance(text, str) else str(text) for text in texts]
        response = self.client.embeddings.create(model=self.model, input=clean_texts)
        return [item.embedding for item in response.data]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


def load_pdf_text(uploaded_file) -> str:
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
        reader = PdfReader(temp_path)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    finally:
        if should_cleanup and temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except PermissionError:
                pass


def split_text(text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
    if not text.strip():
        return []

    chunks = []
    start = 0
    text_length = len(text)
    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunks.append(text[start:end])
        if end == text_length:
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_retriever(text: str, api_key: str, top_k: int = 4):
    chunks = split_text(text)
    if not chunks:
        raise ValueError("The uploaded PDF does not contain extractable text.")

    embeddings_model = DashScopeEmbeddings(api_key=api_key)
    vectors = embeddings_model.embed_documents(chunks)
    matrix = np.array(vectors, dtype="float32")
    index = faiss.IndexFlatL2(matrix.shape[1])
    index.add(matrix)

    def retrieve(query: str) -> List[str]:
        query_vector = np.array([embeddings_model.embed_query(query)], dtype="float32")
        k = min(top_k, len(chunks))
        _, indices = index.search(query_vector, k)
        return [chunks[idx] for idx in indices[0] if 0 <= idx < len(chunks)]

    return retrieve


def build_prompt(question: str, contexts: List[str], memory: ConversationMemory) -> List[dict]:
    context_block = "\n\n".join(contexts)
    messages = [
        {
            "role": "system",
            "content": (
                "You answer questions based on the uploaded PDF. "
                "Use the provided context first. If the answer is not in the context, say so clearly."
            ),
        }
    ]

    for message in memory.messages:
        messages.append({"role": message["role"], "content": message["content"]})

    messages.append(
        {
            "role": "user",
            "content": f"Context:\n{context_block}\n\nQuestion: {question}",
        }
    )
    return messages


def call_model(api_key, uploaded_file, memory, question, chat_model="qwen-plus"):
    if not api_key:
        raise ValueError("API key is empty. Please provide your DashScope API key.")

    pdf_text = load_pdf_text(uploaded_file)
    retrieve = build_retriever(pdf_text, api_key)
    contexts = retrieve(question)

    client = OpenAI(api_key=api_key, base_url=DASHSCOPE_BASE_URL)
    messages = build_prompt(question, contexts, memory)
    response = client.chat.completions.create(
        model=chat_model,
        messages=messages,
        temperature=0,
        max_tokens=300,
    )
    answer = response.choices[0].message.content or "No answer returned."

    memory.add_user_message(question)
    memory.add_ai_message(answer)

    return {
        "answer": answer,
        "chat_history": memory.messages,
        "contexts": contexts,
    }


if __name__ == "__main__":
    memory = ConversationMemory()
    with open("api_key.text", "r", encoding="utf-8") as file:
        api_key = file.read().strip()

    result = call_model(
        api_key,
        "temp.pdf",
        memory,
        "Which model uses the transformer architecture?",
    )
    print(result["answer"])
