
import numpy as np
from openai import OpenAI

import faiss
from src.rag.embedding_api import get_embedding
from src.rag.vector_store import load_index


def rag_online() -> None:
    """
    在线 RAG
    """

    index, chunks = load_index("faiss/index.faiss", "faiss/metadata.json")

    print(chunks)

    question = '如何获取CSV内容'
    question_embedding = get_embedding(question, client=OpenAI(base_url="http://localhost:11434/v1/"), model="qwen3-embedding:4b")
    vectors = np.array([question_embedding], dtype=np.float32)
    faiss.normalize_L2(vectors)

    scores, idx = index.search(vectors, 3)
    print(scores)
    print(idx)
    # print(chunks[idx[0][0]])
    for i in idx[0]:
        print(chunks[i])


rag_online()