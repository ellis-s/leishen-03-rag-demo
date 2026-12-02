
from pathlib import Path

from openai import OpenAI

from src.rag.document_loader import load_documents
from src.rag.embedding_api import get_embedding_batch
from src.rag.text_spliter import split_text
from src.rag.vector_store import build_faiss_index, save_index
from src.utils.path import STATIC_DIR


def rag_offline(file_path: Path) -> list[dict]:
  '''
  RAG 管线
  1. 文本加载
  2. 文本分割
  3. 文本向量化
  4. 索引构建
  5. 索引查询
  '''
  # 加载文档
  content, metadata = load_documents(file_path=file_path)

  # 文本分割
  chunks = split_text(content, metadata=metadata)

  # 文本向量化
  client = OpenAI(base_url="http://localhost:11434/v1/")
  embeddings = get_embedding_batch([chunk["content"] for chunk in chunks], client=client, model="qwen3-embedding:4b")

  # 索引构建
  index = build_faiss_index(embeddings)

  # 保存索引
  save_index(index, chunks, index_path="faiss/index.faiss", metadata_path="faiss/metadata.json")



rag_offline(STATIC_DIR / "python_faq.txt")