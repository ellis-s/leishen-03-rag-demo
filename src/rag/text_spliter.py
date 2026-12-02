
'''
文本分割
'''

import re

from src.rag.document_loader import load_documents
from src.utils.path import STATIC_DIR


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50, metadata: dict[str, str] | None = None) -> list[dict]:
  '''
  手搓文本分割
  '''

  # 1. 先按照默认的分隔符分割文本
  # 2. 把小于 MIN_CHUNK_SIZE 的文本合并起来
  # 3. 把合并后的文本分割成多个 chunk

  if chunk_size <= 0:
    raise ValueError("chunk_size 必须大于 0")
  if not 0 <= chunk_overlap < chunk_size:
    raise ValueError("chunk_overlap 必须大于等于 0 且小于 chunk_size")

  MIN_CHUNK_SIZE = 100
  separators = ["\n\n", "\n", " ", "。", "，", "！", "？"]

  if not text:
    return []

  if len(text) <= chunk_size:
    base_metadata = (metadata or {}).copy()
    base_metadata.update({
      "chunk_index": 0,
      "chunk_total": 1,
    })
    return [{
      "content": text,
      "metadata": base_metadata,
    }]

  # 1. 一次正则切分并保留分隔符，避免逐分隔符扫描全文
  pattern = "|".join(re.escape(separator) for separator in separators)
  segments = re.split(f"({pattern})", text)

  # 2. 用列表缓冲片段，最后一次性 join，避免反复拼接大字符串
  new_segments = []
  buffer = []
  for segment in segments:
    if not segment:
      continue
    if buffer and len(segment) < MIN_CHUNK_SIZE:
      buffer.append(segment)
    else:
      if buffer:
        new_segments.append("".join(buffer))
      buffer = [segment]
  if buffer:
    new_segments.append("".join(buffer))
  segments = new_segments

  # 3. 把合并后的文本按照 chunk_size 分割成多个 chunk
  chunks = []
  for seg in segments:
    if len(seg) < chunk_size:
      chunks.append(seg)
    else:
      start = 0
      while start < len(seg):
        end = min(start + chunk_size, len(seg))
        chunk = seg[start:end]
        chunks.append(chunk)
        if end == len(seg):
          break
        start = end - chunk_overlap

  result = []
  base_metadata = metadata or {}
  total_chunks = len(chunks)
  for i, chunk in enumerate(chunks):
    chunk_metadata = base_metadata.copy()
    chunk_metadata.update({
      "chunk_index": i,
      "chunk_total": total_chunks,
    })
    result.append({
      "content": chunk,
      "metadata": chunk_metadata,
    })
  return result


def test_split_text() -> None:
  file = load_documents(STATIC_DIR / "员工假期管理制度.pdf")
  chunks = split_text(file['content'], metadata=file['metadata'])
  print(chunks)


if __name__ == "__main__":
  test_split_text()