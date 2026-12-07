

from llama_index.core import Document
from unstructured.partition.auto import partition

eles = partition(filename='pdfs/计算机科学与技术课程.pdf')

print(len(eles))


docs = []
for ele in eles:
  print(ele)
  docs.append(Document(doc_id=ele.id, text=ele.text))

print(docs)
