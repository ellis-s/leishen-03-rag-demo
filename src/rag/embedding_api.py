'''
1
'''
import numpy as np
from openai import OpenAI


def get_embedding(text: str,  client: OpenAI, model:str = "text-embedding-v3"):
  '''
  把文本转成向量
  '''
  response = client.embeddings.create(input=text, model=model)
  return response.data[0].embedding


def get_embedding_batch(texts: list[str], client: OpenAI, model:str = "text-embedding-v3"):
  '''
  把多个文本转成向量
  '''
  response = client.embeddings.create(input=texts, model=model)
  return [data.embedding for data in response.data]


def test():
  client = OpenAI(
    base_url="http://localhost:11434/v1/",
  )
  embedding = get_embedding_batch(["你好", "你好吗"], client, model="qwen3-embedding:4b")
  print(np.array(embedding).shape)

if __name__ == "__main__":
  test()