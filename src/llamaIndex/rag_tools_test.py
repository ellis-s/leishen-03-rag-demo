import os

from dotenv import load_dotenv
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai_like import OpenAILike

# 加载环境变量
load_dotenv()

## 定义工具
def multiply(a: float, b: float) -> float:
    """Multiply two numbers and returns the product"""
    print(f"{a} * {b} = {a*b}")
    return a * b


def add(a: float, b: float) -> float:
    """Add two numbers and returns the sum"""
    print(f"{a} + {b} = {a+b}")
    return a + b


## 初始化 llm
llm = OpenAILike(
    model="qwen4-max",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    api_base=os.getenv("BASE_URL_CHAT"),
    is_chat_model=True,
    is_function_calling_model=True,
)

## 初始化智能体
workflow = FunctionAgent(
    tools=[multiply, add],
    llm=llm,
    system_prompt="You are an agent that can perform basic mathematical operations using tools.",
)

## 运行智能体（异步模式）
async def main():
    response = await workflow.run(user_msg="What is 20+(2*4)?")
    print(response)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())