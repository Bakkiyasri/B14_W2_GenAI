import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("Missing OPENAI_API_KEY")

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=1,
)
prompt = """
Return exactly 5 healthy breakfast ideas.
Criteria for healthy: protein and fiber rich
Format rules:
- list in numbered orders
- fill only the dish name
- No preamble or extra commentary.
"""
response = llm.invoke(prompt)
print(response.content)
