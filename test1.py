from src.llm.client import create_openrouter_llm

reasoning_llm = create_openrouter_llm(model="openai/gpt-oss-20b:free", temperature=0.1)

test_prompt = """내 이름이 뭐라고 했지?"""

print(f"테스트 질문: {test_prompt}")

response = reasoning_llm.invoke(test_prompt)

print("응답 내용:")
print("-" * 80)
print(response.content)
print("-" * 80)