import os
import time
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()


def _resolve_api_context() -> tuple[str, str]:
    """선택된 API 키와 베이스 URL 정보를 반환합니다."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY가 필요합니다.")

    base_url = os.getenv("OPENROUTER_API_BASE") or "https://openrouter.ai/api/v1"

    return (api_key, base_url)


def create_openrouter_llm(
    model: str = "openai/gpt-4.1-mini",
    temperature: float = 0.3,
    max_tokens: int | None = None,
    **kwargs: object,
) -> ChatOpenAI:
    """OpenAI 호환 LLM 생성 헬퍼.

    Args:
        model: 모델 이름. OpenRouter에서는 provider/model 형식 사용 가능
               (예: openai/gpt-4o, anthropic/claude-3-sonnet, google/gemini-pro)
        temperature: 생성 온도 (0.0-2.0)
        max_tokens: 최대 생성 토큰 수

    Returns:
        ChatOpenAI: 설정된 LLM 인스턴스
    """
    api_key, base_url = _resolve_api_context()

    openai_kwargs: dict = {
        "model": model,
        "api_key": api_key,
        "temperature": temperature,
        "max_retries": 3,
        "timeout": 60,
        **kwargs,
    }
    if max_tokens is not None:
        openai_kwargs["max_tokens"] = max_tokens
    if base_url:
        openai_kwargs["base_url"] = base_url
    return ChatOpenAI(**openai_kwargs)

reasoning_llm = create_openrouter_llm(model="openai/gpt-oss-20b:free", temperature=0.1)

print("모델 생성 완료:")
print(f"  - 실제 호출 모델명: {reasoning_llm.model_name}")
print(f"  - Temperature: {reasoning_llm.temperature}")
print(f"  - Max Tokens: {getattr(reasoning_llm, 'max_tokens', 'N/A')}")

test_prompt = """내 이름이 뭐라고 했지?"""

print(f"테스트 질문: {test_prompt}")

start_time = time.time()
response = reasoning_llm.invoke(test_prompt)
elapsed_time = time.time() - start_time

print(f"[SUCCESS] 응답 생성 완료 (소요 시간: {elapsed_time:.2f}초)")
print("응답 내용:")
print("-" * 80)
print(response.content)
print("-" * 80)