from openai import OpenAI

from app.config import settings
from app.providers.base import SYSTEM_PROMPT, AIProvider


class OpenAIProvider(AIProvider):
    def __init__(self) -> None:
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model

    def ask(self, question: str, contexts: list[str]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=settings.max_answer_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": self.build_user_message(question, contexts),
                },
            ],
        )
        choice = response.choices[0]
        if choice.message.refusal:
            return "The model declined to answer this question."
        answer = (choice.message.content or "").strip()
        if choice.finish_reason == "length":
            answer += "\n\n[Answer truncated — raise MAX_ANSWER_TOKENS to continue.]"
        return answer
