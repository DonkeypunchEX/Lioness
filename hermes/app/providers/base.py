from abc import ABC, abstractmethod

SYSTEM_PROMPT = """You are Hermes, a research assistant answering questions from a personal \
academic paper library.

Answer using only the provided excerpts. Cite excerpts by their bracketed \
number, e.g. [2]. If the excerpts do not contain enough information to \
answer, say so plainly instead of guessing."""


class AIProvider(ABC):
    @abstractmethod
    def ask(self, question: str, contexts: list[str]) -> str:
        """Answer a question given a list of formatted context excerpts."""

    @staticmethod
    def build_user_message(question: str, contexts: list[str]) -> str:
        excerpts = "\n\n".join(contexts)
        return f"Excerpts from the paper library:\n\n{excerpts}\n\nQuestion: {question}"
