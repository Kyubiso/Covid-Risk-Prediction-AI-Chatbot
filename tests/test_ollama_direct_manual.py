from __future__ import annotations

import os


DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
DEFAULT_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def main() -> None:
    try:
        from langchain_ollama import ChatOllama
    except ImportError as exc:
        raise SystemExit(
            "langchain-ollama is not installed. Run `pip install -r requirements.txt` first."
        ) from exc

    model = ChatOllama(
        model=DEFAULT_MODEL,
        base_url=DEFAULT_BASE_URL,
        temperature=0.2,
    )

    prompt = (
        "Answer in 2-3 short sentences. "
        "What are the main risk factors for severe COVID-19 outcomes?"
    )
    response = model.invoke(prompt)

    print("=" * 100)
    print(f"OLLAMA MODEL: {DEFAULT_MODEL}")
    print(f"BASE URL: {DEFAULT_BASE_URL}")
    print("-" * 100)
    print(response.content)


if __name__ == "__main__":
    main()
