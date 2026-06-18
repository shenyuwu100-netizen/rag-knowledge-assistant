from __future__ import annotations

import argparse

from .assistant import KnowledgeAssistant


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions over a local document folder.")
    parser.add_argument("--docs", default="documents", help="Directory containing .md or .txt files")
    parser.add_argument("--query", required=True, help="Question to ask")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    args = parser.parse_args()

    assistant = KnowledgeAssistant.from_directory(args.docs)
    answer = assistant.answer(args.query, top_k=args.top_k)

    print("Answer:")
    print(answer.text)
    if answer.sources:
        print("\nSources:")
        for source in answer.sources:
            print(f"- {source}")


if __name__ == "__main__":
    main()

