"""Manual RAGAS eval for faithfulness and answer relevancy.

This script is for you to run locally. It calls the real model (OpenAI or Azure,
whichever .env points at) and RAGAS calls a judge model too, so it spends API money.
Do not wire it into GitHub Actions. pytest does not import it.

Setup (once):
    .\\.venv\\Scripts\\python.exe -m pip install ragas datasets

Run from the repo root, after the resume is ingested:
    .\\.venv\\Scripts\\python.exe scripts/eval_ragas.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent.graph import run_chat  # noqa: E402
from app.rag.retrieve import retrieve_docs  # noqa: E402

QUESTIONS_PATH = ROOT / "data" / "eval_questions.json"


def load_questions() -> list[dict]:
    rows = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"No questions in {QUESTIONS_PATH}")
    return rows


def collect_rows(questions: list[dict]) -> list[dict]:
    """Answer each golden question with the local agent and keep the chunks."""
    samples = []
    for item in questions:
        question = item["question"]
        answer, _sources, _routes, _specialists = run_chat(question)
        docs = retrieve_docs(question)
        samples.append(
            {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": [doc.page_content for doc in docs],
                "reference": item.get("ground_truth", ""),
            }
        )
        print(f"answered: {question}")
    return samples


def _metrics():
    """Support current RAGAS metric names and the older ones."""
    try:
        from ragas.metrics import Faithfulness, ResponseRelevancy

        return [Faithfulness(), ResponseRelevancy()]
    except ImportError:
        from ragas.metrics import answer_relevancy, faithfulness

        return [faithfulness, answer_relevancy]


def evaluate_rows(samples: list[dict]):
    try:
        from ragas import EvaluationDataset, evaluate
    except ImportError:
        try:
            from datasets import Dataset
            from ragas import evaluate
        except ImportError as exc:
            raise SystemExit(
                "Install eval dependencies first: pip install ragas datasets\n"
                f"Original error: {exc}"
            ) from exc
        legacy = {
            "question": [row["user_input"] for row in samples],
            "answer": [row["response"] for row in samples],
            "contexts": [row["retrieved_contexts"] for row in samples],
            "ground_truth": [row["reference"] for row in samples],
        }
        dataset = Dataset.from_dict(legacy)
        return evaluate(dataset, metrics=_metrics())

    dataset = EvaluationDataset.from_list(samples)
    return evaluate(dataset, metrics=_metrics())


def main() -> None:
    questions = load_questions()
    samples = collect_rows(questions)
    result = evaluate_rows(samples)
    print(result)


if __name__ == "__main__":
    main()
