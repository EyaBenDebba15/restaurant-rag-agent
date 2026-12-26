"""Compare semantic search with keyword search on the test questions: python evaluate.py"""
import re

from restaurant_agent.config import TOP_K
from restaurant_agent.search import Index, load, sentence_transformer


def words(text: str) -> set[str]:
    return set(re.findall(r"\w{3,}", text.lower()))


def keyword_search(question: str, passages: dict[str, str]) -> list[str]:
    """Baseline: passages that share the most words with the question."""
    scores = {name: len(words(question) & words(text)) for name, text in passages.items()}
    return sorted((n for n in scores if scores[n]), key=lambda n: -scores[n])[:TOP_K]


def hit_rate(search, questions: list[dict]) -> float:
    """Share of questions with at least one expected passage in the results."""
    return sum(bool(set(search(q["question"])) & set(q["expected"])) for q in questions) / len(questions)


def main(embed=None):
    questions = load("eval_questions.json")
    index = Index(embed or sentence_transformer())
    passages = {d["name"]: f"{d['name']} {d['category']} {d['diet']} {d['description']} {' '.join(d['ingredients'])}"
                for d in index.menu}
    passages |= {f["topic"]: f"{f['topic']} {f['answer']}" for f in index.faq}

    print(f"{len(questions)} questions, top {TOP_K} results")
    print(f"Keyword search:  {hit_rate(lambda q: keyword_search(q, passages), questions):.0%}")
    print(f"Semantic search: {hit_rate(index.search_all, questions):.0%}")
    for q in questions:
        found = index.search_all(q["question"])
        if not set(found) & set(q["expected"]):
            print(f"  missed: {q['question']} -> {', '.join(found)}")


if __name__ == "__main__":
    main()
