"""Retrieval: turn the menu and the FAQ into passages and find the closest ones."""
import json
from typing import Callable

import numpy as np

from . import config

DIETS = {"vegetarian": {"vegetarian", "vegan"}, "vegan": {"vegan"}}


def load(name: str) -> list[dict]:
    return json.loads((config.DATA / name).read_text(encoding="utf-8"))


def sentence_transformer() -> Callable[[list[str]], np.ndarray]:
    """Load the embedding model. It is downloaded the first time."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    return lambda texts: model.encode(texts, normalize_embeddings=True)


class Index:
    """One passage per dish and per FAQ answer, with its embedding."""

    def __init__(self, embed: Callable[[list[str]], np.ndarray]):
        self.embed = embed
        self.menu = load("menu.json")
        self.faq = load("faq.json")
        self.dish_vectors = embed([
            f"{d['name']} ({d['category']}, {d['diet']}). {d['description']} Ingredients: {', '.join(d['ingredients'])}."
            for d in self.menu
        ])
        self.faq_vectors = embed([f"{f['topic']}. {f['answer']}" for f in self.faq])

    def search_menu(self, query: str, diet: str | None = None, exclude_allergens: list[str] | None = None,
                    max_price: float | None = None, k: int = config.TOP_K) -> list[dict]:
        """Closest dishes. Diet, allergens and price are exact filters, never similarity."""
        excluded = set(exclude_allergens or [])
        allowed = [
            i for i, d in enumerate(self.menu)
            if (diet is None or d["diet"] in DIETS[diet])
            and not excluded & set(d["allergens"])
            and (max_price is None or d["price"] <= max_price)
        ]
        scores = self.dish_vectors @ self.embed([query])[0]
        return [self.menu[i] for i in sorted(allowed, key=lambda i: -scores[i])[:k]]

    def search_faq(self, query: str, k: int = 2) -> list[dict]:
        scores = self.faq_vectors @ self.embed([query])[0]
        return [self.faq[i] for i in np.argsort(-scores)[:k]]

    def search_all(self, query: str, k: int = config.TOP_K) -> list[str]:
        """Names of the closest passages, dishes and FAQ together. Used to evaluate the search."""
        names = [d["name"] for d in self.menu] + [f["topic"] for f in self.faq]
        scores = np.concatenate([self.dish_vectors, self.faq_vectors]) @ self.embed([query])[0]
        return [names[i] for i in np.argsort(-scores)[:k]]
