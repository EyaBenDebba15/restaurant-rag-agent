"""Tests with a small word-count embedding and a scripted model, so no key or download is needed."""
import json
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest

from restaurant_agent import config
from restaurant_agent.agent import Agent
from restaurant_agent.search import Index
from restaurant_agent.tools import ALLERGENS, TOOL_SCHEMAS, build_tools, place_order


def word_embedding(texts):
    vectors = np.zeros((len(texts), 4096))
    for row, text in zip(vectors, texts):
        for word in re.findall(r"\w+", text.lower()):
            row[sum(ord(c) * 31**i for i, c in enumerate(word)) % 4096] += 1
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def index():
    return Index(word_embedding)


@pytest.fixture(autouse=True)
def orders_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ORDERS_FILE", tmp_path / "orders.jsonl")


class ScriptedModel:
    """Plays a fixed list of answers. A tuple is a tool call, a string is a reply."""

    def __init__(self, *steps):
        self.steps = list(steps)
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **_):
        step = self.steps.pop(0)
        if isinstance(step, str):
            message = NS(content=step, tool_calls=None)
        else:
            call = NS(id="1", function=NS(name=step[0], arguments=json.dumps(step[1])))
            message = NS(content=None, tool_calls=[call])
        return NS(choices=[NS(message=message)])


def test_search_finds_the_closest_dish(index):
    assert index.search_menu("layers of pasta and spinach")[0]["name"] == "Vegetable Lasagne"
    assert index.search_faq("wifi code")[0]["topic"] == "Internet"


@pytest.mark.parametrize("allergen", ALLERGENS)
def test_an_excluded_allergen_never_appears(index, allergen):
    results = index.search_menu("anything", exclude_allergens=[allergen], k=100)
    assert results and all(allergen not in d["allergens"] for d in results)


def test_diet_and_price_are_exact(index):
    results = index.search_menu("burger", diet="vegan", max_price=12, k=100)
    assert results and all(d["diet"] == "vegan" and d["price"] <= 12 for d in results)
    assert any(d["diet"] == "vegan" for d in index.search_menu("salad", diet="vegetarian", k=100))


def test_menu_only_uses_known_allergens(index):
    assert {a for d in index.menu for a in d["allergens"]} == set(ALLERGENS)


def test_order_total_and_unknown_dish(index):
    order = place_order(index.menu, 4, [{"dish": "margherita pizza", "quantity": 2}, {"dish": "Tiramisu", "quantity": 1}])
    assert order["total"] == 31.0 and config.ORDERS_FILE.exists()
    assert "error" in place_order(index.menu, 4, [{"dish": "Sushi", "quantity": 1}])
    assert "error" in place_order(index.menu, 4, [{"dish": "Tiramisu", "quantity": 0}])


def test_agent_searches_then_answers(index):
    agent = Agent(ScriptedModel(("search_menu", {"query": "vegan burger", "diet": "vegan"}), "Try our burger!"), build_tools(index))
    assert agent.reply("A vegan burger?") == "Try our burger!"
    assert "Black Bean Burger" in agent.messages[-2]["content"]


def test_agent_survives_a_bad_tool_call_and_stops_looping(index):
    agent = Agent(ScriptedModel(("unknown_tool", {}), "Sorry!"), build_tools(index))
    assert agent.reply("Hello") == "Sorry!" and "error" in agent.messages[-2]["content"]
    endless = [("search_faq", {"query": "x"})] * config.MAX_TOOL_ROUNDS
    assert "another way" in Agent(ScriptedModel(*endless), build_tools(index)).reply("Hello")


def test_every_tool_has_a_schema(index):
    assert {t["function"]["name"] for t in TOOL_SCHEMAS} == set(build_tools(index))
