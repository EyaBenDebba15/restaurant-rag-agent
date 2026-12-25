"""The tools the model can call, and their descriptions."""
import json

from . import config
from .search import DIETS, Index

ALLERGENS = ["celery", "crustaceans", "egg", "fish", "gluten", "milk", "molluscs", "nuts", "peanuts", "sesame", "soy"]


def place_order(menu: list[dict], table_number: int, items: list[dict]) -> dict:
    """Save the order if every dish exists, and compute the total."""
    dishes = {d["name"].lower(): d for d in menu}
    unknown = [i["dish"] for i in items if i["dish"].lower() not in dishes]
    if unknown:
        return {"error": f"Not on the menu: {', '.join(unknown)}"}
    if not items or any(i["quantity"] < 1 for i in items):
        return {"error": "Each order needs at least one dish, with a quantity of 1 or more"}

    lines = [{"dish": dishes[i["dish"].lower()]["name"], "quantity": i["quantity"]} for i in items]
    total = sum(dishes[line["dish"].lower()]["price"] * line["quantity"] for line in lines)
    order = {"table": table_number, "items": lines, "total": round(total, 2)}

    config.ORDERS_FILE.parent.mkdir(exist_ok=True)
    with config.ORDERS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(order, ensure_ascii=False) + "\n")
    return {"status": "Order received", **order}


def build_tools(index: Index) -> dict:
    """Map each tool name to the function that runs it."""
    return {
        "search_menu": index.search_menu,
        "search_faq": index.search_faq,
        "place_order": lambda **args: place_order(index.menu, **args),
    }


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required},
    }}


TOOL_SCHEMAS = [
    _tool("search_menu", "Find the dishes closest to what the customer wants.", {
        "query": {"type": "string", "description": "What the customer wants, in a few words"},
        "diet": {"type": "string", "enum": list(DIETS)},
        "exclude_allergens": {"type": "array", "items": {"type": "string", "enum": ALLERGENS},
                              "description": "Every allergen the customer must avoid"},
        "max_price": {"type": "number", "description": "Highest price per dish, in euros"},
    }, ["query"]),
    _tool("search_faq", "Find practical information: hours, booking, delivery, payment, access.", {
        "query": {"type": "string"},
    }, ["query"]),
    _tool("place_order", "Send the order to the kitchen, once the customer has confirmed it.", {
        "table_number": {"type": "integer"},
        "items": {"type": "array", "items": {"type": "object", "properties": {
            "dish": {"type": "string", "description": "Exact dish name from search_menu"},
            "quantity": {"type": "integer"},
        }, "required": ["dish", "quantity"]}},
    }, ["table_number", "items"]),
]
