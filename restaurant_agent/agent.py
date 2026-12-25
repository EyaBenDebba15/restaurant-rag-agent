"""The conversation loop: the model picks a tool, reads the result, then answers."""
import json

from . import config
from .tools import TOOL_SCHEMAS

SYSTEM_PROMPT = """You are a friendly waiter. Answer in the customer's language, in a few sentences.

- Search the menu before you talk about dishes. Mention only dishes, prices and ingredients returned by a tool.
- When the customer mentions an allergy, always pass it in exclude_allergens. Then tell them to confirm with the \
staff, because the kitchen handles every allergen.
- Before you place an order, repeat the dishes, the quantities and the table number, and wait for a yes.
- If the tools do not give the answer, say that you do not know."""


class Agent:
    def __init__(self, client, tools: dict):
        self.client = client
        self.tools = tools
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _run(self, call) -> str:
        """Run one tool call. Errors go back to the model so that it can correct itself."""
        try:
            arguments = json.loads(call.function.arguments or "{}") or {}
            result = self.tools[call.function.name](**arguments)
        except (KeyError, TypeError, ValueError) as e:
            result = {"error": f"Invalid tool call: {e}"}
        return json.dumps(result, ensure_ascii=False)

    def reply(self, text: str) -> str:
        self.messages.append({"role": "user", "content": text})
        for _ in range(config.MAX_TOOL_ROUNDS):
            response = self.client.chat.completions.create(
                model=config.GROQ_MODEL, messages=self.messages, tools=TOOL_SCHEMAS,
                tool_choice="auto", temperature=0.2,
            )
            message = response.choices[0].message
            if not message.tool_calls:
                self.messages.append({"role": "assistant", "content": message.content})
                return message.content
            self.messages.append({
                "role": "assistant", "content": message.content or "",
                "tool_calls": [{"id": c.id, "type": "function", "function": {
                    "name": c.function.name, "arguments": c.function.arguments}} for c in message.tool_calls],
            })
            for call in message.tool_calls:
                self.messages.append({"role": "tool", "tool_call_id": call.id, "content": self._run(call)})
        answer = "Sorry, I could not do that. Could you say it another way?"
        self.messages.append({"role": "assistant", "content": answer})
        return answer
