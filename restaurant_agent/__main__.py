"""Chat in the terminal: python -m restaurant_agent"""
from groq import Groq

from .agent import Agent
from .search import Index, sentence_transformer
from .tools import build_tools


def main():
    print("Loading the menu...")
    agent = Agent(Groq(), build_tools(Index(sentence_transformer())))
    print('Welcome! Ask about the menu, or type "exit" to leave.')
    while (text := input("\nYou: ").strip()).lower() not in {"exit", "quit"}:
        if text:
            print(f"Waiter: {agent.reply(text)}")


if __name__ == "__main__":
    main()
