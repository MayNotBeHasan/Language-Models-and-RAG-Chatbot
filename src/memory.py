"""Three conversation memory strategies using LangChain messages."""
from langchain_core.messages import HumanMessage, AIMessage

class BufferMemory:
    def __init__(self):
        self.messages = []

    def add_turn(self, question, answer):
        self.messages.extend([HumanMessage(content=question), AIMessage(content=answer)])

    def context(self):
        return "\n".join(f"{m.type}: {m.content}" for m in self.messages)

    def last_question(self):
        return next((m.content for m in reversed(self.messages) if m.type == "human"), "")

class WindowMemory(BufferMemory):
    def __init__(self, turns=2):
        super().__init__()
        if turns < 1:
            raise ValueError("Window size must be positive.")
        self.turns = turns

    def add_turn(self, question, answer):
        super().add_turn(question, answer)
        self.messages = self.messages[-2 * self.turns:]

class SummaryMemory(BufferMemory):
    def __init__(self, summarize):
        super().__init__()
        self.summarize = summarize
        self.summary = ""

    def add_turn(self, question, answer):
        super().add_turn(question, answer)
        if len(self.messages) > 2:
            old = self.messages[:2]
            text = "\n".join([self.summary] + [f"{m.type}: {m.content}" for m in old])
            self.summary = self.summarize("Summarize this conversation briefly:\n" + text)
            self.messages = self.messages[2:]

    def context(self):
        return "\n".join(x for x in [self.summary, super().context()] if x)
