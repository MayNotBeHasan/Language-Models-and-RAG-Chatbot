"""A LangChain tool-calling agent with an understandable local router."""
import ast
import operator
import requests
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from src.rag import retrieve

def calculate(expression):
    operations = {ast.Add: operator.add, ast.Sub: operator.sub,
                  ast.Mult: operator.mul, ast.Div: operator.truediv}
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError("Use numbers and +, -, * or /.")
    return visit(ast.parse(expression, mode="eval").body)

def search_web(query):
    response = requests.get("https://en.wikipedia.org/w/api.php", params={
        "action": "opensearch", "search": query, "format": "json", "limit": 3},
        headers={"User-Agent": "Week2LearningDemo/1.0 (https://github.com/MayNotBeHasan/Generative-AI-Week-2)"},
        timeout=30)
    response.raise_for_status()
    _, titles, descriptions, urls = response.json()
    return [{"title": t, "description": d, "url": u}
            for t, d, u in zip(titles, descriptions, urls)]

def make_tools(store):
    @tool
    def calculator(expression: str) -> str:
        """Calculate an arithmetic expression using +, -, * or /."""
        return str(calculate(expression))

    @tool
    def web_search(query: str) -> str:
        """Search Wikipedia for public background information."""
        return str(search_web(query))

    @tool
    def document_retrieval(query: str) -> str:
        """Retrieve matching passages from the company policy PDFs."""
        hits = retrieve(store, query, k=2)
        return "\n".join(f"[{doc.metadata['doc_id']}, p. {doc.metadata['page']}] "
                         f"{doc.page_content}" for doc, _ in hits)
    return [calculator, web_search, document_retrieval]

class CommandRouterModel(BaseChatModel):
    """A deterministic teaching model that selects tools from explicit prefixes."""
    @property
    def _llm_type(self):
        return "command-router"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        last = messages[-1]
        if isinstance(last, ToolMessage):
            message = AIMessage(content=last.content)
        else:
            text = str(last.content)
            prefix, separator, value = text.partition(":")
            routes = {"calculate": "calculator", "search": "web_search",
                      "document": "document_retrieval"}
            name = routes.get(prefix.strip().lower(), "document_retrieval") if separator else "document_retrieval"
            argument = value.strip() if separator and prefix.strip().lower() in routes else text
            key = "expression" if name == "calculator" else "query"
            message = AIMessage(content="", tool_calls=[{
                "name": name, "args": {key: argument}, "id": "call_1", "type": "tool_call"}])
        return ChatResult(generations=[ChatGeneration(message=message)])

def make_agent(store):
    return create_agent(CommandRouterModel(), make_tools(store))
