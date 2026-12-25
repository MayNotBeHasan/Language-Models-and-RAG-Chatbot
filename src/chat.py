"""Local command-line and browser chat for the policy knowledge base."""
import argparse
import hashlib
import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote
from src.rag import ROOT, MiniLMEmbeddings, LocalGenerator, open_store, ingest, build_rag_chain
from src.memory import BufferMemory, WindowMemory, SummaryMemory

def new_memory(mode, generator):
    if mode == "buffer":
        return BufferMemory()
    if mode == "window":
        return WindowMemory(2)
    if mode == "summary":
        return SummaryMemory(generator)
    raise ValueError("Choose buffer, window or summary.")

class ChatSession:
    def __init__(self, store, embeddings, generator, mode="window"):
        self.store, self.embeddings, self.generator = store, embeddings, generator
        self.chain = build_rag_chain(store, embeddings, generator)
        self.reset(mode)

    def reset(self, mode):
        self.mode = mode
        self.memory = new_memory(mode, self.generator)

    def ask(self, question):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Enter a question.")
        query = question.strip()
        if re.match(r"^(and\b|what about\b|when does it\b|how about\b|does it\b)", query, re.I):
            context = self.memory.context()
            if context:
                query += "\nEarlier conversation: " + context[-500:]
        result = self.chain.invoke(query)
        self.memory.add_turn(question.strip(), result["answer"])
        return result

def serve(session, port, pdf_dir):
    files = {path.stem: path for path in Path(pdf_dir).glob("*.pdf")}
    class Handler(BaseHTTPRequestHandler):
        def send_data(self, data, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.send_data((ROOT / "src/chat.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path.startswith("/pdf/"):
                path = files.get(unquote(self.path[5:]))
                if path and path.is_file():
                    self.send_data(path.read_bytes(), "application/pdf")
                else:
                    self.send_data(b"Not found", "text/plain", 404)
            else:
                self.send_data(b"Not found", "text/plain", 404)

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size > 10000:
                    raise ValueError("Request is too long.")
                payload = json.loads(self.rfile.read(size))
                if self.path == "/api/chat":
                    result = session.ask(payload.get("question", ""))
                elif self.path == "/api/reset":
                    session.reset(payload.get("mode", "window"))
                    result = {"ok": True}
                else:
                    self.send_data(b"Not found", "text/plain", 404)
                    return
                self.send_data(json.dumps(result).encode(), "application/json")
            except (ValueError, TypeError) as error:
                self.send_data(json.dumps({"error": str(error)}).encode(), "application/json", 400)
    print(f"Open http://127.0.0.1:{port} in your browser.")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--web", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--memory", choices=["buffer", "window", "summary"], default="window")
    parser.add_argument("--pdf-dir", type=Path, default=ROOT / "data/company-pdfs")
    parser.add_argument("--db-dir", type=Path)
    args = parser.parse_args()
    embeddings = MiniLMEmbeddings()
    db = args.db_dir
    if db is None and args.pdf_dir.resolve() != (ROOT / "data/company-pdfs").resolve():
        suffix = hashlib.sha256(str(args.pdf_dir.resolve()).encode()).hexdigest()[:12]
        db = ROOT / ".chroma" / suffix
    store = open_store(embeddings, db)
    print("Indexed", ingest(store, args.pdf_dir))
    session = ChatSession(store, embeddings, LocalGenerator(), args.memory)
    if args.web:
        serve(session, args.port, args.pdf_dir)
        return
    print("Enter a policy question. Type /reset or /quit.")
    while True:
        question = input("You: ").strip()
        if question == "/quit":
            break
        if question == "/reset":
            session.reset(args.memory)
        elif question:
            print("Assistant:", session.ask(question)["answer"])

if __name__ == "__main__":
    main()
