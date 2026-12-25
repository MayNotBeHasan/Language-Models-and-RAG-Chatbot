import os
import tempfile
import unittest
from unittest.mock import patch, Mock
from src.char_model import make_vocab, encode, decode, train_model, save_model, load_model
from src.memory import BufferMemory, WindowMemory, SummaryMemory
from src.agent import calculate
from src.providers import generate

class CharacterTests(unittest.TestCase):
    def test_round_trip_and_unknown(self):
        vocab = make_vocab("abba")
        self.assertEqual(decode(encode("abba", vocab), vocab), "abba")
        self.assertEqual(decode(encode("z", vocab), vocab), "�")

    def test_training_and_checkpoint(self):
        model, vocab, history, _ = train_model("abba " * 30, "abba " * 8, steps=50)
        self.assertLess(history[-1]["train_loss"], history[0]["train_loss"])
        with tempfile.TemporaryDirectory() as folder:
            save_model(model, vocab, folder)
            restored, saved_vocab = load_model(folder)
            self.assertEqual(vocab, saved_vocab)
            self.assertEqual(model.generate("a", vocab, seed=2), restored.generate("a", saved_vocab, seed=2))

class MemoryAndToolTests(unittest.TestCase):
    def test_memory(self):
        for memory, count in [(BufferMemory(), 4), (WindowMemory(1), 2),
                              (SummaryMemory(lambda text: "Earlier discussion"), 2)]:
            memory.add_turn("First", "Answer")
            memory.add_turn("Second", "Reply")
            self.assertEqual(len(memory.messages), count)
            self.assertIn("Second", memory.context())
        self.assertIn("Earlier discussion", memory.context())

    def test_calculator(self):
        self.assertEqual(calculate("3*4+2*2"), 16)
        with self.assertRaises(ValueError):
            calculate("hello")

    def test_provider_response(self):
        response = Mock()
        response.json.return_value = {"output": [{"type": "message", "content": [
            {"type": "output_text", "text": "Example"}]}]}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "example"}), patch("requests.post", return_value=response):
            self.assertEqual(generate("openai", "example-model", "Hello"), "Example")

    def test_other_provider_responses(self):
        cases = [
            ("gemini", "GEMINI_API_KEY", {"candidates": [{"content": {"parts": [{"text": "Example"}]}}]}),
            ("claude", "ANTHROPIC_API_KEY", {"content": [{"type": "text", "text": "Example"}]}),
            ("huggingface", "HF_TOKEN", {"choices": [{"message": {"content": "Example"}}]}),
        ]
        for provider, key, payload in cases:
            with self.subTest(provider=provider):
                response = Mock()
                response.json.return_value = payload
                with patch.dict(os.environ, {key: "example"}), patch("requests.post", return_value=response):
                    self.assertEqual(generate(provider, "example-model", "Hello"), "Example")

@unittest.skipUnless(os.environ.get("RUN_RAG_INTEGRATION") == "1", "Set RUN_RAG_INTEGRATION=1 to load MiniLM.")
class RAGIntegrationTests(unittest.TestCase):
    def test_local_index(self):
        from langchain_chroma import Chroma
        from src.rag import MiniLMEmbeddings, ingest, answer
        embeddings = MiniLMEmbeddings()
        store = Chroma(collection_name="week2_test", embedding_function=embeddings)
        self.assertGreaterEqual(ingest(store)["pdfs"], 50)
        count = len(store.get()["ids"])
        self.assertGreaterEqual(ingest(store)["pdfs"], 50)
        self.assertEqual(len(store.get()["ids"]), count)
        result = answer(store, embeddings, "How many annual leave days do full-time staff receive?")
        self.assertEqual(result["sources"][0]["id"], "NS-001")
        self.assertIn("24 days", result["answer"])
        self.assertFalse(answer(store, embeddings, "What is the capital of France?")["sources"])

if __name__ == "__main__":
    unittest.main()
