"""Run a small grounded-answer evaluation against the local PDF collection."""
import argparse
import json
from src.rag import ROOT, MiniLMEmbeddings, LocalGenerator, open_store, ingest, answer

CASES = [
    ("How many annual leave days do full-time staff receive?", "NS-001"),
    ("What is the nightly hotel allowance for domestic trips?", "NS-015"),
    ("When are approved expenses paid?", "NS-032"),
    ("How long is the new starter mentor program?", "NS-026"),
    ("When does the support team escalate unresolved customer issues?", "NS-040"),
    ("What is the capital of France?", None),
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true", help="Use the local FLAN quote selector.")
    args = parser.parse_args()
    embeddings = MiniLMEmbeddings()
    store = open_store(embeddings)
    ingest(store)
    generator = LocalGenerator() if args.generate else None
    rows = []
    for question, expected in CASES:
        result = answer(store, embeddings, question, generator)
        actual = result["sources"][0]["id"] if result["sources"] else None
        rows.append({"question": question, "expected_source": expected, "actual_source": actual,
                     "pass": actual == expected, **result})
    output = ROOT / "artifacts/rag-evaluation.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Source selection and abstention: {sum(r['pass'] for r in rows)}/{len(rows)}")
    print("Saved", output)

if __name__ == "__main__":
    main()
