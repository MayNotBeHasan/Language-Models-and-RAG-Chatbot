"""PDF ingestion, semantic retrieval and grounded answers."""
import os
import re
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]

class MiniLMEmbeddings(Embeddings):
    """Mean-pooled, normalized MiniLM token representations."""
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(min(4, torch.get_num_threads()))
        name = os.environ.get("MINILM_MODEL_PATH", "sentence-transformers/all-MiniLM-L6-v2")
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()

    def embed_documents(self, texts):
        import torch
        import torch.nn.functional as F
        vectors = []
        for i in range(0, len(texts), 16):
            batch = self.tokenizer(texts[i:i+16], padding=True, truncation=True,
                                   max_length=256, return_tensors="pt")
            with torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                vectors.extend(F.normalize(pooled, p=2, dim=1).tolist())
        return vectors

    def embed_query(self, text):
        return self.embed_documents([text])[0]

def load_pdfs(directory):
    documents = []
    for path in sorted(Path(directory).glob("*.pdf")):
        for page_no, page in enumerate(PdfReader(path).pages, 1):
            text = (page.extract_text() or "").strip()
            if text:
                lines = text.splitlines()
                title = lines[1].strip() if len(lines) > 1 else path.stem
                documents.append(Document(page_content=text, metadata={
                    "source": path.name, "doc_id": path.stem, "page": page_no, "title": title}))
    return documents

def open_store(embeddings, directory=None):
    return Chroma(collection_name="northstar_policies", embedding_function=embeddings,
                  persist_directory=str(directory or ROOT / ".chroma"))

def ingest(store, directory=None):
    docs = load_pdfs(directory or ROOT / "data/company-pdfs")
    if not docs:
        raise ValueError("No readable PDF documents found.")
    chunks = RecursiveCharacterTextSplitter(chunk_size=650, chunk_overlap=100).split_documents(docs)
    ids = [f"{d.metadata['doc_id']}-p{d.metadata['page']}-c{i}" for i, d in enumerate(chunks)]
    store.add_documents(chunks, ids=ids)
    return {"pdfs": len({d.metadata["source"] for d in docs}), "chunks": len(chunks)}

def retrieve(store, question, k=4):
    if not question.strip():
        raise ValueError("Enter a question.")
    return store.similarity_search_with_score(question, k=k)

def candidates(results, embeddings, question):
    items = []
    for doc, distance in results:
        text = " ".join(doc.page_content.split())
        if "Effective 1 January 2026" in text:
            text = text.split("Effective 1 January 2026", 1)[1].strip()
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text):
            if len(sentence) >= 25:
                items.append((sentence, doc.metadata))
    if not items:
        return []
    import numpy as np
    vectors = np.asarray(embeddings.embed_documents([x[0] for x in items]))
    scores = vectors @ np.asarray(embeddings.embed_query(question))
    return sorted([(float(score), text, meta) for score, (text, meta) in zip(scores, items)],
                  key=lambda x: x[0], reverse=True)

class LocalGenerator:
    """Optional local FLAN-T5 generation for selecting a grounded quote."""
    def __init__(self):
        self.model = None

    def __call__(self, prompt):
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        if self.model is None:
            name = os.environ.get("FLAN_MODEL_PATH", "google/flan-t5-small")
            self.tokenizer = AutoTokenizer.from_pretrained(name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(name).eval()
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=90, do_sample=False)
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()

def answer(store, embeddings, question, generator=None, threshold=0.28):
    results = retrieve(store, question)
    return answer_from_results(results, embeddings, question, generator, threshold)

def answer_from_results(results, embeddings, question, generator=None, threshold=0.28):
    ranked = candidates(results, embeddings, question)
    if not ranked or ranked[0][0] < threshold:
        return {"answer": "I could not find enough evidence in the policy documents.", "sources": []}
    score, sentence, meta = ranked[0]
    if generator is not None:
        context = "\n".join(text for _, text, _ in ranked[:4])
        proposed = generator("Copy one sentence exactly from the context that answers the question."
                             f"\nQuestion: {question}\nContext: {context}").strip(' \"')
        # Accept a model quote only when it exactly matches a retrieved sentence.
        for item_score, text, item_meta in ranked:
            if proposed == text and item_score >= threshold:
                score, sentence, meta = item_score, text, item_meta
                break
    source = {"id": meta["doc_id"], "title": meta["title"], "page": meta["page"],
              "file": meta["source"], "excerpt": sentence, "score": round(score, 3)}
    return {"answer": f"{sentence} [{source['id']}, p. {source['page']}]", "sources": [source]}

def build_rag_chain(store, embeddings, generator=None):
    """Compose retrieval and grounded answering as a LangChain runnable."""
    retrieve_step = RunnableLambda(lambda question: {
        "question": question, "results": retrieve(store, question)})
    answer_step = RunnableLambda(lambda item: answer_from_results(
        item["results"], embeddings, item["question"], generator))
    return retrieve_step | answer_step
