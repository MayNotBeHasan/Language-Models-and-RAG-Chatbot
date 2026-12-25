# Generative AI & LLM Development — Week 2

This project combines character-level language model training with a local,
document-grounded knowledge base. It includes the written assignment, executed
Jupyter notebooks, a saved PyTorch model, 61 fictional policy PDFs and a
LangChain/ChromaDB chat application.

## What is included

- [Assignment 2](assignment/Assignment-2.pdf) explains the dataset, bigram model,
  loss, sampling and self-attention.
- [Character generator](notebooks/Character-Level-Text-Generator.ipynb) trains
  and saves the model, plots loss and generates ten continuations.
- [RAG lab](notebooks/RAG-and-LangChain-Lab.ipynb) indexes PDFs, answers with
  citations, compares memory strategies and invokes a three-tool agent.
- [API examples](notebooks/LLM-API-Examples.ipynb) show optional OpenAI, Gemini,
  Claude and Hugging Face Inference Providers requests.
- [RAG guide](docs/RAG-Guide.md) describes retrieval, memory and tool routing.
- [Evaluation results](artifacts/rag-evaluation.json) record source selection
  and abstention on six questions.

## Windows setup

Install Python 3.11 or newer. The notebooks and tests were run on Windows with
Python 3.13 and CPU inference. From PowerShell in the cloned repository folder run

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
& .\.venv\Scripts\python.exe -m notebook
```

Open a notebook and choose **Run All Cells**. The character notebook writes
its checkpoint, vocabulary, loss history, chart and samples to `artifacts/`.
The RAG notebook downloads MiniLM and FLAN-T5-small on first use. Internet access
and several hundred megabytes of disk space are needed. Subsequent runs use
the local model cache. No paid API is required for the core project.

## Run the chat

From the repository root

```powershell
& .\.venv\Scripts\python.exe -m src.chat --web
```

Open `http://127.0.0.1:8765` in your browser. Ask, for example, “How many annual
leave days do full-time staff receive?” Select a memory mode to start a new
session. Source links open the corresponding PDF. The local web app is intended
for one user at a time. Stop it with Ctrl+C.

For terminal chat

```powershell
& .\.venv\Scripts\python.exe -m src.chat --memory window
```

Choose `buffer`, `window` or `summary`. Type `/reset` to clear the current
conversation and `/quit` to exit.

To index your own text-based PDFs, point the app at a folder. Use a fresh
database directory when the collection changes to avoid retaining old passages.
Scanned PDFs require OCR before ingestion.

```powershell
& .\.venv\Scripts\python.exe -m src.chat --web --pdf-dir .\my-pdfs --db-dir .\.chroma\my-collection
```

## Results and limitations

The bigram model trained for 800 steps. Training loss changed from 4.6802 to
2.3696 and validation loss from 4.6466 to 2.4022. The saved model and ten
generated samples are in `artifacts/`. A bigram sees one preceding character,
so its samples often contain invented words.

The RAG evaluation selected the expected source for five policy questions and
declined one unrelated question. This small test does not establish general
accuracy. The local generator proposes a verbatim sentence. The pipeline checks
it against retrieved text and falls back to the highest-scoring sentence.
The similarity threshold can miss relevant evidence or select an irrelevant passage.

The agent uses explicit command prefixes for predictable tool selection.
Wikipedia search requires internet access. The optional hosted API adapters
were tested with simulated responses. Live calls were not made and may cost money.
Set the relevant environment variables shown in the API notebook and choose
an available model before enabling a live request.

## Tests

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
$env:RUN_RAG_INTEGRATION = "1"
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe -m src.evaluate_rag --generate
```

The integration test loads MiniLM. The evaluation command writes
`artifacts/rag-evaluation.json`. Omit `--generate` to test retrieval with the
extractive fallback alone. The first test command skips the integration test.

## Project structure

```text
assignment/             Written assignment
artifacts/              Trained model, losses, samples and RAG results
data/                   Training splits, source notes and 61 policy PDFs
docs/                   RAG and LangChain guide
notebooks/              Three executable notebooks
src/                    Model, retrieval, memory, agent and chat modules
tests/                  Unit and optional integration tests
requirements.txt        Python dependencies
```

See [data sources](data/SOURCES.md) for the public-domain text attribution and
the fictional policy corpus description.
