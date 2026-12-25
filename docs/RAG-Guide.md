# RAG and LangChain guide

## Pipeline

1. Read each PDF page with pypdf and attach its document ID, title and page.
2. Split the text into overlapping chunks using LangChain.
3. Encode chunks with normalized MiniLM embeddings and store them in Chroma.
4. Embed the question and retrieve nearby chunks by vector similarity.
5. Rank sentences in the retrieved chunks against the question.
6. Ask local FLAN-T5-small to copy a relevant sentence. Accept a proposed quote
   only when it exactly matches a retrieved sentence. Otherwise use the top
   ranked sentence.
7. Return the sentence and its document ID and page. Decline when the best
   sentence score is below the configured threshold.

The embedding model maps text to vectors. Similarity can identify related wording,
but a close vector is not proof that a passage answers the question. The answer
is extractive, so it can omit useful details. Review the linked source.

## Memory

Buffer memory retains all turns in a list of LangChain messages. Its context grows
with the conversation. Window memory retains only the latest two turns in the
chat app. Summary memory compresses older turns with the local model and retains
the latest turn. Summaries can lose details. The chat app adds recent context
for simple follow-up questions beginning with phrases such as “and” or “what about”.
Sessions live in memory and reset when the process stops.

## Agent tools

The LangChain agent has three tools. A deterministic chat-model adapter routes
explicit commands so the exercise works without a hosted model.

- `calculate: 3*4+2*2` invokes the arithmetic calculator.
- `search: solar energy` queries Wikipedia's OpenSearch API.
- `document: annual leave days` retrieves policy passages from Chroma.

The router is a teaching implementation. It does not infer a multi-step plan.
The Wikipedia tool returns public background links and requires internet access.

## Hosted APIs

The API notebook calls provider endpoints only when `RUN_LIVE` is enabled.
Choose an available model and set its environment variables in your local
session. Usage may be billed by the provider.

- [OpenAI text generation](https://developers.openai.com/api/docs/guides/text)
- [Gemini generateContent](https://ai.google.dev/api/generate-content)
- [Claude Messages API](https://platform.claude.com/docs/en/api/messages)
- [Hugging Face chat completion](https://huggingface.co/docs/inference-providers/tasks/chat-completion)

## Further reading

- [LangChain Chroma integration](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma)
- [LangChain short-term memory](https://docs.langchain.com/oss/python/langchain/short-term-memory)
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [FLAN-T5-small model card](https://huggingface.co/google/flan-t5-small)
