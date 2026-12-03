# LiteratureExplorer RAG evaluation

Black-box evaluation of the LiteratureExplorer RAG endpoint: output quality with Ragas, and system tests through the API.

> This README is being written as the work progresses. Setup, commands and results sections are added as each part is finished.

## Pilot: response format of the endpoint

Five requests, logged in `data/raw/pilot.jsonl` (all HTTP 200, first attempt). The pilot question "What is retrieval-augmented generation and why is it used?" was used only here and is excluded from the test set.

| Request | Route | Latency |
|---|---|---|
| Exact title "Attention Is All You Need" | `/v1/context` | 1.29 s (first call of the session) |
| Pilot question | `/v1/context` | 0.42 s |
| Pilot question | `/v1/chat/completions` | 1.61 s |
| Pilot question, repeated | `/v1/context` | 0.46 s |
| Pilot question, repeated | `/v1/chat/completions` | 1.09 s |

**Does `/v1/context` return a document name or other metadata?** Yes. The response is `{"query": ..., "contexts": [...]}`. Each chunk has `text`, `score` (similarity, higher is closer), `source` and `page`. `source` is the file name exactly as in the source ZIP, for example `001 - Attention Is All You Need.pdf`, so a chunk maps directly to its `doc_id` through the file number. No text matching is needed.

**How many chunks per query, and how long are they?** 5 chunks for both queries (top-k = 5). Chunk length ranged from 67 to 1,386 characters (10 chunks in total). For the title query, rank 1 was page 1 of the right paper, and ranks 2 to 5 came from other papers. Some chunks are reference-list fragments: rank 4 of the title query, and ranks 2 and 5 of the pilot question (the 67-character chunk is a single citation). The coverage probe will measure how often this happens.

**Does the chat route return the chunks or sources it used?** Yes. Besides the OpenAI-style `choices[0].message.content`, the chat response contains `contexts` (same fields as above) and `sources` (the list of file names). For the pilot question, the chat route's `contexts` were identical to those from `/v1/context`: same chunks, order, text, page and score.

**Does the same query return the same chunks twice?** Yes for retrieval: the repeated `/v1/context` call returned the same 5 chunks with identical scores, and so did the chat route's `contexts`. The generated answer was not identical: 630 and 631 characters, worded slightly differently. Retrieval looks deterministic, generation does not. The determinism test measures this on more questions.

**Sending the same request again makes no network call.** Rerunning `src/pilot.py --live` served all 5 from cache, and the request count stayed at 5.
