# What would justify adding a second search engine?

If someone asks about “billing frequency,” keyword search misses the paragraph about buyers who thought an annual price was monthly. A semantic search finds it. What happens when the user also needs the purchase figures?

I compared three ways to find evidence in the [six sample paragraphs](../notes). I wrote [20 questions and their evidence labels](questions.json) for this exercise. Each label lists the paragraphs I consider necessary. Four questions have no answer in these notes. I revised wording during development, so treat this as a diagnostic set rather than a held-out evaluation.

## Replay the comparison

From the repository root, with Python 3.10 or newer:

```sh
python3 -BS -m benchmark.run --details
python3 -BS -m unittest discover -s tests -p test_retrieval_benchmark.py
```

The first command runs the app's BM25 search and replays [recorded MiniLM similarities](scores.json). It recomputes both rankings, their combination and the scores. No model or network connection is required. The current app still uses BM25.

| First two results | Direct wording | Paraphrases | Need two passages | Complete evidence on answerable questions | Relevant passages / returned | Candidates on missing answers |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 6/6 | 0/6 | 2/4 | 8/16 | 12/20 | 3/4 |
| MiniLM | 6/6 | 6/6 | 2/4 | 14/16 | 18/32 | 4/4 |
| Hybrid | 6/6 | 5/6 | 2/4 | 13/16 | 17/32 | 4/4 |

A complete result contains every required passage. Relevant / returned counts individual passages across the 16 answerable questions. BM25 can return fewer than two when words do not match. MiniLM ranks the entire corpus even when nothing answers the question. The last column counts missing-answer queries with at least one candidate **before** the app's evidence gate. No answers were generated.

## Three failures that would change my decision

- **Add a semantic fallback?** It rescued the billing question. It also returned candidates for every unanswerable question. I’d check how often people get a convincing unsupported answer before turning it on.
- **Always combine rankings?** On the image-upload question, the word “asked” pulled the refund paragraph into the keyword ranking. Fusion promoted it over the paragraph explaining why people left. One more search can crowd out decisive evidence.
- **Buy a better model?** All three methods found both passages on two of four complex questions, but they missed different pairs. For the question about a booking surge and delays, the hybrid retrieved both. On the photo obstacle and suggested fix, MiniLM alone did. I’d first compare retrieving adjacent paragraphs with widening the result list, keeping the total text budget fixed.

These fictional cases favor deliberately varied wording. They do not estimate live error rates, latency, cost, or performance on another collection. A next test should use fresh, independently labeled questions. Compare complete evidence, correct refusals, and time to a verified answer on the same queries.

## How the offline scores were made

Each document contains its title and one paragraph. Keyword search uses [the app's scorer](../local_rag/store.py). Semantic search ranks normalized embeddings by cosine similarity. The hybrid adds 1 / (60 + rank) from each list where a paragraph appears, then breaks ties by paragraph ID. Both rankers see the same text. The test uses two results to expose competition for space. Production defaults to six.

I ran `sentence-transformers/all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` locally on CPU with ONNX Runtime 1.25.1, tokenizers 0.22.2 and NumPy 2.4.4. The optional [encoder](encode.py) checks the tokenizer and ONNX file hashes, mean-pools nonpadding tokens, normalizes each vector and rounds scores to six decimals. It reads only the bundled questions and sample notes. No model weights are included.

With an existing trusted local snapshot and these optional libraries, run `python3 -B -m benchmark.encode "$MODEL_SNAPSHOT"` to print a fresh score record. Compare with the saved scores before replacing them. Small floating-point differences may occur. The replay checks the question order and text, document IDs and document text against the stored digest.
