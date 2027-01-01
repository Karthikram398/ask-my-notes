# What happens after search finds both passages?

I often want to compare two numbers from different notes. Before I’d trust a summary, I’d want to know whether it matched each number to the right claim.

In one test, keyword search put both passages in front of Qwen **48 times out of 48**. Qwen picked the right pair in the right order **33 times**. Nine selections were wrong and six replies didn’t follow the format. I could rule out missing passages in those 15 cases. The order and the other passages may still have mattered.

## The test I ran locally

I selected 1,143 sentences from my reading library. Each contained one percentage. I made 24 pairs from within documents and 24 across documents. For each sentence I kept alternating content words, up to eight, as clues. The task was to recover both original sentences and match each percentage to its clue.

I also repeated 16 tasks with one target removed from the candidates. I wanted to know whether the system would stop when it could only support half the comparison.

These are constructed lookups. Copying words favors keyword search. The original sentence is the scoring key even if another passage sounds plausible. This test says little about how well the app answers open-ended questions. Only aggregate results are public.

## Where the second passage went

With three slots, BM25 keyword search found both targets on 48 tasks, MiniLM on 17 and reciprocal rank fusion on 32. Keeping MiniLM’s first two results and adding the next distinct hybrid result reached 26. Using one of three slots to correct a weak starting pair often left a target out.

I then capped evidence at 128 MiniLM tokens per question. I considered up to 50 candidates and took whole sentences in rank order, skipping any that wouldn’t fit. Every target pair could fit together. I repeated the test with just the first three words of each clue.

| Both passages retrieved | Longer clues | Short clues |
|---|---:|---:|
| BM25 on the whole question | 48/48 | 44/48 |
| BM25 on each half, alternating results and dropping duplicates | 48/48 | 46/48 |
| MS MARCO MiniLM cross-encoder reranking the first 12 BM25 matches | 47/48 | 39/48 |

Splitting helped on short clues. I supplied the boundary between the two halves. Detecting that boundary in a real question is still an open problem. Reranking added about 34 milliseconds per short query on this machine and lost five pairs compared with BM25. I’d leave it off for this task.

## Would the model admit a number was missing?

I gave a local Qwen4-35B-A3B model the same three hybrid candidates in the same shuffled order for each case with two different instructions. Then I tried the selection task with the fixed-budget BM25 results.

| Task | Correct / wrong / refused / invalid on 48 original tasks | Refused / wrong / invalid on 16 with a target removed |
|---|---:|---:|
| Return sources and percentages, hybrid | 13 / 5 / 3 / 27 | 7 / 0 / 9 |
| Pick sources only, hybrid | 24 / 14 / 0 / 10 | 0 / 7 / 9 |
| Pick sources only, BM25 | 33 / 9 / 0 / 6 | 0 / 9 / 7 |

Two of the five wrong replies in the first row gave a number the cited sentence didn’t support. A reply that failed parsing earned no credit for refusing. With the source-only prompt, more replies parsed, but seven of the 16 incomplete hybrid cases produced wrong pairs. I changed both the instructions and the output limit.

## What I’d use for a lookup

I tried a strict rule. For each clue, exactly one retrieved sentence had to contain all its search terms. The two matches had to be distinct. Python then read the percentages directly.

With longer clues this returned 47 correct pairs, declined one answerable task and declined all 16 incomplete ones. With short clues it returned 41 correct pairs, declined six answerable tasks and got one wrong. Even an exact word match can point to the wrong claim.

With the index warm, keyword search through Qwen selection took **303 ms at the median and 386 ms at the 95th percentile** on the 48 answerable tasks. Rechecking and rerunning strict lookup on flagged outputs took about **1.2 ms** at the median in a separate replay. Running strict lookup alone took about **1.3 ms** at the median. These are machine timings. I haven’t measured how long a person spends checking the answer.

For this narrow lookup I’d show the two matching sentences and let the reader compare them. For a broader question I’d test whether the answer preserves what each number measures, especially when the two sources use different baselines. The app’s default search is unchanged.
