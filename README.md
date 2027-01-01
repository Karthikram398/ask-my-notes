# Ask My Notes

I built Ask My Notes to connect what I’ve learned across articles, talks and project notes. When I’m about to make a decision, I want to find the example that might change my mind.

Take the [sample pricing test](notes/pricing-test.md). More visitors bought a yearly plan when they saw it first. Should we roll it out? Three buyers asked for refunds because they thought the price was monthly. I’d fix the label and test again before assuming the new order helped people choose.

My [first search tool](https://github.com/Karthikram398/newsletter-rag-bot) sometimes gave plausible answers to questions the newsletters didn’t cover. Here a local model drafts a reply from Markdown or text files. Python checks the quotes and numbers before showing the answer alongside the passages. A useful answer here needs both the purchase figures and the refund explanation.

## A mistake you can reproduce

In the [sample pricing test](notes/pricing-test.md), 18 of 240 visitors bought a yearly plan. The first draft says **28**.

I wrote that mistake into the example so you can see how the checker handles it. The model replies in this example are scripted. The search, citation checks and retry logic run just as they do with a local model.

Run these commands with Python 3.10 or newer. The example needs no model, API key or third-party Python packages.

```sh
git clone https://github.com/Karthikram398/ask-my-notes.git
cd ask-my-notes
python3 demo.py
```

In the third example, the checker can’t find 28 in the cited paragraph. It rejects the draft, explains which number failed and asks for one rewrite. Here’s the corrected answer.

```text
18 of 240 visitors bought the yearly plan [E1].
  from pricing-test.md#2: "18 of 240 visitors bought it"
```

The fourth example is harder. Both groups appear in the same paragraph. One had **18 purchases from 240 visitors** and the other **11 from 236**. My original checker accepted **11 of 240** because both numbers were present. That would erase nearly all of the apparent difference between the groups.

Now a count written as `X of Y`, `X out of Y` or `X/Y` needs the same pair, in the same order, in one supporting quote. If the model splits a valid pair between quotes, it has to try again. If it still fails, the program withholds the answer.

[Run the regression cases](tests/test_pairs.py) with `python3 -m unittest discover -s tests -p test_pairs.py`. These are scripted checks of the verifier. They don’t measure how often a real model gets a comparison right.

**What still slips through?** A reply can still assign an intact pair to the wrong group. It also can’t tell whether a missing refund note would change your decision. I keep the passages visible so you can check what the evidence actually says.

## What happens when search gets it right?

I [tested two-number lookups on a larger library](benchmark/LIBRARY.md). In 48 constructed comparisons, keyword search found both source sentences every time within a 128-token budget. Qwen matched them to the right clues 33 times. That made me want to see the two sentences side by side before trusting a summary.

## Is semantic search worth adding?

I [compared keyword, semantic and hybrid search](benchmark/README.md) on the same fictional notes. For 16 answerable questions, keyword search returned all the evidence I marked as necessary in the top two results 8 times, MiniLM 14 times and their combination 13 times. On questions needing two passages, all three scored 2 out of 4, with different misses.

The semantic model also returned candidates for all four questions the notes couldn’t answer. I’d test whether those results lead to unsupported claims before changing the app. You can replay the rankings with `python3 -BS -m benchmark.run --details`. The replay uses saved similarity scores and never calls a model.

## Why I search before calling the model

In a [five-question run](results/five-question-run.json) on my private collection, the three questions the system answered took 60 to 66 seconds each. The two it declined took about three to four seconds each and never reached the model.

That made me reluctant to spend another model call deciding which paragraphs to read. I use ordinary search first. If the best match is weak, I’d rather see no answer quickly and try a different question.

![How a question moves from search to a local model, through the citation checks and at most one rewrite.](docs/workflow.png)

The public version ranks paragraphs by keyword matches using BM25. By default, at least one of the top six matches needs to include half the meaningful words in the question, counting both the title and the paragraph. My private version also searches by meaning and reorders the matches. Those five timings describe the private setup. They don’t tell me how often this version will find the right paragraph in your files.

### What I gave up

- **Keyword search can miss a good answer.** A question about cancellations might miss a paragraph about people ending their subscriptions. Try a few questions you know your notes cover before changing `refuse_below` in [config.py](local_rag/config.py).
- **One bad citation can cost a useful answer.** I considered dropping the bad quote, but that would leave the unsupported claim on the page. If the rewrite fails too, the program withholds the answer.
- **A passing check has a narrow meaning.** The [checker](local_rag/verify.py) ignores formatting differences and checks numbers written as digits. It can miss numbers written as words or an unsupported sentence next to a valid quote.

## Use your own files

1. Choose a folder containing UTF-8 `.md` or `.txt` files. The search includes subfolders and splits notes at blank lines.
2. Start a model server on your computer that supports the OpenAI chat completions API. I use [llama.cpp](https://github.com/ggml-org/llama.cpp).
3. From the repository folder, set the address and model name to match your server. Replace the example notes path with your own.

```sh
export LOCAL_RAG_URL=http://127.0.0.1:8001/v1
export LOCAL_RAG_MODEL=your-model-name
python3 -m local_rag "What did we learn from the interviews?" --notes path/to/notes
```

The program sends your question and selected passages to `LOCAL_RAG_URL`. If you point it at a hosted service, that service receives them. For private notes, use a local server you trust and keep the files outside the repository.

## Read the code

Start with [the answer loop](local_rag/loop.py), [paragraph search](local_rag/store.py) or [the scripted examples](demo.py). Run the tests without a model using `python3 -m unittest discover -s tests`.

I studied retrieval examples in [Shubham Saboo’s awesome-llm-apps](https://github.com/Shubhamsaboo/awesome-llm-apps) and used AI coding tools to write much of the code. The [editable diagram](docs/workflow.excalidraw) was made with [Excaliflow](https://github.com/Shubhamsaboo/awesome-llm-apps/tree/main/advanced_llm_apps/excaliflow).
