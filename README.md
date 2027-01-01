# Ask My Notes

I can usually remember the advice in a newsletter long after I’ve forgotten who wrote it. When I want to quote someone, I need their exact words and a way to find the article again.

My [first newsletter search tool](https://github.com/Karthikram398/newsletter-rag-bot) sent questions to a cloud model. It could give me a plausible answer even when the newsletters didn’t cover the subject. I wanted to keep my files on my Mac and see the passage behind each answer.

Ask My Notes searches a folder of Markdown and text files. A local model writes an answer, and Python checks the quotes and numbers against the passages it cites. You get the file name and the quote so you can judge the answer yourself.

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

Now read the rest of that paragraph. Another group had **11** buyers. If the answer swapped 18 and 11, both numbers would still appear in the evidence. That’s why I keep the quote visible even after the checks pass.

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
