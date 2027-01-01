# Ask My Notes

Ask your own files a question. A model running on your computer writes the answer and shows you the lines it came from. If your notes don't cover it, it says so.

(AI people call this RAG: search first, then let the model answer from what was found.)

**In short**

- **The problem:** I read a lot of newsletters and can never find the one line I need. When I asked an AI, I couldn't tell a real quote from an invented one.
- **What I built:** a small loop that says "my notes don't cover this" before it guesses, and rejects an answer if a quote or a figure in it isn't in my notes.
- **What I learned:** the two steps that helped most, saying no and checking the answer, don't need AI at all.

![Workflow. Search my notes, check that they cover the question, let the local model write, then check every quote and number. One retry if the check fails.](docs/workflow.png)

## Try it in a minute

You need Python 3.10 or newer. There is nothing to install.

```sh
git clone https://github.com/Karthikram398/ask-my-notes.git
cd ask-my-notes
python3 demo.py
```

The demo asks three questions about three made-up notes. This is the third one:

```text
The model gets a number wrong
Q: How many visitors bought the yearly plan?

18 of 240 visitors bought the yearly plan [E1].
  from pricing-test.md#2: "18 of 240 visitors bought it"

  search   free          2 chunks
  gate     free          best match 0.80, good enough
  write    1 model call
  check    free          numbers asserted but absent from the cited evidence: 28
  rewrite  1 model call
  check    free          grounded
```

The first draft said 28. The checker couldn't find 28 in the note, sent the draft back once, and the second one passed. (A chunk is a paragraph from the notes. The gate decides whether the notes cover the question. Grounded means every quote and number was found.) In the demo I wrote the model's replies by hand so you can see the failure every time. The search, the gate and the checker are the real code.

## Use it on your own notes

1. Put some `.md` or `.txt` files in a folder.
2. Start a local model with an OpenAI-compatible server. I use [llama.cpp](https://github.com/ggml-org/llama.cpp).
3. Tell the loop where the server is, then ask.

```sh
export LOCAL_RAG_URL=http://127.0.0.1:8001/v1
export LOCAL_RAG_MODEL=your-model-name
python3 -m local_rag "What did we learn from the interviews?" --notes path/to/notes
```

## Why I built it

My [first version](https://github.com/Karthikram398/newsletter-rag-bot) sent every question to a cloud model. It found good material. But nothing checked the answer, and it answered questions my notes never covered.

I wanted three things from the next one. My notes stay on my Mac. Every answer comes with quotes I can look up. And "I don't know" is an acceptable answer.

## How it works

1. **Search.** Find the paragraphs that best match the question.
2. **Gate.** If nothing matches well, stop here and say so. The model never runs.
3. **Write.** Give the model the best paragraphs. Ask for a short answer with word-for-word quotes.
4. **Check.** Look for every quote, and every number written in digits, in the paragraphs it cited.
5. **Retry once.** If the check fails, tell the model exactly what was wrong. If it fails again, show no answer.

One bad quote rejects the whole answer. I first thought about deleting just the bad quote, but the claim it was supposed to support would still be sitting there.

## What I tried before this

I had an AI coding tool read 26 RAG examples in [awesome-llm-apps](https://github.com/Shubhamsaboo/awesome-llm-apps), without running them, and asked one thing of each idea: is it worth the wait on my Mac? One model call took 40 to 60 seconds with the model I had then, Qwen3.8-27B. Searching my whole library took under two.

| Idea | Did I keep it? | Why |
| --- | --- | --- |
| Refuse before calling the model | Yes | It's the only idea that makes things faster |
| Check quotes and numbers in code | Yes | Free, and it gives the same verdict every time |
| One retry that says what failed | Yes | It only costs time when something is wrong |
| Ask the model where to search first | No | It spends seconds to speed up a search that's already fast |
| Grade each paragraph with the model | No | Ten paragraphs means ten more calls |
| Ask several times and merge the answers | No | Five calls, one after another, on one machine |

## What went wrong

- **The checker rejected a true quote.** The note had bold text and the model left out the asterisks. Now the checker ignores formatting.
- **My number check had a hole.** It caught a wrong 28 and waved through 28k, $28M and 28th. A reviewer found it by trying to cheat, just before I published this. Those cases are tests now.

## How I know it works

I ran five questions through my private version in December 2026, on a 48 GB MacBook Pro with Qwen3.8-27B:

| Question | What happened | Model calls | Time |
| --- | --- | ---: | ---: |
| 3 my notes cover | All answered, 5 to 8 checked quotes each | 1 each | 60 to 66 s |
| 2 they don't | Both refused | 0 | 3 to 4 s |

Five questions is a smoke test. It tells me the loop behaves, and nothing yet about how often the answers are good. The [raw results](results/five-question-run.json) are here.

That was my private version. I haven't timed this smaller public one with a real model yet. Its tests run without one:

```sh
python3 -m unittest discover -s tests
```

## What it can't do

- **It only checks numbers written as digits.** "Twenty-eight" would get past it.
- **One good quote is enough to pass.** A second sentence with no source can slip through.
- **It checks that words and numbers exist, and can't tell whether they mean what the answer says.** If a note has both 18 and 11 in it, swapping them would pass. You still need to read the quote.
- **The search here is simple.** It matches words. My private version also matches meaning and re-ranks the results, over about 60,000 passages I can't share because other people wrote them.
- **The cut-off for "my notes don't cover this" suits the sample notes.** Try ten of your own questions and adjust `refuse_below` in [config.py](local_rag/config.py).

## What I used

| Part | Choice |
| --- | --- |
| Language | Python, standard library only |
| Model | Any OpenAI-compatible local server. I ran Qwen on llama.cpp |
| Search | BM25 keyword search |
| Diagram | [Excaliflow](https://github.com/Shubhamsaboo/awesome-llm-apps/tree/main/advanced_llm_apps/excaliflow), editable [source](docs/workflow.excalidraw) |
| Building it | AI coding tools wrote most of the code. I chose what to keep, what to drop and what counts as a pass |

## Where things are

| File | What it does |
| --- | --- |
| [demo.py](demo.py) | The three-question demo |
| [local_rag/loop.py](local_rag/loop.py) | The five steps, in order. Start here |
| [local_rag/verify.py](local_rag/verify.py) | The quote and number checks |
| [local_rag/store.py](local_rag/store.py) | The search |
| [notes/](notes) | Three made-up notes to play with |
