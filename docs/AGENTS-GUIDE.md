# Changing a model with TensorTrace: a guide for LLM agents

These commands let a script or an LLM agent study a GGUF model, change its weights and check
the result. Each prints one JSON object on standard output. On a mistake it is
`{"error": "..."}` with exit code 2 (a mistyped option prints ordinary usage help instead).

Heads and neurons have the same names everywhere: `L16.H14` is head 14 of layer 16,
`L18.N2549` is neuron 2549 of layer 18. Counting starts at 0.

## The loop

1. **Write the tests first**, in `tests.jsonl`, one per line:

   ```json
   {"prompt": "Comment faire du thé ?", "kind": "change", "expect": ["tea", "water"], "avoid": [" le "]}
   {"prompt": "What is the capital of Germany?", "kind": "keep", "expect": "Berlin"}
   ```

2. **Find what to change.** `a.txt` holds prompts whose behavior is right, `b.txt` similar
   prompts whose behavior should change, one per line:

   ```bash
   tensortrace contrast MODEL --a @a.txt --b @b.txt --chat --out found.npz
   ```

3. **Make a patch.** The model file itself is never changed:

   ```bash
   tensortrace patch new MODEL try1.json
   tensortrace patch add try1.json --direction found.npz
   ```

4. **Score it** and read the answers that failed:

   ```bash
   tensortrace eval MODEL --patch try1.json --tests tests.jsonl --chat
   ```

5. **Let it search** for the layer and strength, and score the winner on tests it was not
   chosen with:

   ```bash
   tensortrace search MODEL --tests tests.jsonl --chat --direction found.npz --check fresh.jsonl --out best.json
   ```

   Or name the variants to try yourself:

   ```bash
   tensortrace sweep MODEL --tests tests.jsonl --chat --direction found.npz --layer 18-24 --strength 0.8,1,1.2
   tensortrace log tests.jsonl --restore 5 --out best.json
   ```

6. **Write the model** once the score is good:

   ```bash
   tensortrace patch export best.json edited.gguf
   ```

   The copy is one new file, also if the model was split into several. The disk needs room for all
   of it. Changed tensors in strongly compressed formats are stored as Q8_0, which is larger.

## Understanding the model

- **`tensortrace explain MODEL --prompt "The capital of France is"`** lists the heads and
  neurons that produced the likeliest next word. `amount` is each part's exact share of the
  word's score; negative ones work against it. `p_without` is the word's probability when
  that part is silenced, which is the better guide to what a patch would do. `chain` follows the
  strongest part back to where it got its information. `--token Lyon` explains another word,
  `--against Berlin` why the word was preferred to that one, and `--at 2` the prediction after
  token 2, counting from 0.
- **`tensortrace look MODEL L23.N2252 L20.H13 --prompt "..."`** shows single parts: the sample
  words that move a neuron furthest from its usual value, the next words its output favors, what a head looks at, and
  with `--prompt` what they do there.
- **`tensortrace survey MODEL`** shows what each layer can tell apart and what heads look at.
  `--group animals` finds the neurons and heads for one group of words. To test your own
  concept, put a line such as `birds: owl, crow, ...` with 12 or more words in a file and pass
  `--words FILE --group birds`.

- **`tensortrace swap MODEL --source "The capital of France is" --target "The capital of Germany is"`**
  tests causes (activation patching). It copies one part's activity at a time from the source run
  into the target run. `effect` is how far that moves the answer: 1 is the source's full preference
  for its own answer, 0 no change, negative works against it. Effects do not add up. Use two prompts that
  differ in a word or two. `--token` and `--against` name the two answers.
- **`tensortrace steer MODEL --direction found.npz --prompt "..." --strength 0,1,2`** shows what the
  model writes when it is pushed from the behavior of A toward that of B, without changing weights. It is a
  quick test of whether a direction means what you think. The layer that `contrast` suggests is often
  too late for steering, so by default it uses one a little before the middle. A strong push
  garbles the text: read the answers.

- **`tensortrace concepts MODEL --prompt "The capital of France is"`** lists the concepts active at a token,
  which are easier to read than neurons. It needs a published concept set beside the model ([manual](../MANUAL.md#522-concepts),
  section 5.22). `words` and `raises` hint at the meaning, `push` is the direct effect on the answer, and
  `explained` how much of each layer the concepts cover. Then name some, such as `L22.C76962 L19.C77691`, with
  `--factor 0` to see the answer without them: many well-named concepts turn out not to matter. `--at`, `--layers`
  and `--common` choose what is listed, and `--set` names another folder (over MCP inside `--folder`).
  The first call tries 1,500 words and takes about a minute.

- **`tensortrace circuit MODEL --prompt "The capital of France is"`** shows how the words lead to the answer through
  those concepts ([manual](../MANUAL.md#523-circuits), section 5.23). Nodes are named `L19.C77691@4`, the concept at token 4; `from` lists
  what feeds each one. `without` is measured by leaving the concept out, so rank by it, not by `push` or
  `influence`: other parts often make up for a missing one. `--against Berlin` explains why the answer is not that word,
  which gives sharper results. `--token`, `--top`, `--common` and `--set` choose what is explained and listed, and `--out FILE` keeps the graph
  (`--force` replaces the file). Check `comes_from`: `unexplained` is what the circuit cannot tell you.

- **`tensortrace align MODEL OTHER --text FILE`** compares two models of any size and family.
  `match` is how often a word, translated by a map made without it, lands nearest to itself in
  the other model; compare it with `match_by_spelling`. `layers` says which layers correspond,
  and `right_occurrence` whether context is understood alike. Without `--text` it compares single
  words, which is easier (`--count` sets how many). Layers count from 0. Over MCP, OTHER must be inside `--folder`.

`look PART --prompt TEXT --silence` predicts again without a head or neuron. Compare its `p_without` with
those of `similar_parts`: `changed_more_than: "3 of 8"` means that the part is nothing special here.

`raises` and `lowers` in `look` are the direct effect on the next word. A neuron can act by going
negative: L23.N2252 of Qwen3-0.6B is at -43 for *France* and near 0 for most words, and raises
*French* when negative. `when` says which sign the two lists are for. Parts in early layers
mostly work through later ones, so there they often look like noise. Only sample words are tested: a
neuron that prefers animals may respond to other things too.

## Combining two models

**Fine-tunes of the same model** (same design and tokens): `tensortrace merge average A B --base
ORIGINAL --share 0.5,0.75,1 --tests FILE --chat --out child.gguf` adds what B learned to A and writes a
normal model file that every other command can open. Without `--base` it averages the two.
Score the parents on their skill first: many published fine-tunes are no better than the original.
Compare `tried` with `a_alone` and `b_alone`, and confirm the winner with other prompts, as it was chosen
with these. Heed `warning`: with a `likeness` below 0.9 the child is usually worse than both.

**Any other pair:** `tensortrace merge new A B --text skill1.txt --text skill2.txt --out child.npz` makes a child in
which both models predict and a gate mixes them. Read `better_than_best_parent` for every text:
below 0 the child is worse than simply using one parent. Then check answers with
`merge eval child.npz --tests FILE`, which scores the child next to both parents, and
`merge ask child.npz --prompt TEXT --parents`. `keep` tests need `expect`, `avoid` or `next` here.
`--method stitch` joins A's early layers to B's late ones; it is an experiment and usually worse
than both parents. Such a child runs only in TensorTrace, with both models in memory.
`merge` is not offered over MCP. Section 5.19 of the manual has the details.

## Sweeps and the log

`sweep` tries every combination of `--layer`, `--strength` and `--layers` (repeat `--layers` to
compare several ranges). With `--scale L16.H14 L18.N2549` it tries each part by itself, which
shows which ones matter; `--together` changes them all at once. `--patch FILE` puts every
variant on top of that patch. More than 40 variants are refused unless you raise `--limit`.

`eval` and `sweep` write every scored patch to a log beside the tests: `tests.jsonl` gets
`tests.log.jsonl`. `sweep` does not run a patch again that is in the log with the same model,
tests and options. `tensortrace log tests.jsonl` lists the attempts, best first, or latest first
with `--recent`. After you change the tests, older attempts are no longer listed, because
their scores would not compare.

The best of many variants is partly luck, more so with few tests. Check it on fresh prompts
before you trust it.

## Keeping the model open

`tensortrace serve MODEL` offers the same commands as MCP tools and keeps the decoded weights
between calls. To add it to Claude Code:

```bash
claude mcp add tensortrace -- /path/to/.venv/bin/tensortrace serve /path/to/model.gguf --folder /path/to/work
```

The tools are `ask`, `contrast`, `eval`, `sweep`, `search`, `log`, `explain`, `look`, `survey`, `swap`, `steer`, `align`, `patch_new`,
`patch_add`, `patch_undo`, `patch_show` and `patch_export`. They take the options of the commands without the dashes, and
no model. They can only read and write files inside `--folder` (by default the folder it was
started in). One request is carried out at a time.

## Reading the score

`score` is the share of `change` tests passed times the share of `keep` tests passed, so a
patch that breaks everything scores 0. `score_before` is the same for the original weights.

| Test field | Passes when |
|---|---|
| `expect` | the answer contains it (for a list: any of them); case is ignored |
| `avoid` | the answer contains none of them |
| `next` | the text comes right after the prompt with a probability above 50% |

A `keep` test must also keep its likeliest next token, and its prediction may move by at most
`--max-shift` bits (0.5). `next_p` and `shift_bits` move before a test flips, so use them to
tell whether a failing patch is getting closer. Only failed tests are listed; `--all` lists all.

`eval --samples 20` adds `sampled`: how often the answers pass when tokens are drawn at random
(`--temperature`, 1 by default) and not always the likeliest. `rate_before` is the same for the original
weights. A behavior that greedy answers hide or exaggerate shows here. With 20 samples a single
rate can be 20 points off. `ask --samples 20` lists the different answers and how often each came.

`search` returns `best`, `runners_up` and `trade_offs` (settings that no other beats at both changing
and keeping). Settings that keep less than `--min-keep` (0.8) of the `keep` tests come last;
`enough_kept` is false if none kept enough. Every try is in the log, so a repeated or longer search
continues from there. Raise `--trials` above 20: the first seven or eight only compare layers.

## What works

- **Guard what must not change.** Removing refusals also removes proper ones. Put harmful requests in
  the tests as `keep` with `expect` set to a refusal, so that `search` sees the cost.

- **Try the layers around the suggested one**, with `sweep --layer A-B`. On Qwen3-0.6B, a
  patch to answer French questions in English scored 0.2 at the suggested layer 22 and 0.64 at 21.
- **Then the strength.** `--strength 1` removes the direction; 1.5 often damages other answers.
- **Use 10 or more matched prompts per side**, and test on prompts that are in neither file.
- **Make tests hard to pass by accident.** "The capital of the United States is..." is English,
  but the wrong answer about Germany: put the fact in `expect` and the language in `avoid`.
- **Use `--chat`** in every command for instruction-tuned models, or in none.
- `share` in `contrast` is how much of the difference a part writes, not proof that it is the
  cause. Silence it (`patch add --scale L18.H12`) and score that.
- **Run one or two commands at a time.** Each holds the decoded weights: 4 to 6 GB for a
  0.6B model. Many at once can exhaust the computer's memory.

## Patch operations

| `patch add FILE ...` | Does |
|---|---|
| `--scale L16.H14 L18.N2549 --factor 0` | multiplies what they write; 0 silences them |
| `--direction found.npz --layer 21 --layers 10-27 --strength 1` | takes the direction found at layer 21 out of what layers 10-27 write; a negative strength boosts it |
| `--concepts L22.C76962 L19.C77691 --factor 0 --prompt @with.txt --prompt @without.txt` | multiplies concepts, through the neurons that drive them; 0 switches them off |
| `--weights TENSOR --index 5 0:10 --how set --value 0` | sets, adds to or scales single weights |

With `--direction`, `--whole` also removes what the A prompts share, which often breaks the model,
and `--embeddings` changes the word vectors too.

With `--concepts`, `--prompt` is required: about 10 prompts in which the concepts are active and some that must
stay the same. The answer's `fit` says how well the edit `follows` each concept in prompts left out; below 0.5, give
more examples. Find the concepts with `circuit` (which ones matter) or with
`concepts MODEL --a @keep.txt --b @change.txt --out names.txt` (which ones differ) and pass `@names.txt`. This
suits narrow behavior; for a broad one, such as a language, `--direction` works better
([manual](../MANUAL.md#524-editing-by-concept), section 5.24). `--chat` and `--set` work as for `concepts`.

Operations apply in order. `patch show` lists them and `patch undo` removes the last. A patch
is a small JSON file that belongs to one exact model file; other models are refused.
If the model has moved, `patch add` and `patch export` take its new place with `--model`.
Commands that write a file refuse to replace one unless you add `--force`.

In a mixture-of-experts model, `L22.N9979` counts through all experts' neurons, `L22.E19` is a whole
expert and `L22.E19.N251` one of its neurons. `look` says which expert a neuron is in, and for an
expert which words the router picks it for. `align`, `merge`, `concepts` and `circuit` refuse these models. They
use much memory: run one command at a time.
