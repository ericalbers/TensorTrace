# Changing a model with TensorTrace: a guide for LLM agents

Four commands let a script or an LLM agent study a GGUF model, change its weights and check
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

4. **Score it**, then vary one thing and compare:

   ```bash
   tensortrace eval MODEL --patch try1.json --tests tests.jsonl --chat
   ```

5. **Write the model** once the score is good:

   ```bash
   tensortrace patch export try1.json edited.gguf
   ```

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

## What works

- **Try the layers around the suggested one**, with `patch add --layer N`. On Qwen3-0.6B, a
  patch to answer French questions in English scored 0.2 at the suggested layer 22 and 0.64 at 21.
- **Then the strength.** `--strength 1` removes the direction; 1.5 often damages other answers.
- **Use 10 or more matched prompts per side**, and test on prompts that are in neither file.
- **Make tests hard to pass by accident.** "The capital of the United States is..." is English,
  but the wrong answer about Germany: put the fact in `expect` and the language in `avoid`.
- **Use `--chat`** in every command for instruction-tuned models, or in none.
- `share` in `contrast` is how much of the difference a part writes, not proof that it is the
  cause. Silence it (`patch add --scale L18.H12`) and score that.
- **Run one or two commands at a time.** Each holds the decoded weights: about 4.4 GB for a
  0.6B model. Many at once can exhaust the computer's memory.

## Patch operations

| `patch add FILE ...` | Does |
|---|---|
| `--scale L16.H14 L18.N2549 --factor 0` | multiplies what they write; 0 silences them |
| `--direction found.npz --layer 21 --layers 10-27 --strength 1` | takes the direction found at layer 21 out of what layers 10-27 write; a negative strength boosts it |
| `--weights TENSOR --index 5 0:10 --how set --value 0` | sets, adds to or scales single weights |

Operations apply in order. `patch show` lists them and `patch undo` removes the last. A patch
is a small JSON file that belongs to one exact model file; other models are refused.

Mixture-of-experts models are not supported by these commands.
