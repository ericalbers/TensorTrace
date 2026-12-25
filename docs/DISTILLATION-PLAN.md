# Distillation plan: one model with the skills of two

**Status:** steps 0 and 1 are done (2026-12-25). After step 1 the student
was changed from EuroLLM-1.7B to Qwen3-1.7B. Step 2 is done. **Written:** 2026-12-24.

## 1. Goal

Make one ordinary `.gguf` model that is good at code *and* at European languages, that anyone
can run in llama.cpp, Ollama or TensorTrace, and that may be published.

A child made by `tensortrace merge` ([manual, section 5.19](../MANUAL.md#519-merging-two-models))
cannot be that model. It needs both parents, about 12 GB of memory, and TensorTrace. In our trial
it answered 38 of 40 questions, against 37 for its better parent, so its answers are not worth
copying either. This plan trains one model on the best answers of strong teachers instead.

**The project succeeds if** the new model, compared with the model it started from:

- solves clearly more programming tasks, and
- translates clearly better (mean chrF++ of the tested directions).

"Clearly" means that the 95% interval of the gain is above zero.

Both are decided on public tests that are not used for training or for choosing between versions.

## 2. Decisions

| Question | Choice | Why |
|---|---|---|
| Which model learns (the *student*)? | Qwen3-1.7B | It solves 64% of the public code tasks, EuroLLM 15%, and is only 5 points behind EuroLLM in translation (step 1). |
| Who teaches code? | Qwen2.5-Coder-7B-Instruct | It solves 84% of the same tasks. |
| Who teaches translation? | EuroLLM-1.7B-Instruct | The better translator of the two parents. |
| Who protects everything else? | The student's own answers, from before training | Repeating them alongside the new material counters forgetting. |
| How is it taught? | On the teachers' written answers | This works across different tokenizers and lets us throw out wrong answers first. |
| What is trained? | A LoRA adapter, merged into the model at the end | Training all weights would not fit in 8 GB. |
| All at once or in turn? | One mixed training set | In [one study][modular], learning languages and Python in turn caused much forgetting; balanced mixing reduced it. |

All three models named above are under the Apache 2.0 licence. Avoid Qwen2.5-Coder-**3B**,
which has a different licence.

## 3. Will it run on this computer?

It should: an RTX 5060 Laptop with 8 GB, 30 GB of memory and 366 GB of free disk.

- **Teachers** run one at a time as Q4_K_M files: 4.7 GB for the 7B coder. They write their
  answers to disk and are not loaded during training, so their size does not add to the student's.
- **Training** is the tight part. [One paper][consumer] measured 6.2 GB for LoRA on a 1.5B model on
  an 8 GB card. The student is slightly larger (1.66B), so step 0 measures it before
  anything else is built. If it does not fit: shorter texts, then 4-bit weights (QLoRA).
- **Time:** step 0 measured under 90 minutes for one pass over 10,000 examples (details in
  section 6). If the full run still needs more than a few nights, rent a 24 GB GPU for the
  training step only; nothing else changes.

## 4. Project layout

A separate repository, `tensortrace-distill`. TensorTrace itself stays free of PyTorch.

```mermaid
flowchart LR
    P[prompts] --> T[teacher writes answers]
    P --> O[student's own answers<br/>before training]
    T --> F[run tests, drop failures]
    F --> M[mixed training set]
    O --> M
    M --> L[LoRA training]
    L --> G[merge, convert to GGUF]
    G --> E[tests against the start model]
    G --> D[TensorTrace: what changed inside?]
```

| Part | Tool |
|---|---|
| teachers' answers | llama.cpp built for CUDA (the installed `llama-cpp-python` uses the CPU only) |
| training | PyTorch for CUDA, `transformers`, `peft`, and `SFTTrainer` from TRL 1.20 |
| running generated code | `bubblewrap`, already installed: no network, no access to your files, limits on time and memory |
| export | llama.cpp's `convert_hf_to_gguf.py`, then its quantizer |

Every step reads files and writes files, so it can be repeated or resumed by itself. Versions,
seeds and settings are saved with each result.

## 5. Data

| Purpose | Source | Licence |
|---|---|---|
| code prompts | [self-oss-instruct-sc2-exec-filter-50k](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) | ODC-By |
| sentences to translate | [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) in English, French, German, Spanish, Italian and Polish | CC-BY-SA 3.0 |
| everyday questions | [aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset), the same languages | Apache 2.0 |
| **test:** code | [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) and [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) | MIT, CC-BY 4.0 |
| **test:** translation | [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) | CC-BY-SA 4.0 |

Our teachers write the code answers. For translation, EuroLLM translates real sentences. Two thirds
of the examples then teach the *human-written* side, with EuroLLM's version as the question, so the
student can become better than its teacher. Popular sets such as
Magicoder and Evol-Instruct are left out: answers from OpenAI models and a non-commercial licence
would complicate publishing.

- **Size:** start with 5,000 code examples, 5,000 translations (most of them out of English, the
  student's weak side) and 1,000 of the student's own answers. Grow only if step 3 shows that more
  data helps.
- **Filter:** only coding prompts that come with their own test are used, and the answer must pass
  it. A translation is translated back and dropped if too little of the original survives. Answers
  that are cut off, in the wrong language, or repeated are dropped too.
- **No leaks:** remove every training prompt that shares a run of 10 words with a test prompt.
- **Validation:** 5% is held back from training, and used to choose between versions. The public
  tests are run only on the start model, the teachers and the final candidate.

## 6. Steps

Each step ends with a decision, so a dead end is found cheaply.

**Step 0: does it fit?** Set up the tools. Train on 100 made-up examples for 50 steps, then merge,
convert and load the result in TensorTrace. Measure memory and speed.
*Go on if* it stays under 7.5 GB and the time estimate is acceptable.

> **Result: go on.** The heaviest setting (1,024 tokens, 4 examples at a time, LoRA rank 64) used
> 6.2 GB at about 2,000 tokens per second. One pass over 10,000 examples would take about
> 35 minutes at 400 tokens each, and under 90 minutes if every one were 1,024 tokens long. Writing
> the teachers' answers comes on top and is not measured yet. The exported Q4_K_M file knew the
> made-up facts it was trained on and passed `tensortrace parity`. The first export was broken
> without any error message, because the tokenizer's file was missing; the project now checks
> every export for that.

**Step 1: where do we start?** Run the public tests on the student and the teacher.
*Go on if* the teacher solves at least 15 points more HumanEval and MBPP tasks than the student.
Otherwise there is nothing to gain; choose another student or teacher.

> **Result: go on, but with Qwen3-1.7B as the student** (accepted).
>
> | Model | Code tasks solved (of 421) | Translation (chrF++, mean of 10 directions) |
> |---|---|---|
> | EuroLLM-1.7B | 64 (15%) | **57.3** |
> | Qwen3-1.7B | 268 (64%) | 52.2 |
> | Qwen2.5-Coder-7B | **354 (84%)** | not measured |
>
> The teacher is far ahead of both. But EuroLLM would have to learn 49 points of code just to reach
> where Qwen3 starts, while Qwen3 is only 5 points behind in translation, mostly when translating
> *out of* English (4 to 10 points). So: start from Qwen3-1.7B, learn code from the 7B coder (20
> points ahead, 95% interval 16 to 25) and translation from EuroLLM. Success would then mean clearly
> better code *and* clearly better translation than Qwen3-1.7B.
>
> The 20 code questions of our blend trial were too easy: EuroLLM passed 18 of them. They misled
> the first version of this plan, which said the 0.5B coder had little to teach EuroLLM. It solves
> 210 of these 421 tasks.
> EuroLLM and the 7B coder ran as Q4_K_M files, Qwen3 as Q8_0, which favors Qwen3 slightly.

**Step 2: data.** Write, filter and mix the examples. Read 50 of them by hand.
*Go on if* at least half of the code answers pass and the samples read well.

> **Result (2026-12-25): go on.** 4,857 of 6,000 code answers (81%) passed their test. The set
> has 10,810 examples: 4,826 code, 3,317 human-written and 1,667 teacher-written translations, and
> 1,000 of the student's own answers. 540 of them are held out for validation.
>
> Reading 53 of them by hand led to one more filter, which drops translations with a sentence cut
> at a German date, a changed number or an odd length (263 of 8,420). What remains:
>
> - **Code:** about 4 of the 22 answers read pass their test without doing all that was asked,
>   because the tests are thin.
> - **Translation:** some human pairs are loose (one side says a little more), and the teacher
>   makes an occasional grammar mistake.
> - **Own answers:** several state wrong facts. The student already believes them, so they teach
>   nothing new, but they are not reference answers. Say so if the data is published.

**Step 3: a small run.** Train on a tenth, a third and all of the data.
*Go on if* the validation score still rises with more data, and languages hold.

> **Result: not yet.** Judged on 600 coding tasks that no model was trained on and 1,000 translations:
>
> | | Start (Qwen3-1.7B) | A tenth | A third | All (10,270) | 7B teacher |
> |---|---|---|---|---|---|
> | Code tasks solved | 57.3% | 56.3% | 54.2% | 58.0% | 70.3% |
> | Translation (chrF++) | 52.5 | 50.8 | 51.5 | 52.2 | not measured |
>
> More data helps: from a third to all, code rose by 3.8 points (95%: +0.7 to +7.0) and translation by
> 0.6 (+0.1 to +1.1). But that only made up for what the small runs lost. Against the start model
> neither change is clear of chance: code +0.7 (-2.8 to +4.3), translation -0.4 (-1.1 to +0.2).
> Translation into Polish is still 2.4 lower.
>
> The teacher solves 115 tasks that the start model does not. The trained model solves 40 of those,
> but lost others. Its answers became a third shorter, and most failures still run and give a wrong
> result, so it seems to have learned the teacher's style more than its skill. The loss hardly fell after the first
> quarter of the run.

**Step 4: the full run.** Try a few settings, judged on validation only: LoRA rank 16 or 64,
two learning rates, and 30, 50 or 70% code. Too much forgetting calls for more language examples.

**Step 5: the verdict.** Run the public tests once on the chosen version, and again on its
Q4_K_M file, which is the one people will use. Compare with the start model question by question,
and report the uncertainty of every gain.

**Step 6: publish**, if section 1 is met. That needs your decision and your Hugging Face account.
Include a model card with the parents, data, licences, scores and known weaknesses.

## 7. What TensorTrace adds

- `tensortrace parity` checks that the new file is computed correctly.
- `tensortrace align` compares the student before and after, layer by layer.
- `tensortrace survey` shows which heads and neurons took on the new skill.
- `tensortrace eval` runs our 40 questions as a quick check between steps. They are too few, and
  too well known to us, to count as a result.
- `tensortrace patch` can correct single behaviors afterwards without new training.

## 8. Risks

| Risk | Sign | Answer |
|---|---|---|
| It forgets languages | translation drops in validation | more of its own answers in the mix, lower learning rate |
| 1.7B is too small for both skills | code stops improving while languages drop | accept a smaller gain, or a larger student with 4-bit weights (the paper in section 3 just fitted 7B in 8 GB) |
| It copies the teacher's mistakes | passes the easy filter, fails validation | stricter tests, several answers per prompt |
| Scores look good because tests leaked | far better on public tests than in validation | the overlap check in section 5; report both |
| Generated code does harm | | it only ever runs in the sandbox |

## 9. Later, if the simple way works

- **Learn from probabilities, not only from text.** The teacher's chances for every token carry more
  than its final answer. TRL's [GOLD trainer][gold] does this across different tokenizers, but it
  is marked experimental and needs teacher and student in memory together. That means a
  small teacher or a rented GPU.
- **More skills**, such as mathematics, with one more teacher and the same steps.
- **Any two parents:** turn the project into one command that takes a student, teachers and
  prompt files.

## 10. Needed from you

1. **The choice of skills.** This plan assumes code and European languages.
2. **Access to EuroLLM.** Its original weights are only given out after you log in to Hugging Face
   and agree to share your contact details on the [model page](https://huggingface.co/utter-project/EuroLLM-1.7B-Instruct).
   FLORES+ asks for the same. Qwen3-1.7B needs no such step.
3. **About 40 GB of disk** for models, tools and data (an estimate).

[modular]: https://arxiv.org/abs/2407.19610
[consumer]: https://arxiv.org/abs/2612.11733
[gold]: https://huggingface.co/docs/trl/gold_trainer
