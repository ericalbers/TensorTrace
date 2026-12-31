# TensorTrace, for AI agents

TensorTrace shows what happens inside open-weight language models in GGUF format, explains their
predictions, and edits their weights.

## Using it to study or change a model

Read [docs/AGENTS-GUIDE.md](docs/AGENTS-GUIDE.md). Every analysis and patching command prints one JSON
object; `tensortrace serve MODEL.gguf --folder WORK_FOLDER` offers them as MCP tools.
[llms.txt](llms.txt) is a short summary with the list of commands, supported models and limits.

```bash
pip install -e ".[tokenizer]"
tensortrace explain MODEL.gguf --prompt "The capital of France is"
```

Run one model at a time: a 0.6B model needs about 4 GB of memory, a 35B one over 16 GB.

## Changing this repository

```bash
pip install -e ".[dev,viz,tokenizer,yaml]"
ruff check .
QT_QPA_PLATFORM=offscreen pytest -q      # needs no model file; opens no windows
```

- Start with [docs/ONBOARDING.md](docs/ONBOARDING.md); section 10 says where to make common changes.
  [ARCHITECTURE.md](ARCHITECTURE.md) has the rules the design depends on.
- `gguf`, `exec`, `edits` and `analysis` must not import Qt or PyVista.
- A new command or option must be described in [MANUAL.md](MANUAL.md); a test checks that.
- After a change to the math, compare a real model with llama.cpp: `tensortrace parity MODEL.gguf`.
- Never overwrite a model file. Edits are saved as a new one.
