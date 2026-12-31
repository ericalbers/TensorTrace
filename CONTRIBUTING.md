# Contributing to TensorTrace

Bug reports, ideas and code are welcome.

## Report a bug or suggest something

Open an [issue](https://github.com/ericalbers/TensorTrace/issues/new/choose). For a bug, say which model file you used
(name and quantization), the command or the steps in the window, and the full error message. For
wrong numbers, add the output of `tensortrace parity MODEL.gguf`, which compares them with llama.cpp.

For a security problem, write to <eric@ericalbers.com> instead of opening an issue.

## Change the code

1. Read [docs/ONBOARDING.md](docs/ONBOARDING.md): a guided tour of the code, with diagrams and
   where to make common changes. [ARCHITECTURE.md](ARCHITECTURE.md) has the rules the design depends on.
2. Set it up in a clone of the repository:

   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev,viz,tokenizer,yaml]"
   ```
3. Before you open a pull request, run what the automatic checks run:

   ```bash
   ruff check .
   QT_QPA_PLATFORM=offscreen pytest -q      # needs no model file; opens no windows
   ```

A change needs a test that fails without it. A new command or option needs a place in
[MANUAL.md](MANUAL.md); a test checks that. A change to the math needs a comparison with llama.cpp
on a real model.

By contributing you agree that your work is released under the [MIT License](LICENSE).
