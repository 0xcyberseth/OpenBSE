# Team rules (read before you touch anything)

Repo: `/home/user/behavior-engine` (src layout, package `behavior_engine`).
Python env: `source /root/.venv/bin/activate` (already has the package installed in editable mode
plus torch, transformers, zarr 3, pyarrow, pandas 3, numpy 2, scipy, scikit-learn, pytest, ruff).
Code must run on Python >= 3.11.

## Hard rules
1. **Do not edit `src/behavior_engine/core/`.** It holds the frozen M1 interfaces (config, types,
   interfaces, layers, registry). If you believe a core change is needed, implement around it and
   explain the proposed change in your final report. The lead decides.
2. Touch only the files your task lists (plus new test files for them). Other people are working in
   parallel on other files.
3. No network model downloads. Hugging Face hub is unreachable. For real models in tests use
   `behavior_engine.testing.tiny.make_tiny_model` or the `tiny_models` fixture in `tests/conftest.py`.
4. Every public function gets a docstring; every behaviour gets a test. Tests must be deterministic
   and run on CPU in seconds. Cover edge cases and error paths, not only the happy path.
5. Before reporting, run and make pass:
   `python -m pytest -q <your test files>` then `python -m pytest -q` (whole suite),
   `ruff check src tests` and `ruff format src tests`.
6. Do not `git commit`. The lead commits after the supervisor's review.
7. Never weaken, skip or delete a test to get green. If something cannot be made to pass, say so.

## Final report format
- Files created/changed.
- Public API (signatures).
- Test command output (last lines) for your tests and the full suite, plus ruff results.
- Deviations from the spec, open issues, anything you are unsure about.
