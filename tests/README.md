# RAPID test suite

Three levels of tests, from fast and narrow to slow and broad:

| Level           | Folder               | What it checks                                                    | Data                                       | Time    |
|-----------------|----------------------|-------------------------------------------------------------------|--------------------------------------------|---------|
| **unit**        | `tests/unit/`        | one function on its own                                           | synthetic (numpy arrays, tiny search index) | ~2 s    |
| **integration** | `tests/integration/` | several modules together (database, query flow, confidence, renaming) | 20 real images in `tests/data/subset` (4 IDs, incl. z1/z10) | ~6 s    |
| **e2e**         | `tests/e2e/`         | the whole RAPID / FalseTagFinder program, config in -> files out   | both demos in `data/demo` (72 db + 26 query images; 49 images with planted label errors) | ~10 s |

## Setup (once)

```bash
uv pip install --python .venv/bin/python --group dev
```

(Or install pytest directly: `uv pip install --python .venv/bin/python pytest`.)

For the git hook, CI and the rest of the development setup, see
[CONTRIBUTING.md](../CONTRIBUTING.md).

## Running

Run these from the repository root with the venv active (`source .venv/bin/activate`):

```bash
pytest                                  # unit + integration (default, ~10 s)
pytest -m unit                          # only unit tests
pytest -m integration                   # only integration tests
pytest -m e2e                           # only end-to-end tests (slow)
pytest -m "unit or integration or e2e"  # everything
pytest tests/unit/test_inference.py     # one file
pytest -k conf_score                    # tests whose name contains "conf_score"
pytest -v                               # one line per test instead of dots
pytest -x                               # stop at the first failure
```

### With and without annoy

RAPID searches with annoy, or with its own exact search where annoy cannot be loaded (e.g. blocked by Windows' Smart
App Control). The tests do the same; `RAPID_TEST_SEARCH` fixes it:

- `RAPID_TEST_SEARCH=annoy pytest`: stops if annoy does not load (used by the CI)
- `RAPID_TEST_SEARCH=exact pytest`: annoy switched off, as on a computer that blocks it (the CI runs this too)

The two searches find other matches, so each has its own expected E2E results: `tests/e2e/expected/` for annoy and
`exact/` in it (Windows: `windows/` and `windows/exact/`). The Linux set of the exact search does not exist yet.

## Reading the result

- `.` / `PASSED`: the test passed.
- `F` / `FAILED`: something is broken. pytest prints the failing `assert` and the values involved.
- `x` / `XFAIL`: a **known bug**, written down as a test (see below). This is expected.
- `s` / `SKIPPED`: a precondition is missing, e.g. no demo data or no torch for the viewpoint test.

## Known bugs (`xfail`)

Each known bug that a test can show is marked
`@pytest.mark.xfail(reason="...")`. The test describes the **correct** behaviour
and currently fails, which pytest reports as `XFAIL`. Because `xfail_strict = true`
is set in `pyproject.toml`, a fixed bug makes its test **pass, and that is reported
as a failure** ("XPASS(strict)"). When that happens, delete the `xfail` marker
and the test becomes a normal regression test.

To see all known bugs and why they fail:

```bash
pytest -m "unit or integration" --runxfail
```

There is none at the moment.

## Glossary

- **fixture**: reusable setup that a test gets by naming it as an argument (see `conftest.py`).
- **`tmp_path`**: a built-in fixture that gives each test an empty temporary folder, so nothing is written into the repository.
- **marker**: a label such as `@pytest.mark.unit` that you select with `-m`.
- **parametrize**: runs one test function several times with different inputs.
- **monkeypatch / spy**: temporarily replaces a function during one test, e.g. to record its arguments.
