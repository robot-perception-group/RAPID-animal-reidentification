# Developing RAPID

This page is for people who change RAPID's code. To install and use RAPID, see the
[README](README.md).

## Setup (once per clone)

```bash
# 1. Install RAPID with its dependencies (creates .venv from uv.lock),
#    with the screens (gui)
uv sync --extra gui

# 2. Install the git hook that checks every commit
uv run pre-commit install

# 3. Let `git blame` skip pure-formatting commits
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

`uv sync` makes `.venv` match `uv.lock` **exactly**: it also removes packages that
are not in the lockfile, e.g. torch installed by hand for the viewpoint tools. To
add only the dev tools to an existing environment without removing anything, use
`uv pip install --group dev` instead.

The optional installs are `gui` (start screen, review screen) and `viewpoint`
(torch, ultralytics); `uv sync` alone installs the core only and removes the
others. Tests that need a missing one are skipped: without `gui` the tests of
the screens (`tests/unit/test_gui_*.py` and two in
`tests/integration/test_query_flow.py`), without `viewpoint` the viewpoint e2e
test. The screen tests open no window: Qt draws offscreen.

The core uses `opencv-python-headless`: `cv2.imshow` and the other window
functions do not exist. Never add `opencv-python` to the same environment
(both unpack into the `cv2` folder); `viewpoint` therefore lists
`ultralytics-opencv-headless`, not `ultralytics`.

## Checks on every commit (pre-commit)

`git commit` runs the hooks from `.pre-commit-config.yaml` on the staged files:
whitespace and end-of-file fixes, line endings, YAML syntax, merge-conflict markers,
large files, `ruff check` (lint, import order, likely bugs) and `ruff format`, and
a check that `src/` and `tests/` have no `TODO`, `FIXME` or `XXX` markers: comments
and docstrings describe the code as it is. Open work goes into an issue.

- If a hook **fixes** something (e.g. formatting), the commit stops. Look at the
  change, `git add` it and commit again.
- If a hook **reports** something it cannot fix (e.g. a too-long line), fix it by
  hand.
- Check everything at once: `uv run pre-commit run --all-files`.
- The hooks do not run the tests. Run `pytest` yourself (see
  [tests/README.md](tests/README.md)).

The ruff version is pinned in two places that must match: `rev:` in
`.pre-commit-config.yaml` and `ruff==` in the `dev` group of `pyproject.toml`.

## Continuous integration (GitHub Actions)

Every push runs the workflows in `.github/workflows/` on GitHub's machines. The
results appear as a check mark or cross next to the commit and in the
**Actions** tab.

| Workflow           | Job                 | Runs on                                      | When                                                               |
|--------------------|---------------------|----------------------------------------------|--------------------------------------------------------------------|
| `lint.yml`         | pre-commit          | Ubuntu                                       | every push                                                         |
| `tests.yml`        | unit + integration  | Ubuntu py3.10, Ubuntu py3.13, Windows py3.13 | every push                                                         |
| `tests.yml`        | e2e                 | Ubuntu py3.10, Windows py3.10                | PR into `main`, push to `main`, manual run                         |
| `installer.yml`    | install script      | Ubuntu, Windows                              | PR into `main`, manual run                                         |
| `annoy-wheels.yml` | annoy wheels        | Ubuntu (x86_64, aarch64), Windows            | a push that changes it or `.github/annoy-wheels/`, manual run      |

- Python 3.10 is the oldest supported version (`requires-python`), 3.13 the newest
  that the locked numpy / scipy / pandas support, and the one the install scripts
  install. Windows runs the fast tests on 3.13 only (Windows minutes cost double).
- `installer.yml` runs the real install scripts and asks for annoy as a wheel, so it
  passes only once `pyproject.toml` points uv to the published annoy wheels.
  `annoy-wheels.yml` builds them as an artifact of the run (see the comments at
  its top and `.github/annoy-wheels/patch_annoy.py`).
- **Manual run:** Actions tab → pick the workflow → *Run workflow* (only available
  for workflows that exist on `main`).
- **A red cross:** open the run, click the failed job and read the last step's log.
  For tests, the pytest summary at the end names the failing test and the assertion.
- CI installs with `uv sync --locked --extra gui`, which fails if `uv.lock` does not match
  `pyproject.toml`. After changing dependencies in `pyproject.toml`, run `uv lock`
  and commit `uv.lock` together with it.

## Updating tools and dependencies

- **Hooks:** `uv run pre-commit autoupdate`, then set the same ruff version in
  `pyproject.toml`, run `uv lock`, and run `uv run pre-commit run --all-files`.
  If the new ruff reformats code, commit that as its own `style:` commit and add
  its hash to `.git-blame-ignore-revs`.
- **Dependencies:** `uv lock --upgrade` (all) or `uv lock --upgrade-package numpy`
  (one), then run the full test suite including e2e before committing.
- **GitHub Actions:** the workflows pin each action to a commit hash, with the
  version in a comment. To update, look up the commit of the new release tag and
  replace both.

## Branches

`feat/*` → `dev` → `main` → public repository. Work on a `feat/*` branch, merge
into `dev` when its CI is green, and merge `dev` into `main` for a release.
