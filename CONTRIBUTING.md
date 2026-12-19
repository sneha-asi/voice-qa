# Working on Voice QA

Start with [the product requirements](docs/PRD.md) and identify the scenario and acceptance check affected by the change. Use synthetic data and leave paid integrations disabled for automated tests.

## Source development

Use Python 3.12 for the full backend and Node 22 for React. Install FFmpeg, libsndfile and PortAudio for media integrations. These macOS/Linux examples assume separate terminals starting at the repository root. Docker is the simpler cross-platform option.

```sh
cd backend
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e . pytest==8.4.2 pytest-asyncio==0.23.8 pytest-mock==3.15.1
python -m pip check
export PYTHONPATH=src
export APP_ENV=development
export DATABASE_URL=sqlite+aiosqlite:///./development.sqlite3
python -m alembic upgrade head
python -m pytest -q
python -m uvicorn api.main:app --host 127.0.0.1 --port 8001 --no-access-log
```

Run the frontend from a second terminal. Vite forwards API requests to port 8001. The bundled demo identity is limited to localhost. Use a development checkout without customer keys or customer data.

```sh
cd frontend
npm ci
npm test
VITE_LOCAL_DEMO=true npm run build
VITE_LOCAL_DEMO=true npm run dev
```

The CLI expects port 8080. Stop any Compose instance occupying that port before using Vite. Run the standard-library tests and smoke workflow as described in [Verification](docs/VERIFICATION.md). Regenerate static sample data with `python3 demo/build_samples.py` after changing the simulator. Review generated fixture changes before committing.

## Changes and review

- Keep API request validation, user-visible errors, tests and the design document in sync.
- Use Alembic for schema changes. Exercise a fresh upgrade and a populated upgrade on disposable copies.
- For behavior changes add both a positive case and a failure case. Preserve raw outcome evidence and the provenance of economic adjustments.
- Review the Git diff for credentials, local paths, customer content, debug logging and generated files. Update the affected acceptance criteria and record which tests ran.

## Publish to GitHub

The prepared source folder can be connected to an empty GitHub repository. If working from the ZIP, extract it and start inside the folder containing `README.md`. An archive omits Git history. Initialize and commit only if this is a fresh extraction.

```sh
git init -b main
git add .
git diff --cached --stat
git commit -m "Initial Voice QA workspace"
```

After reviewing the staged content and deciding repository visibility and distribution terms, create an empty repository. Replace `OWNER` and `REPOSITORY` below. Check existing remotes before adding one.

```sh
git status --short
git remote -v
git remote add origin https://github.com/OWNER/REPOSITORY.git
git push -u origin main
```

The [CI workflow](.github/workflows/ci.yml) requests read-only repository contents and runs without customer secrets. Review its results before tagging a release. Use Git or a Git client to retain dotfiles and executable launcher permissions. No redistribution license has been selected.
