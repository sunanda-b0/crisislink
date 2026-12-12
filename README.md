# CrisisLink

Multilingual disaster help-request triage and rescue allocation.

CrisisLink reads flood help requests in English, Kannada, Hindi and code-mixed text
(Telegram, web form, voice notes, replayed tweets). It keeps only genuine requests,
extracts structured details, geocodes them, merges duplicates into incidents and ranks
them with an explainable priority score. It then assigns rescue teams to routes that
avoid flooded roads. Officials verify every incident on a dashboard before dispatch.
The case study is a Bengaluru flood (Bellandur, Mahadevapura, Varthur). Live mode also
runs for Chennai and Guwahati, and more cities can be added in `configs/cities.yaml`.

Everything runs locally on a laptop CPU using open models (Hugging Face), OpenStreetMap
and OR-Tools. No paid APIs are used.

> **Status:** Phases 1–8 built and Phase 9 simulation results in (Phase 3 encoder tables still running on CPU). Real multilingual test set, 61 real Kannada messages with checked labels and entity marks, TF-IDF baselines, frozen multilingual encoders, OpenStreetMap geocoding, dedup, priority score, OR-Tools allocation, scenario simulator and dashboard. See [docs/CHANGELOG.md](docs/CHANGELOG.md) for results
> and design decisions.

## Windows setup (fresh machine)

### 1. Install prerequisites

In PowerShell:

```powershell
winget install Python.Python.3.11
winget install Git.Git
```

Close and reopen PowerShell so the new commands are on `PATH`. Check with `py -3.11 --version`.

### 2. Get the code and run setup

```powershell
git clone <repo-url> crisislink
cd crisislink
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

`setup.ps1` creates `.venv`, installs pinned requirements, installs the `crisislink`
package in editable mode, copies `.env.example` to `.env` and installs the pre-commit hooks.
If only Python 3.12 is installed, add `-AllowPython312`. Python 3.11 is the reference version.

### 3. Activate and test

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest                    # all tests
python -m pytest -m "not network"   # offline only
python -m crisislink info    # prints the loaded configuration
```

### 4. Data, results and the dashboard

```powershell
python -m crisislink fetch-data          # public datasets (Phase 1)
python -m crisislink prepare-data
python -m crisislink fetch-gazetteer     # OpenStreetMap place names (Overpass)
python -m crisislink fetch-roads         # OpenStreetMap roads and water
python -m crisislink fetch-services      # OpenStreetMap fire stations and hospitals (team bases)
python evaluation/run_all.py             # every table in evaluation/results/ (hours on CPU)
python -m crisislink simulate            # policies and ablations only
python -m crisislink serve               # replay a scenario: dashboard at http://127.0.0.1:8000
python -m crisislink serve --live        # live intake: message box + Telegram bot
```

The dashboard needs `models/encoder_heads/minilm__all.joblib` (from the `encoder_heads`
step) and internet access for map tiles and the JavaScript libraries.

**Live mode and Telegram.** `serve --live` starts with an empty map and a real-time clock.
Messages come from the dashboard's message box or a Telegram bot:

1. In Telegram, ask @BotFather for a new bot (`/newbot`) and copy its token.
2. Add `TELEGRAM_BOT_TOKEN=<token>` to `.env` (gitignored; never commit the token).
3. Run `python -m crisislink serve --live` and wait for `telegram bot: on`.
4. Message the bot: text first, then a location pin (📎 → Location) if you can.

The bot uses long polling, so no public address is needed. Only one program may poll a bot
at a time. Pins outside the city's area are refused.

**Other cities.** Each city in `configs/cities.yaml` has its own area, language and the
water bodies its flood zones are built from. To run Chennai (Guwahati works the same way):

```powershell
python -m crisislink fetch-gazetteer --city chennai
python -m crisislink fetch-roads --city chennai
python -m crisislink fetch-services --city chennai
python -m crisislink serve --live --city chennai
```

In live mode the dashboard has a **City** dropdown listing every city whose map is
downloaded. Picking one loads its map (the first time only, up to 30 s). Each city keeps
its own incidents, and new messages, Telegram included, go to the city on screen.

The replayed scenarios and all test results are Bengaluru only. For other cities there is
no labelled test data yet, Telegram replies are English only, and the rule extractor's
number words are English and Kannada; place names are matched in English and the local
script from OpenStreetMap.

If `Activate.ps1` is blocked, run this once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

> **Always use `python -m <tool>`** (`python -m pytest`, `python -m pre_commit`,
> `python -m crisislink`). On Windows 11 with **Smart App Control** on, the `.exe`
> launchers that pip creates in `.venv\Scripts` (`pytest.exe`, `pre-commit.exe`, ...) are
> blocked with "An Application Control policy has blocked this file". `python -m` works
> everywhere.

### 4. Hugging Face token (for gated models)

`ai4bharat/IndicNER` and `ai4bharat/indictrans2-*` are gated. Access is free and
approved automatically.

1. Create a free account at https://huggingface.co and a **read** token at
   https://huggingface.co/settings/tokens.
2. Open each model page and click **Agree and access repository**:
   [IndicNER](https://huggingface.co/ai4bharat/IndicNER),
   [indictrans2-en-indic-1B](https://huggingface.co/ai4bharat/indictrans2-en-indic-1B),
   [indictrans2-en-indic-dist-200M](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M),
   [indictrans2-indic-en-dist-200M](https://huggingface.co/ai4bharat/indictrans2-indic-en-dist-200M).
3. Put the token in `.env`: `HF_TOKEN=hf_...`

### 5. Verify models

```powershell
python -m crisislink check-models
```

This checks that every model in `configs/default.yaml` exists, and writes its exact
revision and size to `models/manifest.json`. That file is committed so runs are
reproducible. Model weights are downloaded later, in the phase that needs them.

## Data

```powershell
python -m crisislink fetch-data      # download HumAID, CrisisLexT26, Disaster Response Messages (~15 MB)
python -m crisislink prepare-data    # build data/processed/public.parquet
python -m crisislink prepare-multilingual  # language of every row + real non-English test set
python evaluation/run_all.py --only dataset_stats
```

The real non-English test set (`data/processed/multilingual.parquet`) holds the
original-language Haiti SMS (mostly Haitian Creole, some French) and the non-English
CrisisLexT26 tweets (mostly Italian and Tagalog) from the dev and test splits, with
their labels. Human-written Kannada messages are in `data/gold/`; their labels are
checked blind by two people:

```powershell
python -m crisislink make-check-sheets --checkers C1 C2   # data/gold/check/C1.csv, C2.csv
# checkers return their sheets to data/gold/check/returned/
python -m crisislink check-agreement                     # gold_labels.csv + Cohen's kappa
```

Every download is checked against the SHA-256 pinned in `configs/default.yaml`. Raw tweets are
never committed (X/Twitter terms; HumAID is CC-BY-NC-SA-4.0, non-commercial; Disaster Response Messages has no stated licence).
How source labels map to CrisisLink labels is in `configs/label_mapping.yaml`.

## Configuration

| Where | What |
|---|---|
| `configs/default.yaml` | seed, paths, model registry, which model each component uses |
| `configs/priority.yaml` | priority score weights |
| `configs/allocation.yaml` | vehicle types, capacities, speeds, re-optimisation interval |
| `configs/simulation.yaml` | simulation / ablation scenarios |
| `configs/label_mapping.yaml` | dataset label → CrisisLink category mapping |
| `configs/local.yaml` | *(optional, gitignored)* per-machine overrides of `default.yaml` |
| `.env` | secrets: `HF_TOKEN`, `TELEGRAM_BOT_TOKEN`, `DATABASE_URL`, `REDIS_URL` |

Every config file is validated when it loads. An unknown key or a bad value makes the
program stop with a clear error, so typos can't be silently ignored.

## Repository layout

```
configs/        YAML configuration
data/           raw/ interim/ processed/ synthetic/ gold/ gazetteer/ flood_zones/
models/         model weights (gitignored) + manifest.json (pinned revisions)
src/crisislink/ common/ ingestion/ preprocessing/ nlp/ geocoding/ dedup/ priority/
                allocation/ simulator/ worker/ api/ db/
scripts/        PowerShell entry points
training/       training scripts + Colab/Kaggle notebooks
evaluation/     metrics, ablations, figures; run_all.py regenerates evaluation/results/
frontend/       React (ES modules, no build) + Leaflet dashboard (Phase 8)
tests/          unit/ and integration/
docs/           CHANGELOG, design notes, results
```

## Reproducibility

- All dependencies are pinned in `requirements*.txt`, and model revisions in `models/manifest.json`.
- Random seeds come from `configs/default.yaml` (`seed`). Call `crisislink.common.seed.set_seed`.
- `python evaluation/run_all.py` regenerates every result table and figure from config.

## Privacy

Every log handler masks phone numbers and emails (`crisislink.common.privacy`). The
dashboard will also mask phone numbers and names. Gold and synthetic data use only fake
placeholder names and numbers.

## Development

```powershell
ruff check .           # lint
ruff format .          # format
python -m pre_commit run --all-files
```
