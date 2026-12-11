# CrisisLink changelog and design decisions

This file records what was built in each phase, plus every design decision and every
deviation from the original spec, with the reason. It is written to feed the project
report and the paper.

## Phase 0 — Setup (2026-12-11)

### Built
- Repository skeleton (`src/` layout, one subpackage per architecture layer).
- Configuration system: YAML (`configs/`) for experiments, `.env` for secrets, validated with
  pydantic. Unknown keys are rejected. Priority weights must sum to 1. Every model reference
  must exist in the registry. Scenario team types must exist in `allocation.yaml`.
  `configs/local.yaml` can override settings per machine.
- Logging: console plus a rotating file in `logs/`. Every handler masks phone numbers and emails.
- Privacy utilities: masking of Indian mobile and Bengaluru landline numbers, emails, and given names.
- Seeding utility (Python, NumPy, PyTorch).
- Model registry with `python -m crisislink check-models`. It verifies all 14 models against the
  Hugging Face Hub and pins their revisions in `models/manifest.json`.
- `evaluation/run_all.py`: a single, config-driven entry point for all results (no steps yet).
- `scripts/setup.ps1`, `scripts/check_models.ps1`, pre-commit (ruff lint and format, basic hygiene).

### Decisions made during planning (before Phase 0)
| # | Decision | Reason |
|---|---|---|
| D1 | Map HumAID / CrisisLexT26 labels to the 7 CrisisLink categories through `configs/label_mapping.yaml`. Lossy mappings are flagged and listed here. | The source taxonomies do not match ours. For example, `requests_or_urgent_needs` is not split by need type. |
| D2 | Train/test split by **template ID** for synthetic data. **Headline results use a human-written gold set** (≥300 messages, ≥⅓ Kannada or code-mixed, ~100 duplicate pairs). Synthetic test results are secondary. | Testing on messages from the same templates inflates scores. |
| D3 | TREC-IS is optional. English urgency labels default to weak labels derived from categories, plus a hand-labelled subset. | TREC-IS is distributed as tweet IDs, and fetching the text needs the paid X API. |
| D4 | Language ID: Unicode-script detection, then a fastText model + a Dakshina char n-gram classifier for Latin-script text. IndicXlit is used only on Colab for data generation. Ablation: with vs without transliteration. | IndicLID and IndicXlit depend on `fairseq`, which does not install on Windows / Python 3.11. MuRIL was pre-trained with transliterated text. |
| D5 | IndicTrans2 runs once on Colab and its output is cached in `data/synthetic/`. Hand-written romanised and code-mixed templates are mixed in. 100 samples are exported for a Kannada speaker to spot-check. | Too slow on CPU, and its output is formal Kannada that does not match how people type. |
| D6 | Duplicate ground truth comes from generator incident groups plus the gold duplicate pairs. | Needed for pairwise P/R and B-cubed F1. |
| D7 | Two routing graphs. Road vehicles use the road graph with flooded segments removed. Boats start at staging points on the flood edge and use only flooded segments / flood zones. Each vehicle type has its own travel-time matrix. | Boats operate inside the flood, where road vehicles cannot. |
| D8 | Routing model: capacitated VRP with time windows, returning to the depot or shelter. Pickup-and-delivery is future work. | Simpler and faster to solve; see `docs/future_work.md`. |
| D9 | Windows defaults: in-process queue (Redis optional), SQLite + Shapely (PostGIS optional), Telegram long polling. WhatsApp is out of scope. | Redis and PostGIS are awkward on Windows. WhatsApp has no free API. |
| D10 | Dedup embedding model is configurable. Default `paraphrase-multilingual-MiniLM-L12-v2` (118M); option `LaBSE` (471M). Both compared in Phase 9. | Speed on CPU vs quality. |
| D11 | Gold CSV gains three columns: `message_id`, `timestamp`, `entities` (Label Studio spans). | Needed for duplicate pairs, the dedup time window, and gold-set NER F1. |

### Deviations in Phase 0
| # | Deviation | Reason / action |
|---|---|---|
| P0-1 | Language ID uses **fastText `lid.176.ftz`** (0.89 MB, CC-BY-SA-3.0, from fasttext.cc) instead of `facebook/fasttext-language-identification` (1.1 GB, CC-BY-NC-4.0). | Recommended in planning; no reply on this point, so the recommendation was applied. It is only used for Latin-script text, where lid218 adds nothing. To switch, change `preprocessing.langid_model` and add a registry entry. |
| P0-2 | The development venv uses **Python 3.12.10**, the only version installed on the dev machine. The code targets 3.11 (`requires-python >=3.11,<3.13`, ruff `target-version = py311`). `setup.ps1` prefers 3.11. | Install 3.11 with `winget install Python.Python.3.11` and run `setup.ps1 -Recreate` to move to the reference version. |
| P0-3 | Requirements are pinned and grow phase by phase. Phase 0 pins only config, logging and test tools. | Avoids a multi-GB install (torch etc.) before it is needed. |
| P0-5 | Every tool is run as `python -m <tool>`. The pre-commit hygiene hooks are defined locally (`repo: local`) and called as Python modules instead of through the upstream hook repo. | Windows 11 Smart App Control on the dev machine blocks the unsigned `.exe` launchers that pip generates (`pytest.exe`, `pre-commit.exe`, `crisislink.exe`), including those inside pre-commit's hook environments. `ruff.exe` is a signed binary and is not affected. |
| P0-4 | Name masking covers only names passed in explicitly (e.g. a Telegram sender name). NER-based name masking comes in Phase 3. | Names cannot be found reliably with regular expressions. |

### Test results
`python -m pytest`: 44 passed (43 offline + 1 live Hugging Face Hub lookup).
`python -m pre_commit run --all-files`: all hooks pass.
`check-models`: 14/14 models found; revisions pinned.
