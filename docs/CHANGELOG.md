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

## Phase 1a — Public datasets (2026-12-11)

### Built
- Dataset registry under `datasets:` in `configs/default.yaml`. Each file has a URL pinned to a
  commit or revision and a SHA-256. `python -m crisislink fetch-data` downloads into `data/raw/`,
  skips files that are present and valid, and deletes any download whose checksum is wrong.
- `configs/label_mapping.yaml` filled in and validated (`LabelMappingConfig`). Every source
  label must have a rule, and an unlisted label stops `prepare-data` with an error.
- `python -m crisislink prepare-data` writes `data/processed/public.parquet` (one row per
  message: `actionable`, `category`, `weak_category`, `informative`, `lossy`, split, original
  labels) and `public_report.json`.
- Exact-duplicate removal across both sources after normalising text (removes `RT @user:`,
  URLs, mentions, case, punctuation; keeps Kannada and other non-Latin letters). When copies sit
  in different splits the test copy is kept, so no test message appears in training.
- Evaluation step `dataset_stats` (`python evaluation/run_all.py --only dataset_stats`) writes
  `dataset_overview.csv`, `dataset_categories.csv`, `dataset_weak_categories.csv`,
  `dataset_label_mapping.csv`, `dataset_dedup.json`.

### Data
| Source | Where | Licence | Rows kept |
|---|---|---|---|
| HumAID (all events) | Hugging Face `QCRI/HumAID-all` @ `93470f4` | CC-BY-NC-SA-4.0 | 76,474 |
| CrisisLexT26 | GitHub `sajao/CrisisLex` @ `f8f7137` | MIT repo; tweets under X terms | 24,484 |
| Disaster Response Messages (Figure Eight / Appen) | Hugging Face `community-datasets/disaster_response_messages` @ `c62813f` | **unknown** (see P1-4) | 25,903 |

Total after deduplication: 126,861 rows (3,609 duplicates dropped, mostly CrisisLexT26 retweets).

Training-split labels across all sources: actionable = true 5,373; rescue 617; food_water 2,111;
medical 7,104; shelter 3,712; missing_person 354; infrastructure_damage 7,078.

### Decisions
| # | Decision | Reason |
|---|---|---|
| D12 | Each row has three labels: `actionable` (task A), `category` (task B), `informative` (auxiliary). A label the source does not give is null and is masked out of the training loss. | The sources answer different questions. CrisisLexT26 says whether a tweet is informative, not whether it requests help. |
| D13 | HumAID `requests_or_urgent_needs` → actionable = true, category = null, lossy. All other HumAID labels → actionable = false. | It is the only label close to "a request for help". |
| D14 | CrisisLexT26 gives only actionable = **false** (for "Not related", "not informative", "Not applicable"). "Related and informative" → actionable unknown. | An informative tweet may or may not be a request. Its negatives are still reliable. |
| D15 | Keyword rules give a **weak** need type (`weak_category`) to actionable rows with no category, only when exactly one category matches. Stored separately from `category`. | HumAID has no rescue / food-water labels. Phase 3 decides whether weak labels are used in training. |
| D17 | Add Disaster Response Messages: `request` → actionable; `search_and_rescue`, `medical_help` / `medical_products`, `missing_people`, `food` / `water`, `shelter`, `infrastructure_related` → categories; `related` = 2 ("maybe") dropped. | The only public source with per-need labels and with direct requests from affected people (~10,800 SMS messages). Without it there are no real rescue or food/water examples. |
| D18 | Multi-label sources get one category by dispatch urgency: rescue > medical > missing_person > food_water > shelter > infrastructure_damage > other (`category_priority`). Lossy when two needs other than `other` competed. | Task B is single-label (spec). Picking the most urgent need matches how the label is used later, in the priority score. |
| D16 | CrisisLexT26 split by event: the 6 flood events are the test set (cross-disaster flood test); 10% of the rest (seeded) is dev. HumAID keeps its published train/dev/test split. | Cross-disaster testing (spec Phase 1) and comparability with the HumAID paper. |

### Lossy mappings (D1)
| Source label | Mapped to | What is lost |
|---|---|---|
| HumAID `requests_or_urgent_needs` | actionable, no category | Need type. Also see "Findings": most are general appeals, not specific requests. |
| HumAID `displaced_people_and_evacuations` | shelter | Mostly reports of evacuations, not requests for shelter. |
| HumAID `injured_or_dead_people` | medical | Mostly casualty counts, including deaths. |
| HumAID `missing_or_found_people` | missing_person | Includes people who were found. |
| HumAID `rescue_volunteering_or_donation_effort` | other | Rescue operations are reported here, but as news, not requests. |
| CrisisLexT26 `Affected individuals` | no category | Mixes injured, dead, missing, displaced and trapped people. |

### Findings
- **HumAID and CrisisLexT26 have no `rescue` or `food_water` labels.** Disaster Response Messages
  (D17) supplies them: food_water labels are clean (direct SMS such as "we have no water, no food").
  **Rescue labels are noisy:** in a sample of 6 actionable rescue messages, about 2 were rescue
  requests (one was "Which cream is good for skin blemishes?"). Rescue therefore still relies on
  the synthetic Bengaluru data (Phase 1b), and its training labels may need a cleaning pass in Phase 3.
- Weak keyword labels cover 23% of HumAID training requests (rescue 70, food/water 242,
  medical 61, shelter 54).
- **HumAID "requests" are mostly general appeals** ("Puerto Rico needs help", "please donate"),
  not a person at a place asking for help. A sample of 30 unassigned training requests had about 3
  specific requests. So HumAID positives for task A are noisy, and the headline task-A result must
  use the gold set (D2).
- **CrisisLexT26 has no positives for task A.**
- **All public data is English** (Disaster Response text is an English translation). Kannada,
  Hindi and code-mixed data come only from Phase 1b.

### Deviations
| # | Deviation | Reason / action |
|---|---|---|
| P1-1 | `pandas==2.3.3` instead of the latest 3.1.2. | Windows Smart App Control blocks `pandas/_libs/testing.pyd` from 3.1.2 ("An Application Control policy has blocked this file"). 2.3.3 loads. Expect the same with other new compiled wheels (torch in Phase 3): try an older, well-known release first. |
| P1-2 | HumAID is taken from the Hugging Face mirror (`QCRI/HumAID-all`, published by the dataset authors) instead of crisisnlp.qcri.org. | The QCRI server did not respond on 2026-12-11. The mirror has text and label but no event name or tweet ID, so HumAID rows have no `event`. |
| P1-3 | TREC-IS not used (as planned in D3). | Tweet text needs the paid X API. |
| P1-4 | Disaster Response Messages added although its licence is not stated. | Hugging Face lists the licence as unknown; Figure Eight released it as an open dataset and it is widely used in research. Used for research only, raw data not committed, and the report must state the licence is unclear. Drop it from `datasets:` if a licence problem appears; nothing else depends on it by name. |

### Still to do in Phase 1 (1b)
- Kannada / Hinglish / code-mixed request templates and synthetic generation (D2, D5).
- Gold set: CSV schema, annotation guidelines, Label Studio config for NER (D11).

### Test results
`python -m pytest`: 72 passed (71 offline + 1 live Hugging Face Hub lookup). `python -m pre_commit run --all-files`: all hooks pass.

## Phase 1b, part 1 — Gold-set writer kit (2026-12-11)

### Built
- `data/gold/scenario_cards.csv`: 100 scenario cards. Each describes a situation and its expected
  labels (category, actionable, place, people, vulnerable people, needs, time), never the wording.
- `python -m crisislink make-writer-packs --writers W1 W2 W3 W4`: one sheet per writer
  (`data/gold/packs/`, UTF-8 with BOM so Excel keeps Kannada) and `assignment.csv`.
  Packs for W1–W4 are generated: 38 messages each, 152 in total.
- `python -m crisislink collect-gold`: merges returned sheets (`data/gold/returned/W1.csv` ...)
  with the card labels into `data/gold/gold_messages.csv`, reports blank rows and mistakes,
  and prints the language mix and duplicate-pair count. Rejects files that are not UTF-8.
- `data/gold/WRITER_INSTRUCTIONS.md` (English and Kannada) and `data/gold/README.md` (how to run it).

### Decisions
| # | Decision | Reason |
|---|---|---|
| D19 | Gold messages are written by Kannada speakers from scenario cards, in whatever form they naturally type (Kannada script, Kannada in Latin letters, mixed, Hindi/Hinglish, English). Writers are asked to use Kannada for about 3 in 4 messages, and not to use translation or AI tools. | No public Kannada disaster dataset exists. Test data must be written by people, or the test only measures how well the model copes with text like the synthetic training data. |
| D20 | 52 of the 100 cards are paired: role A (the person in the situation) and role B (a neighbour, relative, volunteer) go to two different writers. 17 cards are `near_of` another card (same street or landmark, different situation). | The two messages of a pair are a true duplicate written independently, with different details, as real repeat reports are. `near_of` cards are hard negatives for deduplication. |
| D21 | Writer packs are balanced by category and size (seeded), and both roles of a pair never go to the same writer. Each message keeps its `writer_id`. | Allows per-writer analysis (does the model work for a writer it never saw?). |
| D22 | Labels come from the card first (`label_status = card`). Two people then check each message against its labels, separately; their agreement is reported. | A writer may leave out details, so card labels are a starting point, not ground truth. |

### Deviations
| # | Deviation | Reason / action |
|---|---|---|
| P1-5 | Gold set planned at ≥300 messages and ~100 duplicate pairs (D2); this kit produces 152 messages and 52 pairs. | Sized for 3–4 volunteer writers at about one hour each. More writers can be added by rerunning `make-writer-packs`; the cards support up to 152 messages, so more writers means fewer messages each, not a bigger set (more cards would be needed). |
| P1-6 | The scenario cards were written in English, by Claude (the AI assistant that built this code). | Cards fix the situation and labels only; writers are told not to translate them. Some English wording may still carry over into messages; the report should say so. |

### Still to do in Phase 1b
- Label-checking tool for the two checkers, and the agreement (Cohen's kappa) script.
- Label Studio configuration for entity spans (D11).
- Synthetic Kannada / Hinglish training data (training only, D5).

### Test results
`python -m pytest -m "not network"`: 90 passed.

## Phase 1b, part 2 — Scope change and the first real Kannada messages (2026-12-11)

### Built
- `data/gold/team_messages.csv`: 61 Kannada messages written by two people, one situation at a time in a chat session, saved verbatim. `team_1` (project team member): 40 role-A messages, Kannada script with English words. `friend_1` (not on the team): 21 messages (13 role A, 8 role B) in Kannada typed in English letters. The 8 role-B messages describe the same incidents as `team_1` messages: 8 cross-writer duplicate pairs.
- `data/gold/README.md`: how these messages were collected, what was left out, and the one edit.
- Test that the messages point at real cards, use valid roles and script codes, and that no writer has both roles of a card.

### Decisions
| # | Decision | Why |
|---|---|---|
| D23 | Scope: one multilingual system for flood help requests, not a Kannada system. It is tested on **real** non-English messages from several languages: the Haitian Creole originals in Disaster Response Messages, the Spanish / Italian / Portuguese tweets in CrisisLexT26, these Kannada messages, and any further public sets that can be downloaded and checked. XLM-R is trained next to MuRIL and both are compared. | The aim (project owner, 2026-12-11) is to serve people whatever language they write in. Kannada came from using Bengaluru as the case study. Bengaluru stays the demo city for geocoding, deduplication and routing. |
| D24 | Test data must be written by people. Text written or rewritten by an AI tool is never test data; it may be training data, labelled synthetic. When the origin of a message is unclear, it stays out of the test set until the writer confirms. | Generated text is cleaner and more uniform than real messages, so a test on it overstates accuracy. |
| D25 | Gold messages may also be collected in chat: a scenario is shown, the writer replies, the reply is saved unchanged with `writer_id`, `card_id`, `role` and script. | The writer kit (part 1) needs volunteers who type a whole sheet; speaking or typing one reply at a time was easier for the people available. |

### Deviations
| # | Deviation | Reason / effect |
|---|---|---|
| P1-7 | The spec's headline contribution "a Kannada and code-mixed disaster dataset" becomes "multilingual triage tested on real messages in several languages"; the Kannada set is one test language. | D23. The Kannada set is small (61 messages, 2 writers) and is reported as such. |
| P1-8 | Two sets of "completed" writer packs received on 2026-12-11 were not used. | Both were generated: a few fixed sentences with place names swapped in, often contradicting the situation. They were never saved to the project. |
| P1-9 | One `friend_1` message (helpline, C083-A) was left out, and one phone number that looked real (F1-020) was replaced with `90000 00000`. | The helpline message carried a "sample/fictitious number" note and markdown bold, which reads as tool-written. The writer confirmed the rest are their own words. |

### Known limits of the Kannada messages
- `team_1` is on the project team. `team_1` messages are long and complete (median 32 words); real messages are often shorter.
- Only two writers. Labels so far come from the cards (`label_status = card`); the two-checker pass is still to do.

### Still to do in Phase 1b
- Label-checking sheet for two checkers, and the agreement (Cohen's kappa) script.
- Real multilingual test set: Disaster Response `original` text and CrisisLexT26 non-English tweets; search for further public sets (for example Hindi/Hinglish or Nepali disaster tweets).
- Label Studio configuration for entity spans (D11).
- Synthetic training data (training only, D24).

## Phase 1b, part 3 — Real multilingual test set and the blind label check (2026-12-12)

### Built
- `crisislink.preprocessing.langid`: language ID. Kannada / Devanagari script rule first, then fastText `lid.176.ftz` (downloaded to `models/fasttext/`, SHA-256 pinned in the model registry; `ModelSpec` gains `sha256` and `path`).
- `prepare-multilingual` (`crisislink.data.multilingual`): writes `data/processed/languages.parquet` (language of every public row) and `multilingual.parquet` (3,100 real non-English dev/test messages with their labels; first recorded as 3,075, corrected in Phase 2, P2-4), plus a report.
- `make-check-sheets` / `check-agreement` (`crisislink.data.check`): blind label-check sheets for two checkers, Cohen's kappa, final labels in `data/gold/gold_labels.csv`. Sheets for C1 and C2 are in `data/gold/check/` with `CHECKER_INSTRUCTIONS.md`.
- `dataset_stats` also writes `dataset_languages.csv` and `multilingual_test.csv`.

### Real non-English test messages (test split)
| Language | Source | Messages | "Asking for help" labels |
|---|---|---|---|
| Haitian Creole | Haiti 2010 SMS originals (Disaster Response) | 741 | 352 yes / 389 no; every row has a need type |
| French | Haiti SMS originals 124, tweets 6 | 130 | SMS: 25 yes / 99 no |
| Italian | Sardinia 2013 flood tweets | 672 | 292 no / 380 unknown |
| Tagalog | Manila and Philippines flood tweets | 139 | 75 no / 64 unknown |
| Spanish and 6 others | tweets (1 Spanish SMS) | 45 | no / unknown only (the SMS: yes) |

The dev split adds 708 Creole, 122 French SMS and 305 Spanish, 64 Italian, 62 Portuguese tweets (among others).

The tweet counts in this table were corrected in Phase 2 (P2-4): the first version came from a run before the `RT @user:` cleaning fix, which tagged some English retweets as French or left them `und`.

### Decisions
| # | Decision | Why |
|---|---|---|
| D26 | Label check is **blind**: checkers see only the message text, never the card labels or each other's answers. A label is final only when both checkers agree; disagreements are listed, not settled by the card. | Showing the card label would anchor the checkers and inflate agreement. |
| D27 | Language ID: script rule, then fastText lid.176 (probability ≥ 0.5, ≥ 3 words, else `und`). For the Haiti SMS originals a Creole/French function-word rule runs first; the fastText fallback is accepted only for English, French or Spanish at ≥ 0.8. | fastText scatters the unaccented, misspelled Creole SMS over ~30 languages. Spot check of 40 random test originals: all 33 rule decisions correct (31 Creole, 2 French); the 3 Creole messages the rule left open were mislabelled by the detectors (Tagalog, Norwegian, Vietnamese), hence the strict fallback. |
| D28 | The multilingual set takes only dev and test rows. For the "train on English only" experiment, training rows are filtered with `languages.parquet`, and model selection uses English dev only. | CrisisLexT26 **training** events contain 4,294 non-English tweets (Spanish 2,276, Italian 601, Portuguese, French, Tagalog), so Italian and Tagalog are unseen only when training is English-only. |

### Findings
- The Creole SMS are the only real non-English messages with request labels and need types; they are the main cross-lingual test for both tasks.
- CrisisLexT26 never marks a tweet as a request (D14), so the Italian and Tagalog tweets test task A only on non-requests, and task B only for `infrastructure_damage` / `other`.
- Accented letters were lost in the Disaster Response originals ("systme", "t accueillie"); the text is used as it is.
- HumAID and Disaster Response `text` are English (≥ 96% detected `en`, the rest mostly too short to tell).

### Deviations
| # | Deviation | Reason / effect |
|---|---|---|
| P1-10 | `fasttext-wheel==0.9.2` added; its `predict()` is bypassed. | The wheel calls `np.array(copy=False)`, which NumPy 2 rejects; `LangID` calls the low-level predictor. `langdetect` was tried first and dropped (no Haitian Creole). |
| P1-11 | Romanised Kannada is not identified yet (fastText has no Latin-script Kannada class). | D4's char n-gram classifier for it is Phase 2 work. |

### Still to do in Phase 1b
- **People needed:** two checkers fill `data/gold/check/C1.csv` and `C2.csv` (ideally not the writers), then `check-agreement`.
- Label Studio configuration for entity spans (D11).
- Synthetic training data (training only, D24).

### Test results
`python -m pytest -m "not network"`: 110 passed.

## Phase 1b, part 4 — Gold labels from the scenario cards (2026-12-12)

### Decisions
| # | Decision | Why |
|---|---|---|
| D29 | The 61 Kannada messages use the labels of the scenario card they were written for (`gold-labels-from-cards` → `data/gold/gold_labels.csv`, `label_status = card_unverified`). No human agreement score is reported. If two independent checkers become available, `check-agreement` replaces these labels. | No independent checkers are available. Each message was written for one situation, so the card label is a reasonable label; the report must say it was not verified by people. |

### Deviations
| # | Deviation | Reason / effect |
|---|---|---|
| P1-12 | Two returned check sheets (C1, C2) were not used. | All 61 answers **and all 61 free-text notes** were word-for-word identical, and both notes for F1-015 mention a wheelchair that is not in the message. They were not two independent checks; using them would have reported a false kappa of 1.0. |

### Test results
`python -m pytest -m "not network"`: 111 passed.

## Phase 1b, part 5 — One-person blind check of the gold labels (2026-12-12)

### Decisions
| # | Decision | Why |
|---|---|---|
| D30 | One person (team_1) checked all 61 gold messages blind, in chat, in `check/C1.csv` order, without seeing card labels. `single-check` treats the card as the second rater: rows where checker and card agree on both fields are `confirmed` (55); the rest are `disputed` (6) and keep the card label, with the checker's answer stored beside it. Gold results are reported on all 61 rows and on the 55 confirmed rows. Replaces the `card_unverified` status of D29 for the checked rows. | No independent checkers are available. A blind second reading still catches messages that do not carry their card's label. One reader's answer does not override the card, so disputed rows are flagged instead of relabelled. |

### Results
- Actionable: 96.7% agreement, kappa 0.907. Category: 93.4% agreement, kappa 0.920.
- By writer: friend_1 20/21 confirmed, team_1 35/40.
- Disputed: T1-003, T1-018, T1-030, T1-033, T1-038, F1-009 (listed in `data/gold/README.md` and `evaluation/results/gold_agreement.json`).

### Limits (must appear wherever these numbers are reported)
- The checker wrote 40 of the 61 messages, and there is only one checker. These are checker-vs-card numbers, not inter-annotator agreement.

### Test results
`python -m pytest -m "not network"`: 113 passed.

## Phase 2 — Preprocessing, rule extraction and TF-IDF baselines (2026-12-12)

### Built
- `preprocessing/clean.py`: one cleaning function for every model. Unicode NFC, `RT @user:` prefix
  and URLs removed, `@mentions` → `@user`, `#` dropped (the word stays), emoji removed, Kannada and
  Devanagari digits → ASCII, number words → digits (English, Kannada script, romanised Kannada:
  "ಮೂರು" / "mooru" / "three" → 3), lower case. The word pattern lists the Kannada and Devanagari
  blocks explicitly, because Python's `\w` misses vowel signs. `drop_exact_retweets` removes
  training rows that repeat another training row or a dev/test row after cleaning.
- `preprocessing/langid.py`: romanised Kannada (`kn-Latn`) is detected by a word-list rule (D31).
- `nlp/rules.py`: rule extractor for LOCATION (gazetteer names and aliases, Kannada case endings),
  PEOPLE_COUNT, VULNERABLE, NEED and PHONE. Time units ("7 ತಿಂಗಳ", "8 ವರ್ಷ") block false counts.
- `data/entities.py` and CLI `premark-entities` / `entities-from-check`: entity gold set (D32).
- `nlp/baselines.py`: TF-IDF (word 1–2 grams + char_wb 2–5 grams) with logistic regression or
  linear SVM (class-balanced), C chosen on dev macro-F1, one model per task. Scores on the English
  public test set, on the real multilingual test set per language, and on the Kannada gold set
  with 95% bootstrap intervals (`evaluation/results/baselines_*.csv`, `baselines.json`).
  `run_all.py` step `baselines`.

### Decisions
| # | Decision | Why |
|---|---|---|
| D31 | Romanised Kannada is identified by a rule: ≥ 3 distinct words from a list of common romanised Kannada function words and verbs (`ROMAN_KANNADA`). Replaces D4's Dakshina char n-gram classifier. | No Latin-script Kannada model runs on this laptop (IndicLID needs `fairseq`). Check: 0 hits on 126,861 public rows and on the 3,100 multilingual rows; 17/17 romanised gold messages found. The list was written after reading those 17 messages, so that recall is optimistic (P2-2). |
| D32 | Entity gold set: the rule extractor pre-marks the 61 gold messages (195 marks); one person (team_1) checked every message in chat, keeping, removing or adding marks. Result `data/gold/entities.csv`: 218 marks (188 rule marks kept, 7 removed, 30 added): LOCATION 70, NEED 73, VULNERABLE 50, PEOPLE_COUNT 24, PHONE 1. | No annotators or Label Studio session were available. Checking pre-marks is faster than marking from scratch, but it favours the rules (P2-5). |

### Results (`evaluation/results/baselines_scores.csv`)
English public test set (run `all`; dev-selected: actionable SVM C=0.5, category SVM C=0.2,
informative LR C=2.0):

| Task | Score |
|---|---|
| Actionable | F1 0.61 (P 0.57, R 0.67), macro-F1 0.79 |
| Category (7 classes) | macro-F1 0.69, rescue recall 0.44 |
| Informative | F1 0.90, macro-F1 0.80 |

Real non-English test messages (run `all`): the English-trained baseline barely transfers.

| Language | n | Actionable recall | Informative F1 | Category macro-F1 |
|---|---|---|---|---|
| Haitian Creole | 741 | 0.01 (352 positives) | 0.37 | 0.12 |
| French | 130 | 0.04 (25) | 0.22 | 0.19 |
| Italian | 672 | — (no positives) | 0.53 | 0.48 |
| Tagalog | 139 | — (no positives) | 0.54 | 0.49 |
| Spanish | 29 | 0 (1) | 0.89 | 0.29 |

Kannada gold set (61 messages, 47 actionable), with 95% bootstrap intervals:

| Run | Actionable recall | Category macro-F1 |
|---|---|---|
| all | 0.28 [0.15, 0.40] | 0.14 [0.08, 0.18] |
| — Kannada script / mixed (44) | 0.16 [0.03, 0.29] | 0.14 |
| — romanised Kannada (17) | 0.53 [0.29, 0.79] | 0.15 |
| en_only | same as `all` to 2 decimals | 0.14 |
| weak_category | 0.28 | **0.29** [0.18, 0.38] (romanised 0.52) |
| romanised_key | 0.23 | 0.15 |

Findings:
- The weak need-type labels (D15) double Kannada category macro-F1 (0.14 → 0.29) but cost 0.01 on
  English public test (0.69 → 0.68). They are kept as an option, not the default.
- English-only training is as good as all-language training on Kannada, and **better** for
  informativeness on Haitian Creole (0.37 → 0.58), French (0.22 → 0.66) and Tagalog (0.54 → 0.81):
  the non-English CrisisLexT26 training tweets (D28) hurt rather than help.
- TF-IDF cannot read Kannada script it has never seen: script-Kannada recall is 0.16. This is the
  baseline the Phase 3 multilingual encoders must beat.

### Deviations
| # | Deviation | Reason / action |
|---|---|---|
| P2-1 | A romanised spelling key (doubled vowels, aspirates, w/v, z/j folded) was tried as a TF-IDF preprocessing step and dropped. | No gain: Kannada actionable recall fell (0.28 → 0.23); English unchanged. Kept as the `romanised_key` ablation run. |
| P2-2 | The romanised-Kannada recall of D31 (17/17) is optimistic. | The word list was written after reading the gold messages. New writers may use words not on the list. |
| P2-3 | `scikit-learn==1.7.2` (not 1.10.0), with `scipy==1.18.1`, `joblib==1.6.0`. | Smart App Control blocked a compiled file of 1.10.0, as with pandas (P1-1). |
| P2-4 | The Phase 1b part 3 language tables were regenerated: 3,100 multilingual rows (was 3,075), French test 130 (SMS 124 + tweets 6), Italian 672, Tagalog 139. | They came from a run before the `RT @user:` fix; `dataset_languages.csv`, `multilingual_test.csv` and `dataset_dedup.json` are now current. |
| P2-5 | Entity scores of the rule extractor on D32 are biased upwards (precision 0.96, recall 0.86 against the checked marks). | The checker started from the rule marks; a mark the rules missed is less likely to be added than to be kept. Reported as `rule_*_biased` in `gold_entities.json`. |
| P2-6 | `drop_exact_retweets` removed 0 rows. | Phase 1 already removed exact duplicates per source; the step is kept as a guard. |

### Test results
`python -m pytest -m "not network"`: see the commit; ruff clean.

## Phase 4 — Geocoding and deduplication (2026-12-12)

Phase 3 (multilingual encoders) runs for hours on the CPU; its results are recorded in their own
section when the run ends. The encoder module (`nlp/encoders.py`) is committed here because
dedup uses it.

### Built
- `geocoding/gazetteer.py`, CLI `fetch-gazetteer`: named places in east Bengaluru from
  OpenStreetMap through the Overpass API (public mirrors, retried with back-off), saved to
  `data/raw/osm/east_bengaluru.json` (not committed). `build_gazetteer` makes one row per
  (place, name variant): 10,010 names for 6,782 places, 2,756 of them in Kannada script.
  Map data © OpenStreetMap contributors, ODbL 1.0.
- `preprocessing/translit.py`: rule-based Kannada → Latin transliteration and Kannada case-ending
  stripping ("ಬೆಳ್ಳಂದೂರಲ್ಲಿ" → "ಬೆಳ್ಳಂದೂರು" → "bellanduuru"), for OSM places with no Kannada name.
- `geocoding/geocoder.py`: mention → place in five steps: exact name → spelling key
  (oo/u, ee/i, aspirates, w/v, generic words, "kere" = lake) → Kannada stem → transliteration →
  character n-gram fuzzy match (cosine ≥ 0.8; 0.75 for Kannada). A bare name means the area,
  not a bus stop of the same name; a kind word ("lake", "gate") selects that kind. For a message,
  the most specific place wins, and points of a common name are re-ranked by the message's other
  places (`+context`).
- `geocoding/evaluate.py`, `run_all.py` step `geocoding`.
- `dedup/incidents.py`: spatio-temporal text clustering (spec Layer 5): two messages are linked
  when text cosine, distance and arrival gap are all within their thresholds; DBSCAN
  (`eps = 1`, `min_samples = 1`) on `max((1 − cos)/(1 − τ), d/D, Δt/T)`. A message without a
  place is never linked. Pairwise P/R/F1 and B-cubed metrics; `make_incidents`.
- `dedup/evaluate.py`, `run_all.py` step `dedup`.
- `nlp/encoders.py`: frozen multilingual sentence encoders at pinned revisions, embedding cache.

### Decisions
| # | Decision | Why |
|---|---|---|
| D34 | Gazetteer from OSM through Overpass, with hand-made aliases (`data/gazetteer/aliases.csv`) linked to OSM names by `osm_name`. Levels: 1 landmark, 2 locality (lakes included), 3 area. | Spec: offline, no paid geocoding API. OSM is the only free source with Kannada names. |
| D35 | Kannada mentions that match no Kannada OSM name are transliterated by rule and matched against Latin names. | 2,756 of 10,010 names have a Kannada form; e.g. Panathur has none. |
| D36 | Dedup uses MiniLM (`paraphrase-multilingual-MiniLM-L12-v2`, 64 tokens) with cosine ≥ 0.4, ≤ 300 m, ≤ 60 min. | Best of MiniLM, LaBSE and char TF-IDF under cross-validation; every fold chose these thresholds. Confirms D10's default. |
| D37 | Thresholds are tuned with card-grouped 4-fold CV on the gold set. Each fold's thresholds are tuned on the other folds; the **whole** set is then clustered with them, and only the held-out fold's messages and pairs are scored. | Only one labelled set exists (61 messages, 53 incidents, 8 cross-writer pairs). Clustering a held-out fold alone hides wrong merges across folds; a first version did that and reported precision 1.0. |

### Results
Geocoding (`geocoding.json`): 57 gold messages whose card names a place (4 name none).

| Mentions | Within 500 m | Within 1 km |
|---|---|---|
| Checked LOCATION marks | 96.5% (55/57) | 96.5% |
| Rule extractor (end to end) | 96.5% | 96.5% |
| Checked marks, OSM names only (no hand-made aliases) | 96.5% | 96.5% |

By script (rule mentions): mixed 36/37, romanised 15/16, Kannada script 4/4. Resolution steps
used: exact 45, Kannada stem 9, exact + context 4, fuzzy 1. Both failures are one
duplicate pair (T1-011, F1-008): the message names the hospital road ("Old Airport Road") as
well as the home area, and the road is chosen (4.1 km off).

Dedup (`dedup_scores.csv`), card-grouped CV unless noted:

| Setting | Pair P | Pair R | Pair F1 | B³ F1 | Wrong merges |
|---|---|---|---|---|---|
| No dedup | 1.00 | 0.00 | 0.00 | 0.930 | 0 |
| **MiniLM** (text + place + time) | 0.64 | 0.88 | **0.74** | **0.964** | 4 |
| LaBSE | 0.56 | 0.63 | 0.59 | 0.948 | 4 |
| Char TF-IDF | 0.33 | 0.25 | 0.29 | 0.936 | 4 |
| Place + time only | 0.53 | 1.00 | 0.70 | 0.951 | 7 |
| MiniLM text only (no place/time limit) | 0.00 | 0.00 | 0.00 | 0.788 | 137 |

- 7 of 8 true pairs merged. The miss (Munnekollal, T1-023/F1-016) has the right place and time
  but the two writers' texts are dissimilar (cosine < 0.4).
- 3 of the 4 wrong merges are different situations at the same place within the hour; one
  (C070/C007) is a designed hard negative (D20). Of the 4 `near_of` hard-negative card pairs in
  the gold set, 1 is merged.
- Text alone is useless here: every message is about flooding in the same few streets, so place
  and time do most of the work and text mainly separates neighbours.
- Cosine of true pairs vs other pairs (median vs 95th percentile): MiniLM 0.49 vs 0.78,
  LaBSE 0.57 vs 0.56.

### Deviations
| # | Deviation | Reason / action |
|---|---|---|
| P4-1 | Geocoding scores are optimistic. | Part of `aliases.csv` was written after reading the gold messages. Truth points come from the same gazetteer, so the test is "does the mention reach the right gazetteer place", not GPS accuracy. The OSM-only ablation (no aliases) scores the same, which limits the first bias. |
| P4-2 | A message naming two unrelated places (home area and a road) can resolve to the wrong one. | Most-specific-first is a rule; the two failures show its limit. Future work: ask the sender, or prefer places near the people-count/need words. |
| P4-3 | The fuzzy threshold is 0.75 for Kannada (0.8 for Latin). | Kannada spellings vary more after transliteration; set while looking at the OSM-only failures, so tuned on the test set. |
| P4-4 | The 60-minute window fits the scenario cards by design: the gap between the two reports of a pair is 10–50 minutes. | Real repeat reports can arrive hours apart; the window is configurable and the simulator uses the same value. |
| P4-5 | The spec's "held-out set of labelled duplicate pairs" is the 8 gold pairs under cross-validation, not a separate set. | No other human-written duplicate pairs exist. Synthetic pairs are not used for tuning (D24). |
| P4-6 | `torch==2.15.0+cpu`, `transformers==5.27.1` and their tokenizer libraries added to `requirements.txt` (CPU wheel index). | Needed for the frozen encoders (D33, D36). |

### Test results
`python -m pytest -m "not network"`: see the commit; ruff clean.
