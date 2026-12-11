# Gold set: how to run it

The gold set is the human-written test set (CHANGELOG D2, D19). It is **never used for
training**. Writers see only their own sheet and `WRITER_INSTRUCTIONS.md`; they never see
`scenario_cards.csv` (it holds the labels) or the synthetic templates.

| File | What | Committed |
|---|---|---|
| `scenario_cards.csv` | 100 situations with their expected labels | yes |
| `WRITER_INSTRUCTIONS.md` | what writers do, in English and Kannada | yes |
| `packs/W1.csv` ... | one sheet per writer: code, situation, blank message column | yes |
| `packs/assignment.csv` | which writer got which card and role | yes |
| `returned/W1.csv` ... | the filled-in sheets you get back | yes (no real names or numbers) |
| `gold_messages.csv` | merged messages + card labels, made by `collect-gold` | yes |

## Steps

1. **Make the sheets** (already done for W1–W4; rerun if the number of writers changes):
   `python -m crisislink make-writer-packs --writers W1 W2 W3 W4`
2. **Share each sheet.** In Google Sheets: *File > Import > Upload* `packs/W1.csv`, share it
   with writer 1, together with `WRITER_INSTRUCTIONS.md`. Google Sheets on a phone is best:
   people type there the way they type on WhatsApp.
3. **Collect.** When a writer is done: *File > Download > Comma-separated values*, and save
   it as `returned/W1.csv` (the file name must be the writer code). From Excel use
   *Save as > CSV UTF-8*; plain "CSV" destroys Kannada text.
4. **Merge:** `python -m crisislink collect-gold`. It lists blank rows and mistakes, and
   prints the language mix and the number of duplicate pairs.
5. **Check the labels.** Two people, separately, check each message against its labels
   (next step of Phase 1b; tooling to come).

## Card design

- 100 cards. 52 are **paired**: role A (the person in the situation) and role B (a
  neighbour, relative, volunteer...) go to two different writers. Their two messages
  describe the same incident: a true duplicate pair.
- 17 cards have `near_of`: a different situation close to another card (same street,
  same landmark). They test that deduplication does not merge different incidents.
- Categories: rescue 35, medical 10, food_water 12, shelter 6, missing_person 6,
  infrastructure_damage 6, other (not a request) 25.
- `minute` is minutes since the flood started; role B reports come 5–70 minutes after role A.
- Places are real public localities and landmarks in the 2022 flood area (Bellandur,
  Varthur, Mahadevapura, Sarjapur Road, Marathahalli, Whitefield and nearby).

## Chat-collected messages (`team_messages.csv`)

Written 2026-12-11, one situation at a time in a chat session, and saved verbatim.
Labels come from the scenario cards (`card_id`, `role`); they still need the two-checker pass.

| writer_id | who | messages | how |
|---|---|---|---|
| team_1 | project team member | 40 (role A) | voice-typed or typed; Kannada script with English words |
| friend_1 | a friend of the team member, not on the team | 21 (13 A, 8 B) | typed in English letters; writer confirmed all are their own words |

- The 8 friend_1 role-B messages describe the same incidents as team_1 messages: 8 cross-writer duplicate pairs.
- Left out: friend_1's helpline message (C083-A). It carried a "sample/fictitious number" note and markdown bold, so it reads as tool-written.
- Edited: one phone number in F1-020 that looked real was replaced with `90000 00000`. No other text was changed.
- Known limits: team_1 is on the project team; team_1 messages are long and complete (median 32 words); only two writers.

## Labels (`gold_labels.csv`)

Each label is the label of the scenario card the message was written for. One person then
checked the card labels blind (CHANGELOG D30).

- **Checker:** team_1. They read each message in chat, in the order of `check/C1.csv`, without
  seeing the card labels, and answered "asking for help? yes/no" and the main need. Answers
  are in `check/single_check.csv`; `python -m crisislink single-check` compares them with the cards.
- **Not independent:** the checker wrote 40 of the 61 messages, and there is only one checker.
  The numbers below measure how well the messages carry their card's label for one reader.
  They are not inter-annotator agreement and must not be reported as such.
- **Result:** 55 `confirmed` (checker and card agree on both fields) and 6 `disputed`.
  - Actionable: 96.7% agreement, kappa 0.91.
  - Category: 93.4% agreement, kappa 0.92.
  - By writer: friend_1 20/21 confirmed, team_1 35/40.
- **Disputed rows keep the card label.** The checker's answer is kept in the `checker_team_1`
  column. Gold-set results are reported on all 61 rows and on the 55 confirmed rows.

| message | card | checker |
|---|---|---|
| T1-003 | yes / food_water | no / food_water |
| T1-018 | no / infrastructure_damage | yes / infrastructure_damage |
| T1-030 | no / other | no / infrastructure_damage |
| T1-033 | yes / rescue | yes / medical |
| T1-038 | yes / missing_person | yes / rescue |
| F1-009 | yes / missing_person | yes / rescue |

If two independent checkers become available later, hand out `check/C1.csv` and
`check/C2.csv` with `check/CHECKER_INSTRUCTIONS.md`, put the returned sheets in
`check/returned/` and run `python -m crisislink check-agreement`. That replaces these labels
and reports Cohen's kappa between the two checkers.

## Entity marks (`entities.csv`)

Names, places and other details inside each message, for testing entity extraction (spec
task C) and, later, geocoding (CHANGELOG D32).

| Type | What it marks |
|---|---|
| `LOCATION` | any place name, also outside Bengaluru |
| `PEOPLE_COUNT` | how many people ("8 jana", "ಮೂವರು") |
| `VULNERABLE` | elderly people, children, babies, pregnant or disabled people, ages of 60+, and anything the checker judged as making someone vulnerable |
| `NEED` | what the person asks for |
| `PHONE` | phone numbers |
| `PERSON` | real names (none in this set) |

- **How they were made:** the rule extractor (`crisislink.nlp.rules`) pre-marked every message
  (`entities_premarked.csv`, 195 marks). team_1 then went through all 61 in chat, 10 at a time,
  and kept, removed or added marks (`check/entity_check.csv`). `python -m crisislink
  entities-from-check` applies those answers.
- **Result:** 218 marks: 188 rule marks kept, 7 removed, 30 added by the checker.
  - LOCATION 70, NEED 73, VULNERABLE 50, PEOPLE_COUNT 24, PHONE 1.
- **Span rules:**
  - A mark is always text that is in the message, copied exactly.
  - A Kannada word keeps its case ending ("ಮಹದೇವಪುರದಲ್ಲಿ").
  - "ಮೂರು ಮಕ್ಕಳು" is a count ("ಮೂರು") plus a vulnerable word ("ಮಕ್ಕಳು").
  - Marks never overlap.
- **Limits:**
  - One checker, who also wrote 40 of the messages.
  - The checker started from the rule marks, so this set favours the rules. Rule precision of
    0.96 and recall of 0.86 on it are upper bounds (P2-5). It is a fair test for any other
    extractor, such as the Phase 3 model.
  - Some NEED marks are whole requests ("ಸುರಕ್ಷಿತವಾಗಿ ಕರೆದುಕೊಂಡು ಹೋಗಿ"), not single items.
