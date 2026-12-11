# Label check: instructions for checkers

Thank you for helping. You will read about 60 short flood messages (Kannada, in Kannada
script or English letters, with some English) and answer two questions about each one.
It takes about 30–40 minutes.

Two people do this separately. **Do not discuss your answers with the other checker or
with the people who wrote the messages** until you have both finished. It is fine to
disagree; that is what we are measuring.

Ideally the checkers are not the people who wrote the messages.

## What to do

1. Open your sheet (`C1.csv` or `C2.csv`) in Google Sheets or Excel.
2. For each row, read **Message** and fill in:
   - **Asking for help? (yes/no)**
   - **Main need**: one word from the list below
   - **Notes** (optional): anything unclear
3. Do not change the `No` or `message_id` columns.
4. Save as **CSV (UTF-8)** with the same file name and send it back.
   (Google Sheets: File > Download > CSV. Excel: Save as > CSV UTF-8.)

## Question 1: Asking for help?

**yes** if the message asks for help **for specific people** in the flood: someone
should come, bring, send or do something for them (rescue, medicine, food, water, a
place to stay, finding a missing person). It counts even if the writer is asking on
someone else's behalf.

**no** for everything else, for example:
- warnings and road or damage reports ("don't take that road", "the bund has cracked")
- news, rumours, alerts, helpline numbers
- prayers, thanks, jokes, complaints, opinions
- offers of help (a volunteer or restaurant offering food)
- "I am safe" messages

## Question 2: Main need

Pick the **one** that fits best. If a message asks for several things, pick the most
urgent, in this order: rescue > medical > missing_person > food_water > shelter >
infrastructure_damage > other.

| Main need | Use for |
|---|---|
| `rescue` | people trapped or in danger who need to be got out (water rising, stuck in a car, on a roof) |
| `medical` | injury, illness, pregnancy emergency, medicine or a doctor needed |
| `missing_person` | someone missing, not reachable, lost |
| `food_water` | food, drinking water or baby milk needed |
| `shelter` | a place to stay, tarpaulins, blankets for people who lost their home |
| `infrastructure_damage` | damaged roads, bridges, walls, power, drains (reports and warnings) |
| `other` | anything else: news, rumours, prayers, thanks, offers, jokes, complaints, "I am safe" |

A message that is **not** asking for help can still have a need other than `other`,
for example a warning about a cracked road is `no` + `infrastructure_damage`.

## Privacy

The messages were written for this project; names and numbers in them are made up.
Please do not share the sheet with anyone else.
