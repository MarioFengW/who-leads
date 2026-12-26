# Poster and demo context

One folder per research line, written so that an AI (or a teammate who never read the code) can build the
final poster and demo from it. The deadline is the poster session on **Dec 28, 2026**.

## How we merge

1. Each member adds **only their own folder**, `docs/poster_context/<line>/`, on their own branch. Nobody edits
   another member's folder, so the branches merge without conflicts. This README comes from `rolecarry`; change it on
   the merged branch only.
2. When all folders are pushed, merge the branches into one `poster` branch.
3. Give the AI this whole directory and the prompt at the end of this page.

| Folder | Line | Owner | State |
|---|---|---|---|
| `rolecarry/` | one policy that changes role with its partner (shared TidyCarry world) | Ryan | ready |
| to add | Lucas's TidyCarry policies | Lucas | |
| to add | handover, imitation learning, probes and cross-play between teammates' policies | Mario | |
| to add | pot carry, RoboFactory, cameras | Sean | |

## What each folder contains

- `CONTEXT.md`, at most about 4 pages, with the sections below.
- `numbers.json`: every number the poster may use, each with the file it comes from.
- `assets/`: a few pictures, data for figures, short replays (keep the folder under about 10 MB).

Sections of `CONTEXT.md` (copy this list):

1. **One sentence** a visitor remembers.
2. **Problem**: what goes wrong without the work.
3. **The story**: 3 to 6 turning points. For each: *what we saw, what we thought, what we changed, what happened
   (number)*. Include the attempts that failed; they show the work better than a list of features.
4. **Method**, short enough to draw.
5. **Results**: at most 3 headline numbers, each with its baseline, sample size and number of training seeds.
6. **What still fails.**
7. **May say / may not say**: claims the data supports, and tempting ones it does not.
8. **Demo**: what a visitor does and sees, how to start it, what to do if it breaks.
9. **Assets**: file, what it shows, where it belongs.
10. **Links to the other lines.**

## Rules for the poster

From the TA's slides (*How to design an academic poster*):

- A0, portrait. File name `EV_groupX.pdf`.
- Title 72 pt, section titles 48-60 pt, body text 34-40 pt. No tiny text inside figures.
- Pictures before text. The most important content in the centre or another prominent place. White space separates topics.
- Usual parts: title, authors, institution and logo, QR code; motivation or challenge; key insights; method;
  quantitative and qualitative results and an ablation.
- Tables: no full borders; an arrow for the better direction; best value bold, second underlined; standard deviations if
  possible. Ablation tables show each ingredient as a column with a check mark, not as footnote symbols.
- Bring a laptop for a live demo.
- The template is optional: the TA does not want every poster to look the same.

Our own:

- **Show how we solved it**, not only the final score: problem, wrong turn, finding, fix.
- One question holds the four lines together: **who leads?** Each line answers a part of it.
- Different lines use different robots, rooms and success rules. Never put their numbers on one axis.
- Colours: **blue = the partner (or the visitor), orange = our policy**, on the poster and in the demo.
- Every number on the poster must be in a `numbers.json`, with its conditions.

## Prompt for the final AI

```text
Build an A0 portrait poster and a one-page demo script for our course project "Who leads?".
Read docs/poster_context/README.md first, then every CONTEXT.md and numbers.json below it.

Audience: a professor and teaching assistants who walk past many posters. In 10 seconds they should
understand the question and want to try the demo; in 2 minutes they should understand how we got to the
answer.

1. First propose, in plain text, the single story that joins the lines, the 4 to 6 panels, and for each
   panel its one message, its figure and its numbers. Say what you leave out. Wait for our approval.
2. Give the problem-solving process a prominent panel: what failed, what we found, what changed.
3. Use only numbers from numbers.json and respect each "may not say" list. If something is missing, ask;
   do not invent it.
4. Follow "Rules for the poster". Draw figures from the data, larger and simpler than the evidence plots.
5. At the end list every number on the poster with its source, and check the font sizes on the A0 page.
```
