# Mentor Feedback Log: Vantage PR Agency

Keep one row per piece of feedback. Close a row only when you have evidence (a commit, PR or file) and the mentor has seen it.

| # | Date | From | Feedback (their words, shortened) | What I will do | Status | Evidence |
|---|---|---|---|---|---|---|
| 1 | [date] | Week 2 reviewer | Submission focused on competitor analysis, not data understanding. Needs: load and explore the dataset, confirm the ML task type, document class balance and feature types, propose 3 modelling approaches. | Get the brief and dataset, run `week2_eda.py`, write up the report, resubmit. | **Blocked: waiting for dataset and brief** | [commit / PR link] |
| 2 | | | | | Open | |
| 3 | | | | | Open | |

**Status values:** Open, In progress, Blocked, Done (waiting for mentor to confirm), Closed.

## How to handle each piece of feedback
1. **Write it down as they said it.** Do not reinterpret it yet.
2. **Check you understand it.** If it is vague ("improve the model"), ask: "What would good look like, and which metric or example should I aim for?"
3. **Rank it.** Fix anything that blocks a milestone first, then correctness, then style.
4. **Fix it on a branch** (for example `fix/week2-feedback`), with one commit per piece of feedback and a message that names it: `Address feedback #1: add dataset analysis`.
5. **Reply with evidence.** Say what changed and where, not just "done".
6. **Re-check the original wording** before you mark it Done, so you fix what was asked and not what you assumed.
7. **Look for the pattern.** If the same kind of feedback appears twice, add it to your own checklist (for example: "Read the milestone text and tick every listed item before submitting").

## Reply templates
**When you have fixed something:**
> Thanks for the feedback on [topic]. I changed [what] in [file/PR link]. It now [result, e.g. covers class balance and feature types with the real dataset]. Could you confirm this addresses your point?

**When the feedback is unclear:**
> Thanks. To make sure I fix the right thing: do you mean [interpretation A] or [interpretation B]? A quick example of what you would accept would help.

**When you disagree or something is not possible:**
> I looked at [suggestion]. I could not do it because [specific reason, e.g. the dataset is not available]. Here is what I did instead: [alternative]. Does that work, or should I take another approach?

## Before every submission
- [ ] I re-read the milestone text and every listed item is covered
- [ ] Numbers come from real runs, not placeholders
- [ ] The summary matches what is actually in the repo
- [ ] Open feedback rows are updated
