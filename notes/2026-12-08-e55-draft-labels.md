# E55 error-analysis labels: Claude's draft for Sam to check (Dec 8)

*Written by Claude, Dec 8, from `notes/evidence/E55.txt` (rerun 12:45, with successors). Labels follow D64 (8) and D65 (1). Review: pending (Sam).*

Each case gets one **label** (what happened to the detail) and a **where** (in the rewrite itself, or later, in an ingestion update written from a memory a rewrite had changed). Cases that share a memory are marked "same as".

## Stratum A: replace lost the detail (28)

| # | Detail | Label | Where | Note |
|---|---|---|---|---|
| 1 | 'this morning' (coffee) | merged with another memory | later update | coffee entries merged into one running list; the session-128 update rewrote the list and dropped June 3 |
| 2 | 'by the end of next week' | merged with another memory | later update | the email memory was folded into an unrelated project-proposal memory (s63) |
| 3 | '15%' | lost detail | rewrite | narrowed to the current request: "has requested the removal of the deliverable…" |
| 4 | 'Localization Coordinators' | lost detail | rewrite | narrowed to the current request (removal); later updates built on it |
| 5 | 'Computer Science Department' | lost detail | later update | last rewrite held it; the s78 update of the merged project memory dropped it |
| 6 | '4 days' | lost detail | rewrite | narrowed to the current request (editing the meeting notes) |
| 7 | 'Technology Integration Partners' | lost detail | rewrite | narrowed to "Please remove 'Regional Media Operations Team'…" (traced, `demo/trace_stakeholders.json`); the update was then written from the rewrite |
| 8 | '5%' | lost detail | later update | a rewrite compressed the proposal; the s90 budget update was written from it as a one-line note |
| 9 | 'Chief Technology Officer' | made vaguer | later update | update written from the rewritten attendee list kept names, dropped titles |
| 10 | 'Chief Financial Officer' | merged with another memory | later update | same as 2 |
| 11 | 'Editorial Calendar for the upcoming 6 months' | made vaguer | rewrite | "an Editorial Calendar" |
| 12 | objective (energy agencies) | made vaguer | rewrite | objective shortened |
| 13 | 'Plant Manager - Munich' | made vaguer | rewrite | names kept, titles dropped |
| 14 | '$6.23' | changed value | later update | the s72 update replaced it with another coffee on the same day ($8.63) |
| 15 | '$7.52' | changed value | rewrite | the rewrite took a newer breakfast's value, $5.81 (traced, `demo/trace_breakfast.json`) |
| 16 | 'coffee' | changed value | later update | same as 14 |
| 17 | 'Principal Investigator' | lost detail | later update | same as 5 |
| 18 | 'targeted webinars' | lost detail | later update | update rewrote the email memory as a note about recipients; key points dropped |
| 19 | 'over five years' | lost detail | later update | same memory as 8 |
| 20 | 'this morning' (coffee) | merged with another memory | later update | same as 1 |
| 21 | '$3.91' | merged with another memory | later update | same as 1 |
| 22 | 'Product Marketing Team' | lost detail | later update | s123 update of a rewritten proposal dropped the stakeholder list |
| 23 | 'Global E-commerce Operations Lead' | lost detail | rewrite | narrowed to "adding the objective…"; stakeholders dropped |
| 24 | '6 months' | made vaguer | rewrite | same memory as 11 |
| 25 | 'Platform Architecture Team' | lost detail | later update | s122 update dropped a recipient |
| 26 | '$9.84' | changed value | rewrite | the rewrite took a later lunch's value, $13.83 |
| 27 | 'VP Regional Operations' | made vaguer | later update | same as 9 |
| 28 | 'Local Utility Companies…' | lost detail | rewrite | narrowed to a removal request, then merged into the proposal |

**Tally (A):** lost detail 13, made vaguer 6, merged with another memory 5, changed value 4, invented detail 0, **grader missed 0**. **Where:** 12 in the rewrite itself, 16 in a later ingestion update written from (or merged with) a memory a rewrite had changed. Several cases share a memory, so there are fewer distinct events than cases.

**Reading:** none of replace's sampled losses is a grader miss, so the measured drift is real. More than half happen one step later: the rewrite narrows or compresses a memory, and the next time the user updates that record, ingestion writes the update from the rewritten text, so the loss becomes permanent.

## Stratum B: keep lost the detail (8)

| # | Label | Where | Note |
|---|---|---|---|
| 29 | lost detail | later update | original and its compressed copy both superseded by a budget-only update (s90) |
| 30 | lost detail | later update | the user's change of preference was written without the earlier reason ("energy") |
| 31 | lost detail | later update | updates written from narrowed copies |
| 32 | unclear | later update | successor lists deliverables; needs the full text to judge |
| 33 | changed value | later update | merged with other coffee entries |
| 34 | merged with another memory | later update | same memory as 33 |
| 35 | lost detail | later update | same memories as 31 |
| 36 | lost detail | later update | same memories as 29 |

**Reading:** keep's few losses all happen in later updates, when ingestion writes from a kept copy instead of the original.

## Stratum C: keep's conflicting copies (6)

| # | Label | Note |
|---|---|---|
| 37 | made vaguer | the copy summarizes the agenda ("publication planning"); differs, doesn't contradict |
| 38 | measure artifact | generic probe 'this morning' matches several coffee memories; copies give resolved dates |
| 39 | grader missed | copy says "discussing a proposed Redis caching layer for the product catalog" |
| 40 | made vaguer | copy keeps names, drops titles |
| 41 | measure artifact | 'this morning' resolved to a date |
| 42 | measure artifact | same as 41 |

**Reading:** no sampled conflicting copy contradicts the original. Three are artifacts of a very generic probe, so the 3.3% is an upper bound on copies that differ, not a count of contradictions.

## Stratum D: replace rewrote and the detail survived (6)

43 kept (rewrite folded in the user's budget change), 44 kept (narrowed, but the recipients survived), 45 kept (titles dropped, name kept), 46 kept (merged lunch into a breakfast list, correctly), 47 kept (date resolved, later steps appended), 48 held at the end by another memory (this line's update dropped "jazz").
