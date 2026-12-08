# Agent server degenerated overnight (Dec 8)

*Written by Claude, Dec 8, from Sam's EVO output.*

- **What happened.** After the main Stage 1 run finished (00:15 PT, 08:15 UTC), two jobs were started on the agent server at once: the Stage 1 answers (`run_stage1_answers.py`) and the fresh-call repeat run (`run_stage1.py --seed 1`). The server runs with one slot (`-np 1`), so their requests interleaved. Within about an hour the agent began answering with one repeated character ("3333…") until its output limit: cut-off agent calls rose from 4 of 50 (answers, 08 UTC) to 24 of 85 (10 UTC) and to every call from 11 UTC on. A raw response (2,486 prompt tokens, 1,024 completion tokens, finish `length`) was nothing but "3".
- **Cause: not known.** It started when two clients first shared the server, after it had run without a restart since Nov 6. A known class of llama.cpp problems with cached state when prompts alternate is a plausible cause, not a checked one. Restarting the agent (Dec 8, 10:02 PT) cleared it.
- **What is safe.** The main Stage 1 run (tag `stage1`): 0 cut-off calls in any hour, single client, finished before the two jobs started. E53 rests on it.
- **What is set aside (renamed, not deleted, D30).** Every answer file the answers job wrote; the seed 1 run's folder; and the cached raw calls of both jobs from 08 UTC on (`scripts/set_aside_calls.py`), since calls that finished early while the server was degrading are cached and a rerun would otherwise reuse them.
- **From now on.** One job at a time on each model server. Before a long job, send one fresh (uncached) test call; `check_models.py` answers from the cache and does not show a broken server.
