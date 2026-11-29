# AI Tooling

## Tools used

| Tool | Used for |
| --- | --- |
| **Claude** (Anthropic), in the Claude app | Mapping the rubric to course concepts and proposing the architecture; drafting the synthetic policy corpus; writing first versions of the code, tests, CI workflow, evaluation harness and documentation; drafting the code for the three follow-up improvements; diagnosing deployment problems from the logs we pasted |


## How we used it

1. **Planning.** We worked through the course lessons and the rubric, then used Claude to map each requirement to course concepts and propose an architecture based on the course's Praxa app. We made the key decisions ourselves: Groq instead of OpenRouter because of free-tier limits, Render for deployment, the fictional company and its policy topics, and including re-ranking and ablations.
2. **Corpus.** Claude drafted the 12 policies from a topic list we approved. A script checks automatically that every key fact in the evaluation set appears in its expected source.
3. **Code.** Claude generated the initial implementation. We ran it, found the problems below, and iterated on fixes with Claude, testing each change locally and on Render before keeping it.
4. **Improvements by Maggi.** Claude drafted the code for per-visitor rate limiting, the refusal-threshold sweep and the blind second-annotator sheet. Maggi reviewed and integrated it, ran the tests, opened each change as a pull request through CI, and independently labelled the 10 sampled answers as the second annotator.
5. **Evaluation.** We ran the evaluation, latency measurements, ablations and threshold sweep ourselves, hand-checked the judge's verdicts as two independent annotators, and interpreted the results, including the failure cases.
6. **Deployment and CI.** We set up the GitHub repository, branch protection, Actions secrets and the Render service ourselves.

## What worked well

- Turning the rubric into a concrete checklist and architecture quickly.
- Generating a large, internally consistent synthetic corpus, with gold evaluation questions checked against it automatically.
- Boilerplate-heavy parts: Flask routes, test fixtures with a fake LLM and fake embeddings, and the GitHub Actions workflow.
- Debugging from evidence: when we pasted Render logs, the cause could be pinned down quickly, such as identical `/health` response sizes before and after warm-up revealing that two processes were involved.

## What didn't work well

- **A retired model.** The first model Claude chose, `llama-3.3-70b-versatile`, still appeared on Groq's models page but had been shut down for free-tier use, and our first chat request failed with a 404. We switched to `openai/gpt-oss-120b`, a one-line configuration change.
- **Memory on Render.** The first deployment loaded the embedding model and the re-ranker together and exceeded Render's free 512 MB. The service silently restarted every minute or two (intermittent 502s). We disabled the re-ranker in production and measured the cost with the ablation.
- **A concurrency bug introduced by generated code.** The warm-up thread Claude wrote started before Gunicorn forked its worker, so the worker inherited a lock held by a thread that no longer existed, and every chat request hung. Diagnosing it took several rounds of logs. The fix loads the model lazily inside the worker process.
- **No real end-to-end testing in Claude's sandbox.** Hugging Face downloads and the Groq API were blocked there, so the code was only tested with fake components, and real runs had to be done by us.


## Lessons

- Verify fast-changing facts, such as model availability and free-tier limits, against the provider's current documentation, not only the generated code.
- Keep tests offline with fake components, so generated code can be verified without API keys or quota. But that's not enough on its own: memory limits and process forking only showed up in production.
- Add logging with timings early. It made every later problem much faster to diagnose.