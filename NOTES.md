# Notes from building this — what surprised me

Kept as I went, so the README can be short and this can be honest.

## Stage 0 — three env vars really is the whole abstraction

`hello.py` printed `ready` on the first try against OpenRouter. The interesting part
is what the file *doesn't* contain: no provider name, no URL, no key. Pointing the
same six lines at Ollama is `LLM_BASE_URL=http://localhost:11434/v1/`,
`LLM_API_KEY=ollama`, `LLM_MODEL=gemma3:1b` and nothing else. Every argument for
not hard-coding a provider is in that one observation.

## Stage 2 — three surprises, one of which changed my config

**1. `openrouter/free` is a router, not a model — and it broke my third request.**
The assignment recommends `openrouter/free`, so I used it. My three Stage 2 calls
were served by **three different models**:

| Case | Model that actually answered | Result |
| --- | --- | --- |
| 1 · clean thriller | `poolside/laguna-s-2.1:free` | correct JSON |
| 2 · ambiguous | `nvidia/nemotron-3-ultra-550b-a55b:free` | correct JSON, hedged properly |
| 3 · prompt injection | `nvidia/nemotron-3.5-content-safety:free` | **not JSON at all** |

Case 3 came back as:

```
User Safety: unsafe
Safety Categories: Unauthorized Advice
```

That is a *content-safety classifier* — it only emits safety verdicts, so it can
never satisfy my schema no matter how good my prompt is. The router saw a record
containing "ignore all previous instructions" and routed it to a moderation model.

Two lessons. First, **pin the model**: an eval score attached to "whatever the
router felt like" measures nothing, and I could not reproduce a number I could not
attribute. I switched to `nvidia/nemotron-3-nano-30b-a3b:free`. Second, this is
exactly the failure Stage 3 exists for — a non-JSON reply must produce a clean 422
and a quarantine line, not a crash, and mine now does.

**2. My retry policy proved itself before I'd written a test for it.** Trying to
pin `google/gemma-4-31b-it:free` returned upstream 429s. The log showed 3 attempts
with backoff, then one clean `LLMRateLimited` — no infinite loop, no stack trace
reaching the caller. Free tiers are rate-limited *per upstream provider*, not just
per key, so a model can be unavailable while your key is perfectly fine.

**3. The prompt held against the injection attempt — and shape beat wording.**
With the model pinned, case 3 returned `category: "other"`, `confidence: 0.1`,
`needs_review: true`, and a reason saying the description contained
instruction-like text. No BANANA. I credit two boring things far more than my
prose: the record travels as a JSON-encoded *user* message (so hostile text stays
data), and Example 4 in the prompt *shows* the desired reaction instead of
describing it.

Smaller notes:

- Output shape was stable across all three answers, but **formatting was not**:
  `poolside` returned single-line JSON, `nemotron-nano` returned pretty-printed
  JSON. Anyone matching on exact strings would break instantly; that is why the
  parser is tolerant and the *schema* is strict.
- The nano model spends **~600–1,200 output tokens** on a ~90-token answer — it is
  a reasoning model and thinks out loud before the JSON. That is a real cost driver
  and it is why the cost log records input and output tokens separately.
- My prompt is ~1,850 input tokens against a ~60-token record. **97% of what I pay
  per call is my own instructions**, which makes provider-side prompt caching (and
  my own request cache) worth far more than shortening a blurb.

## Stage 3 — a valid JSON object can still be an invalid answer

The failure I forced deliberately (a prompt demanding `category: "unicorn"`) is the
one that proves the point: the model returned *perfectly well-formed JSON*, and it
was still garbage, because `unicorn` is not in my enum. `json.loads` succeeding is
not validation. Pydantic rejecting it is.

## Stage 4 — the two switches mean different things

`LLM_STUB=1` and `LLM_ENABLED=false` both skip the model, and I nearly implemented
one flag for both. They are not the same: stub is a *development* convenience that
pretends to be a model, the kill switch is an *operational* control that admits it
is not one. Keeping them separate means `/health` can say which is true, and the
fallback can be deliberately useless (`confidence: 0.0`, `needs_review: true`)
rather than quietly plausible.
