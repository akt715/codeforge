# What the market needs — evidence-backed plan

*Research date: 2026-07-20. This supersedes the earlier draft of this file,
which leaned on SEO aggregator blogs, vendor pricing pages, and a
misread regulatory deadline. This version is built on two primary,
large-sample, peer-methodology sources — the Stack Overflow 2025 Developer
Survey (~49,000 developers) and Google's 2025 DORA report (~5,000
professionals, 100+ hours qualitative) — cross-checked against Upwork's
official demand data. Complements `docs/COMPETITIVE-DIFFERENTIATION.md`
(feature-by-feature vs the big three); this doc answers "what does the
market actually need, per the best available evidence."*

## 1. The one finding everything rests on

Two independent, high-authority studies converge on the same conclusion, and
it is not "better models" or "more features":

> **The bottleneck to AI in software is no longer model capability. It is
> trust, verification, and the surrounding platform / control system.**

**Stack Overflow 2025 (~49k developers):**
- 84% use AI tools, but trust in their accuracy fell to **29%** — down 11
  points in a single year.
- **46% actively distrust** AI accuracy; only **3%** "highly trust" it.
- The developers with the most accountability trust it *least* (experienced
  devs: ~20% "highly distrust").
- The **#1 frustration (45%)**: "AI solutions that are almost right, but not
  quite" — which makes debugging slower, not faster.

**Google DORA 2025 (~5k professionals):**
- AI is "the great amplifier" — it magnifies existing strengths and
  weaknesses. It raises throughput but *lowers delivery stability* unless the
  team has **strong automated testing, mature version control, and fast
  feedback loops**.
- The single strongest predictor of getting value from AI: **"a high-quality
  internal platform directly correlates with an organization's ability to
  unlock the value of AI."**
- DORA's own recommendations to adopt AI safely: clarify AI policy, **connect
  AI to your internal context**, **fortify safety nets (controlled deployment
  + reviews)**, **invest in your internal platform**, focus on end-users.

## 2. Why this is decisive for CodeForge (not a marketing angle — the data)

DORA's prescription for safe AI adoption reads almost line-for-line like a
description of what CodeForge already is. This is the whole point:

| What DORA 2025 says teams need | What CodeForge already is |
|---|---|
| "Invest in your internal platform" (top predictor of AI ROI) | a self-hosted internal platform for AI dev work |
| "Connect AI to your internal context" | knowledge-graph + vector indexing of *your* repo |
| "Fortify safety nets: controlled deployment + reviews" | human-gated plan → diff → PR approvals |
| "Robust control systems, mature version control" | isolated git workspace per workflow, gated commits |
| "Strong automated testing" (converts throughput → stability) | validation step + `test` agent (today a step, not a headline) |

And Stack Overflow explains *who buys and why*: the accountable developers —
the ones who sign off on production — trust AI least, and their top pain is
"almost right but not quite." That is the precise, evidence-backed rationale
for **human gates + proof of what the agent examined**. They will pay for a
system that *forces verification*, not one that generates faster.

**Implication:** CodeForge is not chasing the market. Per Google's own
research, its existing architecture *is* the documented answer to why AI
adoption fails. The primary job is far less "build new features" than it is
"sharpen and prove the one capability the data says matters, and say it in
the market's own words."

## 3. The plan, ranked by evidence strength

### Tier 1 — Elevate testing from a step to a headline safety-net (the one clear build)

DORA names **strong automated testing** as *the* control that converts AI's
speed into stability rather than instability. CodeForge has a validation step
and a `test` agent, but this is buried. Make it a first-class, provable
capability:

- **T1. "Green-gate" enforcement.** A workflow option: the diff gate cannot be
  approved unless the agent's change keeps the test suite green (or the agent
  wrote passing tests for the new behavior). Surfaces pass/fail counts on the
  approval card. *Builds on:* existing Validator + `test` agent + gate nodes.
- **T2. Test-evidence in the report.** "7 tests run, 7 passed; 5 new tests
  written for the changed behavior" as a line in the client-facing report —
  the concrete proof the accountable buyer wants. *Builds on:* `report.py`,
  validation results already captured in run docs.

This is the highest-evidence, lowest-risk build: it's the one thing both
studies independently point at, and most of the plumbing exists.

### Tier 2 — Prove the agent looked (directly answers "almost right but not quite" + the trust gap)

The #1 developer frustration is confident-but-wrong output. The antidote is
evidence of grounding, which CodeForge's sweep coverage ledger already
produces internally but doesn't expose:

- **T3. Coverage summary in every review report.** "Security agent examined
  94/94 files at commit abc123" — turns the internal `examined_files` ledger
  into the buyer-facing proof that the agent actually read the code rather
  than pattern-matching. *Builds on:* sweep ledger (already exists).
- **T4. Grounded-findings emphasis.** Every finding already carries
  `location` (file:line) + `confidence`; make low-confidence findings visibly
  flagged in the report so the human reviewer's attention goes where the agent
  is *least* sure — the exact "almost right" failure mode. *Builds on:*
  `_sanitize_findings`, existing confidence field.

### Tier 3 — Deepen the "connect AI to internal systems" surface (the Upwork demand vector)

Upwork's official 2026 data: **AI Integration +178% YoY**, the fastest-growing
paid category — "connecting AI to existing systems." DORA independently says
"connect AI to your internal context." Both point at integration breadth. The
recent GCP connector was the right instinct; continue it:

- **T5. More of the client's actual stack.** AWS / Azure cloud connectors
  (mirror the GCP pattern), more CI systems, more issue trackers. Each new
  integration is directly sellable as an "AI Integration" engagement — the
  category the demand data says is growing fastest. *Builds on:* the connector
  manifest system, `gcp.py` as the template.

### Tier 4 — Cost visibility (supporting, not headline)

Still worth doing — "every failed agent run is wasted money" is a real
secondary complaint, and pre-run estimates + budget caps are cheap because the
per-node cost data already exists. But the primary research does not make this
a lead; it's a trust-supporting detail, not the reason anyone buys. Keep it
small: pre-run estimate on the Run modal + a hard budget cap with
pause-to-continue.

## 4. What NOT to build (and why the earlier draft was wrong to lead with it)

The earlier version of this doc led with **compliance evidence packs / EU AI
Act urgency**. That was a mistake, on two counts now verified:
- The EU AI Act **high-risk obligations were deferred to December 2027** (Digital
  Omnibus, confirmed via multiple law-firm primary sources) — there is no
  imminent deadline forcing anyone to buy a compliance feature.
- More importantly, **no primary buyer-signal source ranks compliance
  paperwork as a top need.** Both large surveys rank *trust and verification*
  first. Compliance is a real enterprise upsell *later*, but leading with it
  optimizes for a buyer you are not selling to yet and a deadline that isn't
  real.

Also skip: general-purpose LLM eval/tracing (crowded — Braintrust/Galileo),
more model-routing sophistication (table stakes, no source flags it),
consumer-style agent "memories/skills" (not CodeForge's game).

## 5. Positioning (in the market's own words, straight from the data)

> Developers trust AI code the least when they're the ones accountable for
> it — and the #1 complaint is output that's "almost right, but not quite."
> Google's DORA research says the fix isn't a better model; it's an internal
> platform with real safety nets — testing, version control, human review.
> **CodeForge is that platform: it runs any model against your own indexed
> code, behind human approval gates, and proves what it tested and what it
> examined before anything ships.**

## 6. How this maps to the Upwork offers

- **Offer 1 (Security Review Board):** T3 (coverage summary) + T4 (grounded
  findings) are the differentiators — "proof it read all your files, with the
  uncertain findings flagged for you" beats a $24/seat diff-bot on the one
  axis (trust) the data says buyers care about most.
- **Offer 3 (Ticket-to-PR):** T1/T2 (green-gate + test evidence) are the story
  — "no PR is approvable unless the change keeps your tests green, and the
  report proves it" is the DORA safety-net finding made concrete.
- **All offers / new work:** T5 (more integrations) *is* the fastest-growing
  paid Upwork category — sell integration engagements directly.

## Sources

Primary / high-authority:
- [Stack Overflow 2025 Developer Survey — AI section](https://survey.stackoverflow.co/2025/ai/) (~49k developers)
- [Stack Overflow: developers willing but reluctant on AI](https://stackoverflow.blog/2025/12/29/developers-remain-willing-but-reluctant-to-use-ai-the-2025-developer-survey-results-are-here/)
- [Google DORA 2025 report (landing)](https://dora.dev/dora-report-2025/) (~5k professionals)
- [Announcing the 2025 DORA Report — Google Cloud](https://cloud.google.com/blog/products/ai-machine-learning/announcing-the-2025-dora-report)
- [DORA 2025 analysis — RedMonk (analyst firm)](https://redmonk.com/rstephens/2025/12/18/dora2025/)
- [Upwork In-Demand Skills 2026 (investor release)](https://investors.upwork.com/news-releases/news-release-details/upworks-demand-skills-2026-demand-top-ai-skills-more-doubles-ai)

Regulatory correction (EU AI Act high-risk deferral to Dec 2027):
- [Gibson Dunn — EU AI Act Omnibus postponed high-risk deadlines](https://www.gibsondunn.com/eu-ai-act-omnibus-agreement-postponed-high-risk-deadlines-and-other-key-changes/)
- [DLA Piper — deferral of high-risk AI obligations](https://knowledge.dlapiper.com/dlapiperknowledge/globalemploymentlatestdevelopments/2026/The-Digital-AI-Omnibus-Proposed-deferral-of-high-risk-AI-obligations-under-the-AI-Act)

Internal: `docs/COMPETITIVE-DIFFERENTIATION.md`, `docs/BUSINESS-ROADMAP.md`
