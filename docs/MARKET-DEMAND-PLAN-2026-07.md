# What the market wants, and the plan to build it

*Research date: 2026-07-20. Builds on `docs/COMPETITIVE-DIFFERENTIATION.md`
(2026-07-16) — that doc mapped CodeForge against Claude/ChatGPT/Copilot
feature-by-feature; this one asks the demand question directly ("what are
buyers actually asking for") and checks it against both the freelance/Upwork
buyer and the enterprise buyer. Sources at the bottom.*

## 1. What the market is actually saying (July 2026)

Three independent signals, all pointing the same direction:

**Enterprise buyers have stopped asking "can it code" and started asking "can I trust it in production."**
The enterprise AI coding-agent market is ~$9.8–11B annualized, but **88% of
agent pilots never reach production** — the blockers are evaluation gaps
(64% of leaders), governance friction (57%), and model reliability (51%),
not model quality. 67% of executives believe their org has already had a
data leak from an unapproved AI tool; only 24% have visibility into which
agents talk to which systems; more than half of deployed agents run with
**no security oversight or logging at all**. Buyers are explicitly
demanding governance tooling, audit trails, and RBAC *over* raw model
performance — a direct reversal from 2024–25 messaging.

**A whole new product category — "agent observability/evaluation" — formed in the last 12 months and is now crowded** (Braintrust, Confident AI, Galileo, LangSmith, etc.), which validates that "can you prove the agent works" is a real, fundable buyer need. None of these tools are code-pipeline-native or ship a human-approval trail — they're generic LLM-eval infra bolted onto whatever agent framework a team already built.

**Freelance/Upwork buyers want the same thing at a smaller scale.** The
highest-value asks in the AI-coding-agent category are security-first code
review organized by severity (critical/warning/suggestion), OWASP-mapped
checks, and — increasingly — proof the agent actually looked at real
production code rather than hallucinating findings. This is the same
"trust" need as the enterprise buyer, just priced at $1.5–8k/mo instead of
六-figure ACV.

**Pricing is shifting to hybrid (base + usage), and pure seat-based is losing deals.** Seat-only vendors are "increasingly disqualified before the demo" in enterprise procurement; hybrid (flat platform fee + usage-based on top) is now the plurality model at ~41% adoption, versus 15% pure-seat. For CodeForge specifically this matters less as a licensing question and more as a **feature** question: buyers expect to see a running cost meter and a budget cap, not just a bill at the end of the month.

**Net-net:** every independent research thread converges on the same three words — **governance, evidence, trust**. This is not a new conclusion for this repo; it's exactly what `docs/COMPETITIVE-DIFFERENTIATION.md` already picked as Tier 1 (Compliance Evidence Packs, Coverage Certificates, Multi-model consensus, Trust Scorecards) four days ago. Confirmed: **none of that Tier 1 list has been built yet** — checked the codebase directly, nothing under those names exists. This plan does not replace that doc; it takes it as the backbone and adds two things the market research surfaced that weren't fully in scope there: **usage/budget visibility as a first-class UI feature**, and **a concrete narrow starting point for the trust-scorecard idea** (since "benchmark the agent" is the single most crowded and hardest-to-differentiate item on the list).

## 2. What NOT to build

Being clear about this saves the most time. Skip:
- **General-purpose LLM eval/tracing** (Braintrust/LangSmith territory) — that market is already crowded with well-funded specialists; CodeForge's edge is being *code-pipeline-native with a human-approval trail*, not a better trace viewer.
- **More LLM providers or model routing sophistication** — not what any research thread flagged as a blocker. Table stakes, already covered.
- **New chat "personality"/agent framework features** (memories, skills marketplaces) — that's the ChatGPT/Claude consumer battleground CodeForge deliberately doesn't compete in.

## 3. The plan — four phases, ranked by (market urgency × existing plumbing)

### Phase A — Trust & evidence (build first: this is the #1 demand signal, and CodeForge has the most existing plumbing for it)

| # | Feature | Why now | Builds on |
|---|---------|---------|-----------|
| A1 | **Compliance Evidence Packs** | EU AI Act Art. 14 (proof of human review) + Art. 12 (event logs) obligations land **2026-08-02** — a hard deadline, not a nice-to-have | audit middleware, `ApprovalTokens`, run docs, `report.py` |
| A2 | **Signed Coverage Certificates** | Directly answers "did it actually look at my code" — the #1 Upwork-buyer objection and the #1 enterprise trust gap | sweep's `examined_files` ledger, `ApprovalTokens` signing |
| A3 | **Narrow Agent Trust Scorecard** (see 3a below — deliberately scoped smaller than the original F4) | "88% of pilots fail on evaluation gaps" is the single loudest stat in the research; this is the cheapest, most credible way to show a number instead of a promise | `verify_agents.py` harness (already exists, ad hoc) |

**3a. Trust Scorecard, scoped down for v1:** the original doc's F4 (periodic canary benchmarking across every specialist × model, trend lines) is the right end-state but risks becoming its own multi-week project and directly competes with well-funded eval platforms on breadth. v1 should instead be: **one-click "run this specialist against N planted/historical bugs in this repo, right now, show precision/recall"** — a single synchronous report, not a scheduled trend system. It reuses `verify_agents.py`'s scoring logic almost directly and turns it from an internal debugging script into a client-facing feature. Trend lines and cross-model comparison become Phase D, only if v1 gets used.

### Phase B — Cost visibility as a UI feature, not just a ledger (the pricing-shift finding)

| # | Feature | Why | Builds on |
|---|---------|-----|-----------|
| B1 | **Pre-run cost estimate** on the Run modal (before clicking Run/Plan) | Buyers now expect a meter, not a surprise bill — this is a UI change, not new infra | `TrackedLLM`, existing per-node cost tracking |
| B2 | **Hard budget caps** per flow/schedule/client, pause-with-approval-to-continue | Same signal, operational half | `TrackedLLM`, existing pause/resume on `FlowRunner` |
| B3 | **Cost roll-up in client reports** | Ties directly to the hybrid-pricing finding — a client paying "cost + margin" needs to see the cost | `report.py`, usage labels (already itemized per node) |

B1+B2 are small (the cost data already exists; this is surfacing it before/during a run instead of only after). B3 is close to already done (reports already show cost tiles per the changelog) — verify and extend to a client-facing summary line rather than rebuild.

### Phase C — Agency/revenue stack (from the original doc's Tier 2, reprioritized down because it's business-model leverage, not market-demand urgency)

| # | Feature | Why | Builds on |
|---|---------|-----|-----------|
| C1 | **Client workspaces + white-label portal** | Turns the $30k/mo roadmap's retainer model from "email a PDF" into a real product surface a client logs into | brand settings, `seed_client`, usage labels, signed report links |
| C2 | **Cross-repo portfolio dashboard + exec weekly email** | Sells to engineering leadership, not ICs — a different (larger) buyer than today | schedules, sweep, reports |

### Phase D — Defensive/deepening (keep as originally scoped, lowest urgency)

Zero-egress certified mode, run replay/model regression diffing, multi-model consensus reviews, policy-as-code gates, full canary trend-line scorecards. These matter for specific RFPs (defense/health/banking) or once Phase A proves the trust story lands — build reactively, not speculatively.

## 4. Sequencing rationale (why this order and not the original doc's order)

The original doc ranked by "timely + high leverage + existing plumbing" and landed A1/A2 in Tier 1 already — that part is confirmed correct by this research and unchanged. What this pass changes:

1. **Multi-model consensus (old F3) moved out of the first wave.** It's compelling but it's also the thing generic eval platforms are racing to build too — differentiation erodes fast. Ship the *evidence* story (A1/A2) and the *scoped* trust number (A3) first; consensus reviews become a Phase D add-on once there's a paying reason to build it.
2. **Cost visibility promoted from "buried in Tier 1's F6" to its own phase.** The pricing-model research was new information this pass surfaced — it wasn't fully weighted in the original doc, and it's cheap to build (data already exists, this is a UI/gating layer) relative to its sales impact (seat-only-style vendors are "disqualified before the demo").
3. **Trust Scorecard (F4) deliberately narrowed.** The original scope (periodic trend lines across every model) is the right long-term feature but the wrong first cut — it's the most crowded, hardest-to-differentiate item on the whole list, and building it big risks shipping something that just replicates Braintrust/Galileo. The narrow version (one repo, one click, real numbers, today) is buildable in days and is a *stronger* demo than a trend chart nobody's populated yet.

## 5. What this means for the Upwork offers specifically

Mapping straight onto the three productized offers in `docs/BUSINESS-ROADMAP.md`:

- **Offer 1 (Security Review Board retainer)** gets dramatically stronger with A2 (Coverage Certificates) and A3 (Trust Scorecard) — "here's proof it read all 97 files, and here's its precision on planted bugs in your repo" is a materially different pitch than "AI reviews your code," and it's the exact objection research shows buyers raise.
- **Offer 3 (Ticket-to-PR)** gets stronger with A1 (Evidence Packs) — "every merged PR has a signed record of who approved what, when" is the enterprise-grade version of the human-gate story already in the demo video.
- **All three offers** benefit from B1/B2 (cost estimate + budget cap) as a trust signal specifically for the *first* client engagement, where "will this run away on API costs" is an unstated but real hesitation.

## Sources

- [Enterprise AI Coding Agents: 2026 Market Guide & Trends](https://www.gartner.com/en/articles/enterprise-ai-coding-agent-market)
- [50+ Enterprise AI Agent Statistics 2026](https://paul-okhrem.com/enterprise-ai-agents-statistics-2026/)
- [AI Coding Assistant Statistics 2026](https://uvik.net/blog/ai-coding-assistant-statistics/)
- [AI Agent Adoption 2026: 120+ Enterprise Data Points](https://www.digitalapplied.com/blog/ai-agent-adoption-2026-enterprise-data-points)
- [Enterprise AI adoption in 2026: Why 79% face challenges — WRITER](https://writer.com/blog/enterprise-ai-adoption-2026/)
- [State of AI Agents 2026: 5 Enterprise Trends — Arcade.dev](https://www.arcade.dev/blog/5-takeaways-2026-state-of-ai-agents-claude/)
- [Enterprise AI Agent Adoption in 2026: Trends & Barriers — Turion](https://turion.ai/blog/state-of-ai-agents-enterprise-adoption-2026/)
- [Best AI Coding Agents in 2026, Ranked — MightyBot](https://mightybot.ai/blog/coding-ai-agents-for-accelerating-engineering-workflows/)
- [Best Code Review Skills for AI Coding Agents 2026](https://www.agensi.io/learn/best-code-review-skills-ai-agents)
- [5 best AI agent observability tools 2026 — Braintrust](https://www.braintrust.dev/articles/best-ai-agent-observability-tools-2026)
- [Top 6 AI Agent Observability Platforms 2026 — Confident AI](https://www.confident-ai.com/knowledge-base/compare/best-ai-agent-observability-tools-2026)
- [AI Agent Pricing Models Explained 2026 — Pickaxe](https://pickaxe.co/post/ai-agent-pricing-models)
- [The 2026 Guide to SaaS, AI, and Agentic Pricing Models](https://www.getmonetizely.com/blogs/the-2026-guide-to-saas-ai-and-agentic-pricing-models)
- [SaaS Pricing Is Breaking: Why Per-Seat Models Don't Survive the AI Agent Era — MindStudio](https://www.mindstudio.ai/blog/saas-pricing-ai-agent-era)
- [How AI Companies Are Monetizing in 2026 — Data-Mania](https://www.data-mania.com/blog/ai-monetization-seats-tokens-hybrid-models/)
- Internal: `docs/COMPETITIVE-DIFFERENTIATION.md` (2026-07-16), `docs/BUSINESS-ROADMAP.md`, `docs/adr/0009-whole-repo-coverage.md`
