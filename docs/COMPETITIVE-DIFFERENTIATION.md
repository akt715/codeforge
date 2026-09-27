# Competitive differentiation — CodeForge vs Claude, ChatGPT/Codex, Microsoft 365 Copilot

*Research date: 2026-07-16. Sources at the bottom — the landscape moves monthly; re-verify before big bets.*

> **Status 2026-09-27 — Tier 1 shipped as the trust layer** (ADR 0012, Trust Center in the UI).
> F1 **evidence packs**: Ed25519-signed, hash-chained ledger, issued automatically when a change
> ends and when its PR opens; per-step model provenance; human vs automated approvals; offline
> verification (`codeforge evidence verify`). F3 **cross-vendor jury**: findings clustered across
> jurors with agreement levels, minority high-severity findings surfaced as *disputed*.
> F4 **canary trust scorecards**: eleven realistic bug classes planted in the repo's own
> functions inside behaviour-preserving refactors, plus clean controls; per-model catch rate,
> false-alarm rate (Wilson intervals), balanced-accuracy trust score, blind spots per bug class.
> New beyond the original list: **blast radius** at every gate (dependents, covering tests,
> centrality, churn, owners, risk score with reasons), **risk-adaptive gates** (high-risk changes
> need a jury, a senior second person, no auto-approval — the F10 idea applied to risk), and a
> **trust report in every PR** CodeForge opens. Still open: F2 (coverage certificates — can reuse
> the evidence signer), F5–F9.

## 1. Where the big three actually are (July 2026)

Honest snapshot first — several things we might assume are unique are **no longer unique**:

| Capability | Claude (Code / Cowork / Managed Agents) | ChatGPT / Codex | M365 Copilot Studio + GitHub Copilot |
|---|---|---|---|
| Autonomous coding agent (issue → PR) | ✅ Claude Code + GitHub app | ✅ Codex cloud tasks | ✅ Copilot coding agent |
| Scheduled / background runs | ✅ Managed Agents scheduler | ⚠️ Automations: max 15 tasks, ≤1/hr, **no webhooks** | ✅ Copilot Studio workflows |
| Custom role agents (tools + instructions) | ✅ subagents, agent teams | ⚠️ skills/memories | ✅ Copilot custom agents (Pro+), Copilot Studio agents |
| Multi-agent orchestration | ✅ Dynamic Workflows (fan-out subagents) | ⚠️ parallel sandboxes, not orchestrated | ✅ A2A protocol (preview), Agent HQ multi-vendor control plane |
| Deterministic workflow canvas + approvals | ❌ | ❌ | ✅ Copilot Studio workflow designer w/ approvals (but not repo/code-native) |
| Self-review / security scanning in the loop | ⚠️ hooks (build your own) | ⚠️ | ✅ code scanning + secret scanning inside coding-agent runs |
| Rubric-graded outcomes | ✅ Performance Outcomes graders | ❌ | ❌ |
| Customer-controlled inference | ✅ Cowork on Bedrock/Vertex/Azure/self-hosted gateway (Apr 2026) | ❌ OpenAI cloud only | ❌ Microsoft cloud only |
| Governance plane (identity, audit, usage) | ✅ Enterprise: SSO/SCIM, audit logs, Compliance API, ZDR | ⚠️ Enterprise workspace controls | ✅ Agent 365 (Defender SPM + Entra + Purview, E7) |

**Implication:** "we have agents", "we have schedules", "we have custom roles", and even "bring your own inference" are table stakes now. Differentiation must come from what a *cloud vendor structurally cannot or will not do*.

## 2. What is structurally closed to them (our durable moats)

1. **The whole control plane self-hosted / air-gapped.** All three run the brain in their cloud. Cowork moved *inference* into the customer perimeter, but indexing, orchestration, storage and audit still live with the vendor. CodeForge runs everything — graph, vectors, workflows, audit, reports — on the customer's box, down to fully offline with Ollama + local embeddings. Copilot cannot function air-gapped at all.
2. **Cross-vendor models inside ONE pipeline.** Per-agent-node provider/model choice (security review on Claude, test-gen on a local model) with one cost ledger. Agent HQ orchestrates vendor agents but one vendor per task, on GitHub's cloud. No vendor will ever optimize for routing work to its competitors.
3. **White-label + embeddable + resellable.** Brand name/accent, SDK (Python/TS), REST — an agency can sell "their" platform. Unthinkable for all three.
4. **Client-facing deliverables.** Branded, signed, shareable HTML reports with verdicts, code excerpts, costs, approver identity. The big three produce output *for the developer who prompted*, never for the developer's *client*.
5. **Human gates as first-class pipeline nodes** — mid-pipeline approvals with email/Slack buttons and a persistent record of who approved, not just "review the PR at the end".

## 3. Unique features to add (ranked)

### Tier 1 — build next (timely + high leverage + mostly existing plumbing)

**F1. Compliance Evidence Packs (EU AI Act / SOC 2 / ISO 42001).**
One click (or per schedule): a signed, immutable bundle for a run or a period — model+version per node, inputs, findings, coverage ledger, human approvals with identity and timestamp, overrides, retention policy. EU AI Act high-risk obligations (Arts. 9–17, 26) land **August 2, 2026**; Article 14 explicitly requires *proof that a qualified human reviewed AI output before action*, Article 12 requires automatic event logs retained ≥6 months. None of the three produce a deployer-side evidence pack for code pipelines. *Builds on:* audit middleware, ApprovalTokens, run docs, report.py. This turns compliance from a checkbox into the **reason to buy**.

**F2. Signed Coverage Certificates.**
Extend the sweep coverage ledger into a verifiable artifact: "security agent vX examined 97/97 files at commit `abc123`", platform-signed, linkable from a PR or release. No competitor can even *say* which files their agent looked at. *Builds on:* `examined_files` ledger, sweep units, ApprovalTokens signing.

**F3. Multi-model consensus reviews (cross-vendor jury).**
Run the same specialist across 2–3 models from *different vendors*; merge findings with agreement scores; disagreements are flagged for the human gate. Structurally impossible for a model vendor to offer neutrally. *Builds on:* AgentProfiles per role, sweep's deterministic merge/dedupe, TrackedLLM cost labels.

**F4. Agent Trust Scorecards (canary benchmarking).**
Productize the `verify_agents.py` harness: plant canary bugs per repo (or use historical fixed bugs), periodically score each specialist × model on precision/recall, show trend lines. Answers the #1 buyer objection — *"does it actually catch things in OUR code?"* — with data. Nobody exposes agent quality metrics.

### Tier 2 — the agency/revenue stack

**F5. Client workspaces + white-label client portal.**
Per-client tenancy (repos, flows, KB, usage) + a branded read-only portal: report history, run status, approve buttons. Per-client cost roll-up → invoice line-item export. *Builds on:* brand settings, `offers.py` seed_client, usage labels, signed report links. Turns CodeForge into a business-in-a-box for agencies — the $30k/mo plan's natural engine.

**F6. Budget guardrails (agent FinOps).**
Pre-run cost estimate on the Run modal, hard budget per flow/schedule/client — pause at budget with an approval to continue, auto-downgrade to a cheaper model for low-risk nodes. M365 *forecasts* Copilot credits; nobody does mid-run hard caps against real BYO-LLM spend. *Builds on:* TrackedLLM, pause/resume.

**F7. Cross-repo portfolio dashboard.**
Scheduled sweeps across every org repo → risk heatmap (security debt, stale deps, coverage trend) + exec weekly report by email. Sells to engineering leadership, not just ICs. *(Roadmap #6, now sharpened by sweep + schedules + reports.)*

### Tier 3 — defensive/deepening

**F8. Zero-egress certified mode.** Runtime network guard: block + log any outbound call except the configured LLM endpoint; produce an egress report per run. With Ollama → provably offline. Strong for defense/health/banking RFPs.
**F9. Run replay + model regression diffing.** Re-run a stored flow against a new model and diff the findings — "what changes if we upgrade the model?" *Builds on:* run docs, content-hash unit cache.
**F10. Policy-as-code review gates.** Org standards as first-class rules agents must check, with per-rule pass/fail in the report ("12 org rules checked, 2 violated"). Copilot custom instructions have no enforcement evidence.

## 4. Positioning one-liner

> The big three sell you an agent. CodeForge is the **governance and delivery layer** that runs *any* of their models (and your local ones) inside human-gated pipelines, on your own hardware, and turns the output into evidence you can hand to a client or an auditor.

Sharper, now that it is built:

> Claude Code writes the change. CodeForge tells you **what it can break, whether other models
> agree, how good your reviewer really is on your code** — and hands your auditor a signed record
> of who approved it.

## Sources

- Claude Code 2026 feature guides: [MarkTechPost](https://www.marktechpost.com/2026/06/14/claude-code-guide-2026-25-features-with-examples-demo/), [Agent SDK docs](https://code.claude.com/docs/en/agent-sdk/overview), [hooks/subagents/skills guide](https://ofox.ai/blog/claude-code-hooks-subagents-skills-complete-guide-2026/), [admin setup](https://code.claude.com/docs/en/admin-setup)
- Claude enterprise/deployment: [Claude Enterprise GDPR/DPA](https://compound.law/en-DE/tools/claude-enterprise/), [data residency](https://platform.claude.com/docs/en/manage-claude/data-residency), [Cowork on Bedrock/Vertex/self-hosted gateway](https://systemprompt.io/guides/claude-cowork-enterprise-deployment)
- OpenAI Codex: [codex product page](https://openai.com/codex/), [Codex app](https://openai.com/index/introducing-the-codex-app/), [Automations / scheduled tasks](https://developers.openai.com/codex/app/automations), [scheduled-task limits](https://help.openai.com/en/articles/10291617-tasks-in-chatgpt), [ChatGPT Work + limits](https://www.iwoszapar.com/p/chatgpt-work-codex-usage-limits)
- Microsoft: [Copilot Studio April 2026](https://www.microsoft.com/en-us/microsoft-copilot/blog/copilot-studio/new-and-improved-agent-governance-intelligent-workflows-and-connected-app-experiences/), [May 2026 (workflows, computer-using agents)](https://www.microsoft.com/en-us/microsoft-copilot/blog/copilot-studio/new-and-improved-computer-using-agents-a-new-workflows-experience-and-real-time-voice-experiences/), [2026 wave 1 release plan](https://learn.microsoft.com/en-us/power-platform/release-plan/2026wave1/microsoft-copilot-studio/planned-features), [M365 agents guide incl. Agent 365](https://www.contextstudios.ai/blog/microsoft-365-ai-agents-the-complete-guide-to-building-and-running-agents-with-copilot-copilot-studio-and-agent-365-in-2026)
- GitHub Copilot: [coding agent updates](https://github.blog/ai-and-ml/github-copilot/whats-new-with-github-copilot-coding-agent/), [Agent HQ / agents](https://github.com/features/copilot/agents), [cloud agent docs](https://docs.github.com/en/copilot/concepts/agents/cloud-agent/about-cloud-agent)
- Enterprise / air-gap / compliance: [air-gapped enterprise assistants](https://intuitionlabs.ai/articles/enterprise-ai-code-assistants-air-gapped-environments), [self-hosted agents for regulated enterprises](https://www.baytechconsulting.com/blog/keep-code-off-cloud-self-hosted-ai-dev-agents), [EU AI Act audit-trail requirements](https://codeslick.dev/blog/eu-ai-act-audit-trail-2026), [AI coding tools vs EU AI Act](https://www.augmentcode.com/tools/ai-coding-tools-eu-ai-act-compliance), [AI audit-trail checklist](https://www.superblocks.com/blog/ai-audit-trail)
