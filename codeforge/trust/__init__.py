"""The trust layer: evidence that the humans at CodeForge's approval gates can
act on, and that someone who was not in the room can check afterwards.

A coding agent is only as useful as the confidence of the person approving
its work. Four independent pieces raise that confidence, each answering one
question a careful reviewer asks:

* `impact`   — *what can this change break?* Blast radius from the persistent
               code graph: dependents, transitive reach, covering tests,
               centrality, churn, owners, and a risk score with reasons.
* `jury`     — *would another model agree?* The same diff reviewed by several
               models from different vendors, findings merged with agreement
               scores, disagreements surfaced for the human.
* `canary`   — *does the reviewer catch real bugs in OUR code?* Known bugs
               planted in the repository's own code, and each reviewer × model
               measured on how many it catches and how often it cries wolf.
* `evidence` — *can we prove what happened?* A signed, tamper-evident record
               of a change: what was asked, what was produced, which models
               judged it, what they found, and who approved each gate.

Everything runs on the operator's own infrastructure and works with any mix of
model vendors — including fully offline — which is precisely what a model
vendor's own tooling cannot offer.
"""
