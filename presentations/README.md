# BeachGuard presentations

- `BeachGuard_Revised_Scope.pptx` / `.pdf`: revised project scope and proposed evaluation plan.
- `BeachGuard_Proposal.pptx` / `.pdf`: original proposal, retained as an earlier version.

These are planning decks, not a report of measured baseline performance. The revised deck is the newer scope reference; subsequent notebook experiments may further refine the class definitions.

## Controlled blending pilot

`../notebooks/03_people_v8_blend_pilot.ipynb` builds on the v7c people notebook. Import it into Kaggle with GPU and Internet enabled, and attach the background ZIP and metadata JSON from the backgrounds notebook.

Defaults: six scenes, one or two people per scene, medium scale only. Each accepted generated person is composited using three methods: person mask, person with a small water context, and the local inpainting patch. The same generation and planned placement are used across methods. The experiment compares compositing, not separate generation models.

Download the output ZIP, `manual_review.csv`, and `generation_manifest.json`. Labels are candidates requiring manual review. Keep all variants of a scene in the same dataset split. Change `VERSION` before a fresh run; automatic resume of partial comparison runs is not supported.

Validation so far: cell syntax checks and a synthetic mask-compositing smoke test. The new notebook has not yet completed a Kaggle GPU run. Background camera geometry and pose diversity still need separate validation and improvements.
