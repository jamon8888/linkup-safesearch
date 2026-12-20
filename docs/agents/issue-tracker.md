# Issue tracker: local Markdown

This repository has no configured Git remote. Specs and implementation tickets live in `.scratch/` until a tracker is chosen.

- One effort per `.scratch/<feature-slug>/`.
- Put the spec at `.scratch/<feature-slug>/spec.md`.
- Put one implementation ticket per `.scratch/<feature-slug>/issues/<NN>-<slug>.md`, numbered from `01` in dependency order. Record blockers in a `Blocked by:` line.
- Put `Status:` near the top of each issue. Use the role strings in `docs/agents/triage-labels.md` for triage. Append discussion under `## Comments`.
- When a skill says “publish to the issue tracker,” write the corresponding file here. When it says “fetch a ticket,” read the path or ticket number supplied by the user.

For `wayfinder`, use `.scratch/<effort>/map.md` as the decision map and one file per child ticket in `issues/`. Child tickets have a `Type:` (`research`, `prototype`, `grilling`, or `task`), `Status:` (`open`, `claimed`, or `resolved`), and `Blocked by:` line. Claim an unblocked ticket before working; resolve it with an `## Answer` and a short pointer in the map's `## Decisions so far` section.
