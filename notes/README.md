# Maintainer notes

User guides, examples and API contracts belong in [docs](../docs/index.md).
This folder contains only current planning, accepted decisions, release evidence
and the tools that maintain them.

- [Planning](planning/README.md): checklist, roadmap, release scope and workbook decisions.
- [Release evidence](benchmarks/README.md): the receipts supporting the current candidate.
- [Release notes](releases/README.md): current status and migration information.
- [Documentation maintenance](documentation/README.md): catalogue inputs and generation commands.
- [Scripts](scripts/): documentation, qualification and focused diagnostic utilities.

Superseded reports, speculative designs, generated scans and abandoned prototypes
are available in [Git history](https://github.com/rollingstorms/groggy/tree/b7ea8771f636517acb3fc8f8915bf16d8985855c/notes),
rather than retained as another archive in the checkout. Historical citations
point to an exact commit. Keep new notes only while they inform a current decision
or workflow; put settled behavior in the documentation and executable tests.
