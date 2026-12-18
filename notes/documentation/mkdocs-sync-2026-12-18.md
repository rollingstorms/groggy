# MkDocs synchronization — 18 December 2026

The website now renders the canonical release, roadmap and benchmark documents
rather than maintaining separate status summaries. Existing Markdown API contracts
remain the source for their site pages.

| Site page | Canonical source |
| --- | --- |
| `docs/releases/status.md` | `RELEASE_STATUS.md` |
| `docs/releases/0.6.0.md` | `RELEASE_NOTES_0.6.0.md` |
| `docs/releases/scope.md` | `notes/planning/release-split-2026-12-15.md` |
| `docs/roadmap/checklist.md` | `notes/planning/graph-engine-flat-checklist.md` |
| `docs/benchmarks/index.md` | `benches/README.md` |

The source-pointer pages remain readable in the repository. MkDocs replaces their
body with canonical content at each build. The hook watches the canonical files
for live-preview rebuilds, refreshes its Git revision per build, keeps site links
internal, and links source code/planning records/result files to that revision.
Code examples remain unchanged. Missing canonical link targets fail validation.
No status counts or benchmark results are copied into the homepage or main README.

The catalogue had omitted 24 newer API contracts. They are assigned to their
existing topics and included in navigation: **229 contracts across 13 topics**,
with **294 unique navigation destinations**. Site builds check that all contracts
are catalogued exactly once and reachable from navigation.

The existing standalone flat-reference work is integrated with its curated
annotations, generator and site links. Its generated output is refreshed against
the current in-tree runtime/source, removing two stale traversal-source links.
Historical notebook generation stays separate from this reference. The notebook
file itself is preserved byte-for-byte from the initial working state.

Validation:

- `build_documentation_reference.py --check`: catalogue and generated navigation current.
- `build_public_api_inventory.py --check`: current runtime/source reference matches.
- `mkdocs_mirrors.py --check`: five live mirrors and 229 contracts verified.
- `test_mkdocs_mirrors.py -v`: seven canonical-rendering/link/code-boundary cases pass.
- `mkdocs build --strict`: passes with MkDocs 1.6.1, without warnings; rendered
  mirror pages contain canonical-source links and correctly rebased destinations.
- `build_capability_matrix.py --check --verify-runtime`: 50 families, 105 exports,
  268 checklist rows and the existing qualified production fingerprint still match.
- New hook/test formatting passes. Historical generator source compiles without
  executing it or changing the notebook.

Site tools were installed only in an isolated temporary documentation environment
from `docs/requirements.txt`, using the interpreter matching the existing in-tree
extension. Groggy was not reinstalled and native source was not changed. Existing
legacy pages outside the navigation remain informational build notices, not new
API omissions. GitHub Pages has not been deployed by this work; the next normal
site build/deployment uses these changes.

## Follow-up — complete documentation coverage

The five mirrors above concern documents whose canonical sources live **outside**
`docs/`. The entire `docs/` tree is the website's source: the API reference, guides,
concepts, tutorials, appendices and historical reports all render directly from
those same files. There is no separate website version to synchronize.

The five remaining Markdown pages that were built but absent from navigation now
have explicit menu entries: native builder validation, immutable read views,
builder quickstart, tutorial overview and the historical implementation report.
All **299 Markdown pages**, including **229 API contracts**, are in navigation
exactly once. Both notebook files remain available as linked downloads. Builds
now reject any new Markdown page omitted from navigation, including non-API
pages, as well as missing or duplicate navigation targets.

The mirror/navigation regression suite has nine cases. Full strict builds and
rendered-page/asset checks validate complete coverage; this verifies publication
and discovery of documentation, not execution of every historical code example.
