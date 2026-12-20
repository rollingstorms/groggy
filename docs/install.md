# Installation

## Release status

These docs describe Groggy 0.6.0. Check [release status](releases/status.md)
before choosing an install path:

| What you want | Install path |
| --- | --- |
| Latest package already on PyPI | `python -m pip install groggy`; verify the version before following the examples here. |
| The published 0.6.0 release, once available | `python -m pip install "groggy==0.6.0"`. |
| An unpublished candidate | Build the reviewed checkout as shown below. A bare `pip install groggy` cannot install it. |

If you have code written for 0.5.2, see the [upgrade guide](releases/upgrade-0.6.0.md)
before switching environments.

## Qualified interpreters and wheel targets

The 0.6.0 package declares **CPython >=3.8,<3.13**. Its release workflow qualifies:

| Platform | Architecture | CPython versions |
| --- | --- | --- |
| Linux | x86_64 | 3.8–3.12 |
| Windows | x86_64 | 3.8–3.12 |
| macOS | Intel x86_64 | 3.8–3.12 |
| macOS | Apple Silicon arm64 | 3.9–3.12 |

There is no native CPython 3.8 macOS arm64 wheel target. Linux arm64, PyPy and
Python 3.13+ are outside this release's qualified matrix. A source build on another
platform is not evidence that the platform is supported. See the
[artifact qualification contract](api/release-qualification.md).

## Build the candidate from source

Use a virtual environment with a qualified interpreter. Release qualification uses
**Rust 1.96.1** and **Maturin 1.9.0**; this is the tested toolchain, not a claim that
all other compiler/backend versions are incompatible.

Clone the repository and switch to the reviewed branch, tag or commit before
building. In the shell commands below, set `GROGGY_REF` to that Git ref first.

```sh
git clone https://github.com/rollingstorms/groggy.git
cd groggy
git switch --detach "$GROGGY_REF"
python -m venv .venv
source .venv/bin/activate
python -m pip install maturin==1.9.0
maturin develop --release
```

On Windows activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.
On a fresh clone, use a name such as `origin/BRANCH_NAME` for a remote branch,
or the reviewed commit SHA. Do not assume `main` contains an unpublished
candidate. Rust and the platform linker must be available.

Both the root and `python-groggy/` packaging entry points build `groggy._groggy`.
Run local workflows against the in-tree build. Rebuild with `maturin develop
--release` after Rust/FFI changes; a wheel reinstall is unnecessary.

## Verify the loaded build

```python
import groggy as gr

graph = gr.Graph()
node = graph.add_node(score=1.0)
frozen = graph.read_view()
graph.set_node_attr(node, "score", 2.0)
assert frozen.node_attr(node, "score") == 1.0
assert graph.read_view().node_attr(node, "score") == 2.0
print("Loaded Groggy", gr.__version__)
```

The reported version comes from the loaded extension. Check the interpreter and
rebuild if it is importing a different checkout or an older installed extension.

## Optional dependencies

Native graph and matrix operations do not require the packages used for Python
interchange. Install optional libraries for the helpers you use, for example
NumPy conversions, pandas tables, NetworkX export or matplotlib plots:

```sh
python -m pip install numpy pandas networkx matplotlib
```

There is no `groggy[all]` extra. Available extras are declared in the selected
packaging entry point; do not assume an optional integration is installed or
certified merely because another package is present.

For documentation from a source checkout, use the maintained site requirements:

```sh
python -m pip install -r docs/requirements.txt
PYTHONPATH=python-groggy/python mkdocs build --strict
```

The 0.6.0 `docs` extra supplies these same MkDocs dependencies. It does not install
a legacy Sphinx site. See [documentation maintenance](contributing/documentation.md).

## Troubleshooting

- **No matching wheel:** check the interpreter and architecture against the table.
  On a qualified target you can build from source with the tested toolchain.
- **Missing `_groggy` extension:** activate the intended environment and run
  `maturin develop --release` from the checkout.
- **Unexpected API or version:** inspect `groggy.__file__` and `groggy.__version__`;
  the latest published package and the unpublished candidate can differ.
- **Performance:** use an optimized build and the maintained
  [benchmark fixtures](benchmarks/index.md); there is no universal debug/release
  speed ratio or per-call latency guarantee.

Next: [quickstart](quickstart.md), [language atlas](reviews/index.md), and
[capabilities and restrictions](api/capability-matrix.md).
