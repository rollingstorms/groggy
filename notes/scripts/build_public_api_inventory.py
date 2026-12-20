"""Generate the single-page API reference without changing notebooks.

Use the in-tree Python environment and PYTHONPATH=python-groggy/python.
--check compares the runtime/source inventory with the checked-in reference.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import difflib
import hashlib
import inspect
import json
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import ModuleType

import groggy as gr


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "docs/appendices/current-public-api-inventory.md"
PYTHON = ROOT / "python-groggy/python/groggy"
FFI = ROOT / "python-groggy/src/ffi"
NOTES = json.loads((ROOT / "notes/documentation/public-api-notes.json").read_text())
OPERATORS = {
    "__call__", "__getitem__", "__setitem__", "__iter__", "__len__", "__contains__",
    "__add__", "__sub__", "__mul__", "__truediv__", "__matmul__", "__pow__",
    "__and__", "__or__", "__xor__", "__invert__", "__neg__", "__enter__", "__exit__",
    "__radd__", "__rsub__", "__rmul__", "__rtruediv__", "__rpow__",
    "__lt__", "__le__", "__eq__", "__ne__", "__gt__", "__ge__",
}
EXCLUDED = {"static", "labextension", "nbextension", "__pycache__"}
EXAMPLES = {"builder_original.py", "examples.py", "test_simple.py", "integration_example.py", "demo.py"}


@dataclass
class Source:
    path: Path
    line: int
    description: str = ""

    def link(self) -> str:
        return f"[source](../../{self.path.relative_to(ROOT).as_posix()}#L{self.line})"


def cell(text: object) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().replace("|", "\\|")


def code(text: str) -> str:
    # Longer fences preserve Python annotations/docstrings containing backticks.
    runs = [len(x) for x in re.findall(r"`+", text)]
    fence = "`" * (max(runs, default=0) + 1)
    return fence + cell(text) + fence


def anchor(name: str) -> str:
    # Python names are case-sensitive (Pipeline and pipeline are distinct).
    return re.sub(r"[^a-zA-Z0-9-]", "-", name)


def short_doc(doc: str) -> str:
    first = re.sub(r"\s+", " ", doc.split("\n\n", 1)[0]).strip()
    return first if len(first) <= 360 else first[:357].rsplit(" ", 1)[0] + "…"


def summary(value: object) -> str:
    # getdoc() can inherit object-method prose for generated methods on some
    # Python versions. Describe the member's own documentation consistently.
    doc = getattr(value, "__doc__", None)
    doc = inspect.cleandoc(doc) if isinstance(doc, str) else ""
    # CPython changed this default slot description without changing its API.
    if doc == "Return bool(key in self).":
        doc = "Return key in self."
    return short_doc(doc) if doc else "No short description supplied; see source."


def signature(value: object) -> str:
    try:
        return str(inspect.signature(value))
    except (ValueError, TypeError):
        text = getattr(value, "__text_signature__", None)
        if text:
            return text.replace("$self", "self").replace("$module, ", "")
        return " [signature unavailable]"


def rust_mask(text: str) -> str:
    """Mask comments and string/character literals while preserving offsets."""
    pattern = r'r(?P<hashes>#+)?".*?"(?P=hashes)|r".*?"|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])\'|//[^\n]*|/\*.*?\*/'
    return re.sub(pattern, lambda m: re.sub(r"[^\n]", " ", m.group()), text, flags=re.S)


def rust_sources():
    classes, methods, functions = {}, {}, {}
    # Root constructors and module functions also live in the extension entrypoint.
    for path in [ROOT / "python-groggy/src/lib.rs", *sorted(FFI.rglob("*.rs"))]:
        text = path.read_text()
        mask = rust_mask(text)
        structs = {}
        for match in re.finditer(r"\b(?:pub\s+)?struct\s+(\w+)", mask):
            prefix = text[max(0, match.start() - 700):match.start()]
            attrs = list(re.finditer(r"#\[pyclass(?:\((.*?)\))?\]", prefix, re.S))
            if not attrs:
                continue
            attr = attrs[-1]
            if "}" in prefix[attr.end():] or ";" in prefix[attr.end():]:
                continue
            named = re.search(r'name\s*=\s*"(\w+)"', attr.group(1) or "")
            name = named.group(1) if named else match.group(1)
            src = Source(path, text.count("\n", 0, match.start()) + 1)
            classes[name] = src
            structs[match.group(1)] = name
        ranges = []
        for match in re.finditer(r"\bimpl\s+(\w+)\s*\{", mask):
            rust_name = match.group(1)
            if rust_name not in structs:
                continue
            start, depth, end = match.end(), 1, match.end()
            while depth and end < len(mask):
                depth += (mask[end] == "{") - (mask[end] == "}")
                end += 1
            ranges.append((start, end, structs[rust_name]))
        for match in re.finditer(r"\bfn\s+(\w+)\s*\(", mask):
            start = text.rfind("\n", 0, match.start()) + 1
            prefix_lines = text[:start].splitlines()
            docs = []
            for line in reversed(prefix_lines):
                stripped = line.strip()
                if stripped.startswith("///"):
                    docs.append(stripped[3:].strip())
                elif stripped.startswith(("#[", "//")):
                    continue
                else:
                    break
            description = short_doc("\n".join(reversed(docs)))
            src = Source(path, text.count("\n", 0, match.start()) + 1, description)
            name = match.group(1)
            owners = [owner for lo, hi, owner in ranges if lo <= match.start() < hi]
            if owners:
                methods[(owners[-1], name)] = src
                renamed = re.search(r'#\[pyo3\(name\s*=\s*"(\w+)"\)\]', "\n".join(prefix_lines[-4:]))
                if renamed:
                    methods[(owners[-1], renamed.group(1))] = src
            else:
                functions.setdefault(name, []).append(src)
                renamed = re.search(r'#\[pyo3\(name\s*=\s*"(\w+)"\)\]', "\n".join(prefix_lines[-4:]))
                if renamed:
                    functions.setdefault(renamed.group(1), []).append(src)
    # Thin bindings often omit descriptions already present on the native type.
    for path in sorted((ROOT / "src").rglob("*.rs")):
        if "tests" in path.parts or path.stem.endswith("_tests"):
            continue
        text = path.read_text()
        mask = rust_mask(text)
        ranges = []
        for match in re.finditer(r"\bimpl\s+(\w+)\s*\{", mask):
            if match.group(1) not in classes:
                continue
            depth, end = 1, match.end()
            while depth and end < len(mask):
                depth += (mask[end] == "{") - (mask[end] == "}")
                end += 1
            ranges.append((match.end(), end, match.group(1)))
        for match in re.finditer(r"(?m)^[ \t]*pub fn (\w+)\s*\(", text):
            owners = [owner for lo, hi, owner in ranges if lo <= match.start() < hi]
            if not owners:
                continue
            binding = methods.get((owners[-1], match.group(1)))
            if not binding or binding.description:
                continue
            docs = []
            for line in reversed(text[:match.start()].splitlines()):
                if line.strip().startswith("///"):
                    docs.append(line.strip()[3:].strip())
                else:
                    break
            binding.description = short_doc("\n".join(reversed(docs)))
    return classes, methods, functions


def python_source(value: object):
    try:
        path = inspect.getsourcefile(value)
        if path and Path(path).resolve().is_relative_to(ROOT):
            return Source(Path(path).resolve(), max(1, inspect.getsourcelines(value)[1]))
    except (TypeError, OSError):
        pass
    return None


def builtin_alias(value: object) -> bool:
    name = getattr(value, "__name__", "")
    return getattr(builtins, name, None) is value


def public_members(cls):
    for name in sorted(dir(cls)):
        if name.startswith("_") and name not in OPERATORS:
            continue
        owner = next((base for base in cls.__mro__ if name in vars(base)), cls)
        if builtin_alias(owner):
            continue
        raw = inspect.getattr_static(cls, name)
        yield name, raw, getattr(cls, name)


def source_for(value, name, owner, sources):
    classes, methods, functions = sources
    return (python_source(value)
            or methods.get((owner, name))
            or classes.get(owner)
            or (functions.get(name) or [None])[0])


def describe(value, src, owner="", member=None):
    notes = NOTES.get(owner, {})
    supplement = notes.get("members", {}).get(member) if member else notes.get("description")
    if supplement:
        return supplement
    description = src.description if src and src.description else summary(value)
    # Retain contradictory/stale docstrings as a review signal, not a support verdict.
    return description


def status(name, description):
    if "experimental" in name.lower():
        return "Experimental entry point"
    if any(x in name for x in ("legacy", "compat", "StatsArray", "enhanced_filter")):
        return "Compatibility surface"
    if any(x in description.lower() for x in ("not yet implemented", "not implemented", "placeholder")):
        return "Present; docstring needs review"
    return "Present at runtime"


def render_python(sources):
    lines, count, module_count = [], 0, 0
    canonical = {}
    exports = list(dict.fromkeys(gr.__all__))
    missing = [name for name in exports if not hasattr(gr, name)]
    if missing:
        raise ValueError(f"Unbound root exports: {missing}")
    lines.extend(["## Python exports", "", "Jump to a class, function, type alias or module:", ""])
    for name in exports:
        lines.append(f"[{code(name)}](#export-{anchor(name)}) ·")
    lines.append("")
    for name in exports:
        value = getattr(gr, name)
        lines.extend([f'<a id="export-{anchor(name)}"></a>', f"### `groggy.{name}`", ""])
        if id(value) in canonical:
            target = canonical[id(value)]
            lines.extend([f"Alias of [{code('groggy.' + target)}](#export-{anchor(target)}).", ""])
            continue
        canonical[id(value)] = name
        if builtin_alias(value):
            lines.extend([f"Python type alias: {code(name + ' = ' + value.__name__)}. "
                          "Uses the standard Python type's operations.", ""])
            continue
        src = source_for(value, name, getattr(value, "__name__", name), sources)
        if isinstance(value, ModuleType):
            lines.extend([f"Module: {code(value.__name__)}. " + (src.link() if src else ""), ""])
            members = []
            for member in sorted(dir(value)):
                item = getattr(value, member)
                if member.startswith("_") or not (inspect.isbuiltin(item) or inspect.isfunction(item)):
                    continue
                if getattr(item, "__module__", None) not in {value.__name__, "builtins", None}:
                    continue
                members.append((member, item))
            if members:
                lines.extend(["| Function and parameters | Description | Source |",
                              "| --- | --- | --- |"])
                for member, item in members:
                    src = source_for(item, member, "", sources)
                    lines.append(f"| {code(member + signature(item))} | {cell(describe(item, src))} | {src.link() if src else '—'} |")
                module_count += len(members)
                lines.append("")
            lines.extend(["Additional module-defined functions and classes are listed in the "
                          "[Python module index](#python-module-definitions).", ""])
            continue
        decl = name + signature(value) if callable(value) else name
        description = describe(value, src, name)
        lines.extend([code(decl), "", f"{cell(description)} " + (src.link() if src else ""), "",
                      f"**Availability:** {status(name, description)}.", ""])
        contracts = NOTES.get(name, {}).get("contracts", [])
        if contracts:
            lines.extend(["**Contracts:** " + " · ".join(
                f"[{item[:-3]}](../api/{item})" for item in contracts
            ), ""])
        if inspect.isclass(value):
            lines.extend(["| Method, parameters or property | Description | Availability | Source |",
                          "| --- | --- | --- | --- |"])
            for member, raw, bound in public_members(value):
                src = source_for(bound, member, value.__name__, sources)
                decl = member + signature(bound) if callable(bound) else member + " [property or data attribute]"
                description = describe(raw, src, name, member)
                lines.append(f"| {code(decl)} | {cell(description)} | {status(name + '.' + member, description)} | {src.link() if src else '—'} |")
                count += 1
            lines.append("")
    return lines, count, module_count


def ast_signature(node):
    if isinstance(node, ast.ClassDef):
        return " [class]"
    text = "(" + ast.unparse(node.args) + ")"
    if node.returns:
        text += " -> " + ast.unparse(node.returns)
    if any(isinstance(d, ast.Name) and d.id == "property" for d in node.decorator_list):
        return " [property]"
    return text


def render_modules():
    lines = ["## Python module definitions", "",
             "Source-defined classes, functions and public class members in the Python package, "
             "including definitions not exported at the root. These files are parsed without "
             "importing optional integrations. Presence in source does not establish runtime "
             "availability. Private modules, example/demo files and frontend asset packages are omitted.", ""]
    count = 0
    for path in sorted(PYTHON.rglob("*.py")):
        rel = path.relative_to(PYTHON)
        if any(p in EXCLUDED or p.startswith("_") and p != "__init__.py" for p in rel.parts) or path.name in EXAMPLES:
            continue
        tree = ast.parse(path.read_text())
        entries = []
        for item in tree.body:
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or item.name.startswith("_"):
                continue
            entries.append((item.name, item))
            if isinstance(item, ast.ClassDef):
                methods = {}
                for member in item.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not member.name.startswith("_") or member.name in OPERATORS):
                        methods.setdefault(member.name, member)
                entries.extend((item.name + "." + name, member) for name, member in methods.items())
        if not entries:
            continue
        parts = rel.with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        module = ".".join(("groggy", *parts))
        lines.extend([f"### `{module}`", "", "| Definition and parameters | Description | Source |",
                      "| --- | --- | --- |"])
        for name, item in entries:
            doc = ast.get_docstring(item) or "No short description supplied; see source."
            owner, _, member = name.partition(".")
            notes = NOTES.get(owner, {})
            desc = (notes.get("members", {}).get(member) if member else notes.get("description")) or short_doc(doc)
            lines.append(f"| {code(name + ast_signature(item))} | {cell(desc)} | {Source(path, item.lineno).link()} |")
        lines.append("")
        count += len(entries)
    return lines, count


def render_rust():
    lines = ["## Rust source declarations", "",
             "This source index complements the Python reference. A Rust declaration does not "
             "imply a Python binding. `pub(crate)`/`pub(super)` entries are explicitly restricted "
             "visibility; even `pub` declarations depend on enclosing modules and feature gates. "
             "This is not a compiler-verified external API or implementation-status claim. "
             "Dedicated test files, test directories and `#[cfg(test)]` modules are omitted. "
             "Signatures continue across source lines and include return types where declared.", ""]
    count = 0
    pattern = re.compile(r"(?m)^[ \t]*(pub(?:\([^)]*\))?)\s+(?:(?:async|unsafe)\s+)?(?:const\s+)?(fn|struct|enum|trait|type|const|static|mod|use)\s+")
    for path in sorted((ROOT / "src").rglob("*.rs")):
        if "tests" in path.relative_to(ROOT / "src").parts or path.stem.endswith("_tests") or path.stem.startswith("test_"):
            continue
        text = path.read_text()
        mask = rust_mask(text)
        tests = []
        for match in re.finditer(r"#\[cfg\(test\)\]\s*(?:pub\s+)?mod\s+\w+\s*\{", mask):
            depth, end = 1, match.end()
            while depth and end < len(mask):
                depth += (mask[end] == "{") - (mask[end] == "}")
                end += 1
            tests.append((match.start(), end))
        rows = []
        for match in pattern.finditer(mask):
            if any(lo <= match.start() < hi for lo, hi in tests):
                continue
            end, depth = match.end(), 0
            while end < len(mask):
                ch = mask[end]
                if depth == 0 and ch in "{;=":
                    break
                depth += (ch in "([") - (ch in ")]")
                end += 1
            # Include a braced use tree in full; its names are the declaration.
            if match.group(2) == "use":
                end = mask.find(";", match.end())
                if end < 0:
                    end = match.end()
            declaration = re.sub(r"\s+", " ", text[match.start():end]).strip()
            lineno = text.count("\n", 0, match.start()) + 1
            previous = text[:match.start()].rstrip().splitlines()
            docs = []
            for line in reversed(previous):
                if line.strip().startswith("///"):
                    docs.append(line.strip()[3:].strip())
                elif line.strip().startswith("#["):
                    continue
                else:
                    break
            desc = short_doc("\n".join(reversed(docs))) or "No short description supplied; see source."
            visibility = "Restricted Rust visibility" if match.group(1) != "pub" else "Rust source declaration"
            rows.append(f"| {code(declaration)} | {cell(desc)} | {visibility} | {Source(path, lineno).link()} |")
        if rows:
            lines.extend([f"### `{path.relative_to(ROOT).as_posix()}`", "",
                          "| Declaration and parameters | Description | Visibility | Source |",
                          "| --- | --- | --- | --- |", *rows, ""])
        count += len(rows)
    return lines, count


def generate(reviewed: str) -> str:
    for owner, notes in NOTES.items():
        value = getattr(gr, owner)
        for member in notes.get("members", {}):
            if not hasattr(value, member):
                raise ValueError(f"Description refers to absent API: {owner}.{member}")
        for contract in notes.get("contracts", []):
            if not (ROOT / "docs/api" / contract).is_file():
                raise ValueError(f"Description links missing contract: {contract}")
    sources = rust_sources()
    python_lines, members, functions = render_python(sources)
    module_lines, definitions = render_modules()
    rust_lines, declarations = render_rust()
    extension = Path(gr._groggy.__file__)
    digest = hashlib.sha256(extension.read_bytes()).hexdigest()
    header = [
        "# Current public API inventory", "",
        f"Updated {reviewed} from the in-tree Groggy **{gr.__version__}** Python extension and repository sources.", "",
        "A single-page reference for searching names and reading parameters, short descriptions "
        "and source definitions. [Browse by topic](../api/index.md) · "
        "[Executable language atlas](../reviews/index.md) · "
        "[Support and restrictions](../api/capability-matrix.md).", "",
        f"**Coverage:** {len(gr.__all__)} root exports; {members} public class members/operators; "
        f"{functions} module functions visible through root module exports; "
        f"{definitions} Python source definitions/members; {declarations} Rust source declarations. "
        "Counts overlap where the same definition is accessible through multiple modules.", "",
        "**Reading the entries:** `self` is the receiver; `/` marks positional-only arguments "
        "and `*` begins keyword-only arguments. Properties/data attributes have no call parentheses. "
        "Signatures come from runtime inspection (including native text signatures), or Python "
        "source for the module index. Missing signatures are marked explicitly. Built-in type "
        "aliases use Python's standard operations; their inherited methods are not repeated.", "",
        "**Availability:** “Present at runtime” means discoverable in this extension, not tested "
        "for every input or certified across execution routes. Source-defined entries and Rust "
        "declarations have separate evidence. Short descriptions use binding source documentation "
        "where located, then runtime docstrings; stale placeholder text is flagged for review "
        "rather than treated as proof of missing implementation. Consult the linked contracts "
        "and capability matrix for implemented, restricted, experimental and deferred behavior. "
        "Maintained descriptions in `notes/documentation/public-api-notes.json` supplement terse "
        "bindings, especially captured views and query indexes.", "",
        "**Contents:** [Python exports](#python-exports) · "
        "[Python module definitions](#python-module-definitions) · "
        "[Rust source declarations](#rust-source-declarations) · [Regeneration](#regeneration)", "",
        f"Extension fingerprint (SHA-256): `{digest}`. This identifies the inspected binary; "
        "it does not certify that its build includes every current source edit.", "",
    ]
    footer = ["## Regeneration", "", "From the repository root, using the existing environment:", "",
              "```sh", "PYTHONPATH=python-groggy/python python-groggy/.venv/bin/python notes/scripts/build_public_api_inventory.py",
              "PYTHONPATH=python-groggy/python python-groggy/.venv/bin/python notes/scripts/build_public_api_inventory.py --check",
              "```", "", "This generator refreshes only this reference. It does not modify or execute notebooks. "
              "`--check` retains the recorded review date and inspected-binary fingerprint, "
              "and fails if the runtime/source inventory has changed. A rebuild on another "
              "platform does not by itself change the API inventory."]
    return "\n".join(line.rstrip() for line in header + python_lines + module_lines + rust_lines + footer).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--date", help="Review date (YYYY-MM-DD); defaults to today's local date")
    args = parser.parse_args()
    reviewed = args.date
    if args.check and not reviewed and OUTPUT.exists():
        match = re.search(r"Updated (\d{4}-\d{2}-\d{2})", OUTPUT.read_text())
        reviewed = match.group(1) if match else None
    reviewed = reviewed or date.today().isoformat()
    date.fromisoformat(reviewed)
    result = generate(reviewed)
    if args.check:
        # The fingerprint identifies the binary used for the recorded review,
        # not every equivalent rebuild used to check this API inventory.
        if OUTPUT.exists():
            fingerprint = re.search(
                r"^Extension fingerprint \(SHA-256\): `([0-9a-f]{64})`",
                OUTPUT.read_text(), re.M,
            )
            if fingerprint:
                result = re.sub(
                    r"(?m)^(Extension fingerprint \(SHA-256\): `)[0-9a-f]{64}`",
                    lambda match: match.group(1) + fingerprint.group(1) + "`",
                    result, count=1,
                )
        if not OUTPUT.exists() or OUTPUT.read_text() != result:
            if OUTPUT.exists():
                print("".join(difflib.unified_diff(
                    OUTPUT.read_text().splitlines(keepends=True),
                    result.splitlines(keepends=True),
                    fromfile="recorded inventory", tofile="generated inventory",
                )), file=sys.stderr)
            raise SystemExit("Public API inventory is stale; rerun its generator")
        print("Public API inventory matches the runtime and repository sources")
    else:
        OUTPUT.write_text(result)
        print(f"Updated {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
