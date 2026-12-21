
import ast
import sys
from pathlib import Path
from importlib.util import find_spec
from importlib.metadata import packages_distributions

ROOT = Path(__file__).resolve().parent.parent
stdlib = sys.stdlib_module_names
distributions = packages_distributions()

local_modules = set()

for file in ROOT.rglob("*.py"):
    if ".venv" in file.parts:
        continue
    local_modules.add(file.stem)

for folder in ROOT.rglob("*"):
    if folder.is_dir() and ".venv" not in folder.parts:
        local_modules.add(folder.name)

imports = set()

for file in ROOT.rglob("*.py"):
    if ".venv" in file.parts:
        continue

    try:
        tree = ast.parse(file.read_text(encoding="utf-8"))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name.split(".")[0] for a in node.names)

            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    imports.add(node.module.split(".")[0])

    except Exception:
        continue

print("\nEXTERNAL DEPENDENCY AUDIT\n")

for name in sorted(imports - stdlib - local_modules):
    try:
        installed = find_spec(name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        installed = False

    packages = distributions.get(name, [])

    print(
        f"{'INSTALLED' if installed else 'MISSING':10} "
        f"{name:25} "
        f"{', '.join(packages)}"
    )
