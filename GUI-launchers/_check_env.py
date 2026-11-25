"""Checks that every package mcgillthz needs can be imported.

Used by install_thz_env.command / install_thz_env.bat. Exits with code 0 if
everything is importable and 1 otherwise, printing the missing packages.
Keep this list in sync with environment.yml.
"""
import importlib
import sys

# (import name, package name in environment.yml)
REQUIRED = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("tqdm", "tqdm"),
    ("pywt", "PyWavelets"),
    ("tkinter", "tk"),
    ("streamlit", "streamlit"),
    ("plotly", "plotly"),
    ("kaleido", "kaleido"),
    ("fpdf", "fpdf2"),
    ("jupyterlab", "jupyterlab"),
    ("ipykernel", "ipykernel"),
    ("ipywidgets", "ipywidgets"),
    ("ipympl", "ipympl"),
]

missing = []
for module, package in REQUIRED:
    try:
        importlib.import_module(module)
    except Exception as exc:  # ImportError, or a broken install raising something else
        missing.append((package, f"{type(exc).__name__}: {exc}"))

if missing:
    print("Missing or broken packages in this environment:")
    for package, reason in missing:
        print(f"  - {package}  ({reason})")
    sys.exit(1)

print(f"All {len(REQUIRED)} required packages are installed (Python {sys.version.split()[0]}).")
