"""Tiny dispatcher behind the course-format entry scripts (main.py, preprocessing.py, training.py,
evaluation.py). Each sub-command runs one package module exactly as `python -m <module> ...` would."""
from __future__ import annotations

import runpy
import sys


def dispatch(prog: str, description: str, commands: dict[str, tuple[str, str]], argv=None) -> int:
    """commands: name -> (module, one-line help). Unknown or missing command prints usage."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in commands:
        width = max(map(len, commands))
        print(f"usage: python {prog} <command> [options]\n\n{description}\n\ncommands:")
        for name, (module, text) in commands.items():
            print(f"  {name:<{width}}  {text}   ({module})")
        print(f"\nRun 'python {prog} <command> --help' for the options of one command.")
        return 0 if (not argv or argv[0] in ("-h", "--help")) else 2
    module = commands[argv[0]][0]
    sys.argv = [f"{prog} {argv[0]}"] + argv[1:]
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    except SystemExit as e:  # modules end with raise SystemExit(main())
        return int(e.code or 0) if not isinstance(e.code, str) else 1
    return 0
