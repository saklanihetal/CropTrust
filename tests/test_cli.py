import subprocess
import sys
from pathlib import Path

from croptrust.cli import dispatch

ROOT = Path(__file__).resolve().parents[1]


def test_dispatch_help_and_unknown(capsys):
    cmds = {"x": ("ct_dummy_mod", "run a dummy module")}
    assert dispatch("t.py", "demo", cmds, []) == 0
    assert dispatch("t.py", "demo", cmds, ["nope"]) == 2
    assert "run a dummy module" in capsys.readouterr().out


def test_dispatch_runs_module(tmp_path, monkeypatch):
    (tmp_path / "ct_dummy_mod.py").write_text(
        "import sys, pathlib\n"
        "if __name__ == '__main__':\n"
        "    pathlib.Path(sys.argv[1]).write_text(' '.join(sys.argv[2:]))\n"
        "    raise SystemExit(0)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    out = tmp_path / "out.txt"
    assert dispatch("t.py", "demo", {"run": ("ct_dummy_mod", "")}, ["run", str(out), "--seed", "42"]) == 0
    assert out.read_text() == "--seed 42"


def test_entry_scripts_list_commands():
    for script, word in (("preprocessing.py", "split"), ("training.py", "extract"),
                         ("evaluation.py", "certify")):
        out = subprocess.run([sys.executable, str(ROOT / script)], capture_output=True, text=True)
        assert out.returncode == 0 and word in out.stdout
