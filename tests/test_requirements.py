import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _pins(path):
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line or line.startswith("-"):
            continue
        name, _, version = line.partition("==")
        found[re.sub(r"\[.*\]", "", name).strip().lower()] = version.split("+")[0]
    return found


def test_every_requirement_is_pinned_and_the_files_agree_on_the_version():
    # given
    files = {path.name: _pins(path) for path in ROOT.glob("requirements*.txt")}

    # when
    versions = {}
    for name, pins in files.items():
        for package, version in pins.items():
            versions.setdefault(package, {}).setdefault(version, []).append(name)

    # then
    assert {"requirements.txt", "requirements-serve.txt", "requirements-evaluate.txt", "requirements-torch.txt"} <= set(files)
    assert not [package for package, held in versions.items() if "" in held]
    assert not {package: held for package, held in versions.items() if len(held) > 1}


def test_the_tests_install_what_the_api_ships():
    # when
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").split()

    # then
    assert lines[:2] == ["-r", "requirements-serve.txt"]
