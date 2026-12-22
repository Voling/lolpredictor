import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parent.parent / "deploy"
OLD, NEW = "repo@sha256:old", "repo@sha256:new"
ORDER = ["lp-history", "lp-downloads", "lp-sweep", "lp-api"]
AWS = '''#!{python}
import json, sys
from pathlib import Path

path = Path({state!r})
state, args = json.loads(path.read_text()), sys.argv[1:]
state["calls"].append(args)
path.write_text(json.dumps(state))


def option(name):
    return args[args.index(name) + 1] if name in args else None


def refuse(message):
    print(message, file=sys.stderr)
    sys.exit(254)


if args[0] != "lambda":
    sys.exit(0)
name, found = option("--function-name"), state["functions"].get(option("--function-name"))
if args[1] == "get-function":
    if found is None:
        refuse("An error occurred (ResourceNotFoundException) when calling the GetFunction operation")
    if found.get("denied"):
        refuse("An error occurred (AccessDeniedException) when calling the GetFunction operation")
    print({{"Code.ResolvedImageUri": found["image"], "Concurrency.ReservedConcurrentExecutions": found.get("reserved"), "Configuration.Environment.Variables.HISTORY_QUEUE": found.get("queue")}}[option("--query")])
if args[1] == "update-function-code":
    if found.get("fixed"):
        refuse("An error occurred (AccessDeniedException) when calling the UpdateFunctionCode operation")
    if "--dry-run" not in args:
        found["image"] = option("--image-uri")
        path.write_text(json.dumps(state))
if args[1] == "wait" and found.get("breaks") == found["image"]:
    refuse("Waiter FunctionUpdated failed")
'''

pytestmark = pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")


class _Stack:
    def __init__(self, folder):
        self.folder, self.path = folder, folder / "aws.json"
        self.save({name: {"image": OLD, "queue": "https://queue"} for name in ORDER})
        command = folder / "bin" / "aws"
        command.parent.mkdir()
        command.write_text(AWS.format(python=sys.executable, state=str(self.path)))
        command.chmod(command.stat().st_mode | stat.S_IXUSR)

    def save(self, functions):
        self.path.write_text(json.dumps({"functions": functions, "calls": []}))

    def change(self, name, **values):
        functions = json.loads(self.path.read_text())["functions"]
        self.save({**functions, name: {**functions[name], **values}})

    def images(self):
        return {name: found["image"] for name, found in json.loads(self.path.read_text())["functions"].items()}

    def calls(self, *start):
        return [call for call in json.loads(self.path.read_text())["calls"] if call[: len(start)] == list(start)]

    def run(self, script, *args, **extra):
        env = {**os.environ, "PATH": f"{self.folder / 'bin'}{os.pathsep}{os.environ['PATH']}", "FUNCTIONS_STATE": str(self.folder / "previous"), **extra}
        return subprocess.run(["bash", str(script), *args], capture_output=True, text=True, env=env)

    def functions(self, *args):
        return self.run(DEPLOY / "functions.sh", *args)


@pytest.fixture
def stack(tmp_path):
    return _Stack(tmp_path)


def test_a_deploy_updates_the_consumers_before_the_api(stack):
    # when
    checked, updated = stack.functions("check", *ORDER), stack.functions("update", NEW, *ORDER)

    # then
    assert (checked.returncode, updated.returncode) == (0, 0), checked.stderr + updated.stderr
    changes = [call for call in stack.calls("lambda", "update-function-code")]
    names = [call[call.index("--function-name") + 1] for call in changes]
    assert ["--dry-run" in call for call in changes] == [True] * 4 + [False] * 4 and names == ORDER * 2
    assert set(stack.images().values()) == {NEW}


@pytest.mark.parametrize(
    "name, values, said",
    [
        ("lp-sweep", {"denied": True}, "lp-sweep is missing or this role may not read it"),
        ("lp-api", {"reserved": 0}, "lp-api is paused"),
        ("lp-api", {"queue": None}, "lp-api has no HISTORY_QUEUE"),
    ],
)
def test_the_check_refuses_before_anything_is_touched(stack, name, values, said):
    # given
    stack.change(name, **values)

    # when
    checked = stack.functions("check", *ORDER)

    # then
    assert checked.returncode == 1 and said in checked.stderr
    assert stack.calls("lambda", "update-function-code") == []


def test_one_function_that_may_not_be_updated_leaves_all_of_them_alone(stack):
    # given
    stack.change("lp-sweep", fixed=True)

    # when
    updated = stack.functions("update", NEW, *ORDER)

    # then
    assert updated.returncode == 1 and "lp-sweep would refuse the image" in updated.stderr
    assert set(stack.images().values()) == {OLD}


def test_a_function_that_breaks_on_the_new_image_can_be_put_back_with_the_rest(stack):
    # given
    stack.change("lp-sweep", breaks=NEW)
    stack.functions("check", *ORDER)

    # when
    updated = stack.functions("update", NEW, *ORDER)
    halfway = stack.images()
    restored = stack.functions("restore")

    # then
    assert updated.returncode != 0 and halfway == {"lp-history": NEW, "lp-downloads": NEW, "lp-sweep": NEW, "lp-api": OLD}
    assert restored.returncode == 0 and set(stack.images().values()) == {OLD}


def test_a_stack_that_is_not_there_yet_is_not_paused_but_an_unreadable_one_stops_the_deploy(stack):
    # given
    missing = stack.functions("running", "other-api")
    stack.change("lp-api", denied=True)

    # when
    unreadable = stack.functions("running", "lp-api")

    # then
    assert missing.returncode == 0 and unreadable.returncode == 1


def _publishable(tmp_path, status="served", evaluator=True):
    root = tmp_path / "repo"
    (root / "deploy").mkdir(parents=True)
    (root / "deploy" / "publish_model.sh").write_text((DEPLOY / "publish_model.sh").read_text())
    serve = root / "data" / "runs" / "r1" / "serve"
    for name in ("models/synergy_model.pkl", "processed/player_profiles.parquet", *(["evaluator/standardise.npz"] if evaluator else [])):
        (serve / name).parent.mkdir(parents=True, exist_ok=True)
        (serve / name).write_text("x")
    (serve / "evaluator").mkdir(exist_ok=True)
    (serve.parent / "manifest.json").write_text(json.dumps({"id": "r1", "status": status}, indent=2))
    return root / "deploy" / "publish_model.sh"


@pytest.mark.parametrize("status, evaluator, extra, code", [("served", True, {}, 0), ("served", False, {}, 1), ("served", False, {"WITHOUT_EVALUATOR": "1"}, 0), ("built", True, {}, 1)])
def test_only_a_served_run_with_its_evaluator_is_published(stack, tmp_path, status, evaluator, extra, code):
    # given
    script = _publishable(tmp_path, status, evaluator)

    # when
    done = stack.run(script, "r1", MODEL_BUCKET="models", **extra)

    # then
    assert done.returncode == code, done.stderr
    assert bool(stack.calls("s3")) is (code == 0)
