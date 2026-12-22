import importlib.util
import re
from pathlib import Path

import pytest

HANDLER = Path(__file__).resolve().parent.parent / "deploy" / "signup_gate" / "handler.py"
spec = importlib.util.spec_from_file_location("signup_gate", HANDLER)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class _Refused(Exception):
    pass


class _Counters:
    class exceptions:
        ConditionalCheckFailedException = _Refused

    def __init__(self):
        self.used = {}

    def update_item(self, TableName, Key, UpdateExpression, ExpressionAttributeValues, ConditionExpression=None):
        key = Key["sk"]["S"]
        values = {name: int(value["N"]) for name, value in ExpressionAttributeValues.items()}
        named = set(re.findall(r":\w+", f"{UpdateExpression} {ConditionExpression or ''}"))
        assert named == set(values)
        if ConditionExpression and not self._holds(ConditionExpression, self.used.get(key), values):
            raise _Refused()
        added = re.search(r"ADD used (:\w+)", UpdateExpression)
        if added:
            self.used[key] = self.used.get(key, 0) + values[added.group(1)]

    @staticmethod
    def _holds(expression, used, values):
        checks = []
        for part in expression.split(" OR "):
            if part == "attribute_not_exists(used)":
                checks.append(used is None)
                continue
            compared = re.fullmatch(r"used (<|<=|>|>=) (:\w+)", part)
            limit = values[compared.group(2)]
            checks.append(used is not None and {"<": used < limit, "<=": used <= limit, ">": used > limit, ">=": used >= limit}[compared.group(1)])
        return any(checks)


def test_sign_ups_stop_at_the_daily_cap_and_reopen_the_next_day():
    # given
    counters = _Counters()

    # when
    today = [gate.admit(counters, "accounts", "2026-09-28", 3, 100, 0) for _ in range(4)]
    tomorrow = gate.admit(counters, "accounts", "2026-09-29", 3, 100, 0)

    # then
    assert today == [None, None, None, "Sign ups are full for today. Try again tomorrow."]
    assert tomorrow is None


def test_sign_ups_stop_for_good_once_the_total_is_confirmed():
    # given
    counters = _Counters()

    # when
    found = []
    for day in (1, 2, 3):
        found.append(gate.admit(counters, "accounts", f"2026-09-{day:02d}", 10, 2, 0))
        gate.confirm(counters, "accounts")

    # then
    assert found == [None, None, "Sign ups are closed for now."]


def test_sign_ups_nobody_confirmed_do_not_use_up_the_total():
    # given
    counters = _Counters()

    # when
    found = [gate.admit(counters, "accounts", f"2026-09-{day:02d}", 1, 2, 0) for day in range(1, 6)]

    # then
    assert found == [None] * 5 and "total" not in counters.used


def test_a_confirmed_account_counts_once_and_a_failed_count_does_not_stop_the_user(monkeypatch):
    # given
    counters = _Counters()
    monkeypatch.setattr(gate, "table", lambda: counters)
    monkeypatch.setenv("ACCOUNTS_TABLE", "accounts")
    confirmed, reset = {"triggerSource": "PostConfirmation_ConfirmSignUp"}, {"triggerSource": "PostConfirmation_ConfirmForgotPassword"}

    # when
    found = [gate.handler(confirmed, None), gate.handler(reset, None)]
    used = dict(counters.used)
    monkeypatch.setattr(counters, "update_item", lambda **_: 1 / 0)
    after = gate.handler(confirmed, None)

    # then
    assert found == [confirmed, reset] and used == {"total": 1}
    assert after == confirmed


def test_only_self_sign_ups_are_counted_and_a_full_day_refuses_them(monkeypatch):
    # given
    counters = _Counters()
    monkeypatch.setattr(gate, "table", lambda: counters)
    monkeypatch.setenv("ACCOUNTS_TABLE", "accounts")
    monkeypatch.setenv("DAILY_SIGNUPS", "1")
    monkeypatch.setenv("TOTAL_SIGNUPS", "100")

    # when
    admin = gate.handler({"triggerSource": "PreSignUp_AdminCreateUser"}, None)
    first = gate.handler({"triggerSource": "PreSignUp_SignUp"}, None)
    with pytest.raises(Exception) as refused:
        gate.handler({"triggerSource": "PreSignUp_SignUp"}, None)

    # then
    assert admin == {"triggerSource": "PreSignUp_AdminCreateUser"} and first["triggerSource"] == "PreSignUp_SignUp"
    assert "full for today" in str(refused.value)
