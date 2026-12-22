import re

from synergy.api.accounts import CHARGED, DUPLICATE, FULL, LocalTable

TOKEN = re.compile(r"\s*(<=|>=|<>|[()=<>,]|[#:]?\w+)")


class MemoryTable(LocalTable):
    def claim(self, pk, sk, owner):
        found = self.items.get((pk, sk))
        if found is not None and found["owner"] != owner:
            return False
        self.items[(pk, sk)] = {"owner": owner}
        return True

    def reserve(self, pk, sk, owner, now, expires):
        found = self.items.get((pk, sk))
        if found is not None and found["owner"] != owner and found.get("expires", now) >= now:
            return False
        self.items[(pk, sk)] = {"owner": owner, "expires": expires}
        return True

    def release(self, pk, sk, owner):
        if self.items.get((pk, sk), {}).get("owner") == owner:
            del self.items[(pk, sk)]

    def latest(self, pk, limit, fields=None):
        rows = self.every(pk)[::-1][:limit]
        return [{name: value for name, value in row.items() if name == "sk" or name in fields} for row in rows] if fields else rows

    def charge(self, pk, counter, request, amount, limit, expires):
        if (pk, request) in self.items:
            return DUPLICATE
        if self.add(pk, counter, amount, limit, expires) is None:
            return FULL
        self.items[(pk, request)] = {"expires": expires}
        return CHARGED


class ConditionFailed(Exception):
    pass


class Cancelled(Exception):
    def __init__(self, codes):
        super().__init__("cancelled")
        self.response = {"CancellationReasons": [{"Code": code} for code in codes]}


class Conflict(Exception):
    pass


def _plain(value):
    (kind, held), = value.items()
    return (kind, float(held) if kind == "N" else frozenset(held) if kind == "SS" else held)


class _Condition:
    def __init__(self, text, item, request, used):
        self.tokens, self.item, self.request, self.used = TOKEN.findall(text), item, request, used
        assert "".join(self.tokens) == re.sub(r"\s", "", text), text

    def _take(self, wanted=None):
        token = self.tokens.pop(0)
        assert wanted in (None, token), (token, wanted)
        return token

    def value(self):
        found, left = self._either(), self.tokens
        assert not left, left
        return found

    def _either(self):
        found = self._both()
        while self.tokens[:1] == ["OR"]:
            self._take()
            found = self._both() or found
        return found

    def _both(self):
        found = self._one()
        while self.tokens[:1] == ["AND"]:
            self._take()
            found = self._one() and found
        return found

    def _one(self):
        token = self._take()
        if token == "(":
            found = self._either()
            self._take(")")
            return found
        if token in ("attribute_exists", "attribute_not_exists"):
            self._take("(")
            there = _name(self._take(), self.request, self.used) in self.item
            self._take(")")
            return there == (token == "attribute_exists")
        left, sign, right = self._operand(token), self._take(), self._operand(self._take())
        if left is None or right is None or left[0] != right[0]:
            return False
        return {"=": left == right, "<": left < right, "<=": left <= right, ">": left > right, ">=": left >= right}[sign]

    def _operand(self, token):
        if token.startswith(":"):
            self.used.add(token)
            return _plain(self.request["ExpressionAttributeValues"][token])
        found = self.item.get(_name(token, self.request, self.used))
        return None if found is None else _plain(found)


def _name(token, request, used):
    if token.startswith("#"):
        used.add(token)
        return request["ExpressionAttributeNames"][token]
    return token


def _updated(item, request, used):
    item = dict(item)
    parts = re.split(r"\b(SET|ADD)\b", request["UpdateExpression"])[1:]
    for action, body in zip(parts[::2], parts[1::2]):
        for change in body.split(","):
            name, token = change.replace("=", " ").split()
            name, value = _name(name, request, used), request["ExpressionAttributeValues"][token]
            used.add(token)
            if action == "ADD" and "N" in value:
                held = float(item.get(name, {"N": "0"})["N"]) + float(value["N"])
                value = {"N": str(int(held) if held.is_integer() else held)}
            elif action == "ADD":
                value = {"SS": sorted({*item.get(name, {"SS": []})["SS"], *value["SS"]})}
            item[name] = value
    return item


class FakeDynamo:
    class exceptions:
        ConditionalCheckFailedException = ConditionFailed
        TransactionCanceledException = Cancelled
        TransactionConflictException = Conflict

    def __init__(self, page=2):
        self.items, self.page = {}, page

    @staticmethod
    def _key(item):
        return item["pk"]["S"], item["sk"]["S"]

    def _checked(self, request, key, change=lambda item, used: item):
        item, used = self.items.get(key, {}), set()
        passed = "ConditionExpression" not in request or _Condition(request["ConditionExpression"], item, request, used).value()
        changed = change(item, used)
        assert used == {*request.get("ExpressionAttributeNames", {}), *request.get("ExpressionAttributeValues", {})}, "an unused name or value is refused by DynamoDB"
        if not passed:
            raise ConditionFailed()
        return changed

    def _put(self, request):
        key = self._key(request["Item"])
        self._checked(request, key)
        return lambda: self.items.__setitem__(key, dict(request["Item"]))

    def _update(self, request):
        key = self._key(request["Key"])
        changed = self._checked(request, key, lambda item, used: _updated({**request["Key"], **item}, request, used))
        return lambda: self.items.__setitem__(key, changed)

    def get_item(self, TableName, Key, ConsistentRead):
        found = self.items.get(self._key(Key))
        return {"Item": dict(found)} if found else {}

    def put_item(self, **request):
        self._put(request)()

    def update_item(self, **request):
        self._update(request)()
        return {"Attributes": dict(self.items[self._key(request["Key"])])}

    def delete_item(self, **request):
        key = self._key(request["Key"])
        self._checked(request, key)
        self.items.pop(key, None)

    def transact_write_items(self, TransactItems):
        writes, codes = [], []
        for item in TransactItems:
            (kind, request), = item.items()
            try:
                writes.append({"Put": self._put, "Update": self._update}[kind](request))
                codes.append("None")
            except ConditionFailed:
                codes.append("ConditionalCheckFailed")
        if set(codes) != {"None"}:
            raise Cancelled(codes)
        for write in writes:
            write()

    def query(self, **request):
        assert request["KeyConditionExpression"] == "pk = :pk"
        pk = request["ExpressionAttributeValues"][":pk"]["S"]
        keys = sorted((key for key in self.items if key[0] == pk), reverse=not request.get("ScanIndexForward", True))
        if "ExclusiveStartKey" in request:
            keys = keys[keys.index(self._key(request["ExclusiveStartKey"])) + 1 :]
        size = request.get("Limit", self.page)
        items = [dict(self.items[key]) for key in keys[:size]]
        if "ProjectionExpression" in request:
            wanted = {_name(token.strip(), request, set()) for token in request["ProjectionExpression"].split(",")}
            items = [{name: value for name, value in item.items() if name in wanted} for item in items]
        more = {"LastEvaluatedKey": {name: self.items[keys[size - 1]][name] for name in ("pk", "sk")}} if len(keys) > size else {}
        return {"Items": items, **more}
