import logging
import os
import time
from datetime import datetime, timezone

import boto3

COUNTED = {"PreSignUp_SignUp", "PreSignUp_ExternalProvider"}
CONFIRMED = "PostConfirmation_ConfirmSignUp"
ROOM = "attribute_not_exists(used) OR used < :limit"
TOTAL_EXPIRES = 4102444800
log = logging.getLogger("signup_gate")
_table = {}


def table():
    if "client" not in _table:
        _table["client"] = boto3.client("dynamodb")
    return _table["client"]


def admit(client, name: str, day: str, daily: int, total: int, expires: int) -> str | None:
    for sk, change, values, limit, message in (
        ("total", "SET expires = :expires", {":expires": TOTAL_EXPIRES}, total, "Sign ups are closed for now."),
        (f"day#{day}", "ADD used :one SET expires = :expires", {":one": 1, ":expires": expires}, daily, "Sign ups are full for today. Try again tomorrow."),
    ):
        try:
            client.update_item(
                TableName=name,
                Key={"pk": {"S": "signups"}, "sk": {"S": sk}},
                UpdateExpression=change,
                ConditionExpression=ROOM,
                ExpressionAttributeValues={key: {"N": str(value)} for key, value in {**values, ":limit": limit}.items()},
            )
        except client.exceptions.ConditionalCheckFailedException:
            return message
    return None


def confirm(client, name: str) -> None:
    client.update_item(
        TableName=name,
        Key={"pk": {"S": "signups"}, "sk": {"S": "total"}},
        UpdateExpression="ADD used :one SET expires = :expires",
        ExpressionAttributeValues={":one": {"N": "1"}, ":expires": {"N": str(TOTAL_EXPIRES)}},
    )


def handler(event, context):
    if event.get("triggerSource") == CONFIRMED:
        try:
            confirm(table(), os.environ["ACCOUNTS_TABLE"])
        except Exception:
            log.exception("could not count a confirmed sign up")
        return event
    if event.get("triggerSource") not in COUNTED:
        return event
    now = time.time()
    refused = admit(
        table(),
        os.environ["ACCOUNTS_TABLE"],
        datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d"),
        int(os.environ["DAILY_SIGNUPS"]),
        int(os.environ["TOTAL_SIGNUPS"]),
        int(now) + 3 * 86400,
    )
    if refused:
        raise Exception(refused)
    return event
