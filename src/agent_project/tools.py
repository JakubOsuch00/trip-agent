import json
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
# files written by the agent: added expenses and the mock outbox
STATE_DIR = DATA_DIR.parent / "state"
NBP_URL = "https://api.nbp.pl/api/exchangerates/rates/a"


class StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ListTripsArgs(StrictArgs):
    pass


class GetTripArgs(StrictArgs):
    trip_id: str = Field(pattern=r"^T\d{2}$", description="Trip id, e.g. 'T01'.")


class GetExchangeRateArgs(StrictArgs):
    currency: str = Field(
        pattern=r"^[A-Z]{3}$", description="Currency code, e.g. 'EUR'."
    )
    date: str = Field(description="Date of the expense, YYYY-MM-DD.")

    @field_validator("date")
    @classmethod
    def check_date(cls, value: str) -> str:
        date.fromisoformat(value)
        return value


class GetSettlementArgs(StrictArgs):
    trip_id: str = Field(pattern=r"^T\d{2}$", description="Trip id, e.g. 'T01'.")


class AddExpenseArgs(StrictArgs):
    trip_id: str = Field(pattern=r"^T\d{2}$", description="Trip id, e.g. 'T01'.")
    date: str = Field(description="Date of the expense, YYYY-MM-DD.")
    payer: str = Field(min_length=1, max_length=50, description="Who paid.")
    amount: float = Field(gt=0, le=1000000, description="Amount in the currency.")
    currency: str = Field(
        pattern=r"^[A-Z]{3}$", description="Currency code, e.g. 'CZK'."
    )
    description: str = Field(min_length=1, max_length=100)
    split_between: list[str] = Field(
        min_length=1, description="Participants who share this cost."
    )

    @field_validator("date")
    @classmethod
    def check_date(cls, value: str) -> str:
        date.fromisoformat(value)
        return value


class SendSettlementArgs(StrictArgs):
    trip_id: str = Field(pattern=r"^T\d{2}$", description="Trip id, e.g. 'T01'.")


class FinalAnswerArgs(StrictArgs):
    trip_id: str = Field(pattern=r"^T\d{2}$", description="Trip id, e.g. 'T01'.")
    status: Literal["settled", "cannot_settle"]
    summary: str = Field(
        min_length=1,
        max_length=2000,
        description="Short answer for the user. Do not calculate amounts, "
        "the application adds the settlement.",
    )


def load_state(name: str) -> list[dict[str, Any]]:
    path = STATE_DIR / name
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def write_state(name: str, items: list[dict[str, Any]]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(items, indent=2, ensure_ascii=False)
    (STATE_DIR / name).write_text(text, encoding="utf-8")


def load_trips() -> list[dict[str, Any]]:
    trips = json.loads((DATA_DIR / "trips.json").read_text(encoding="utf-8"))
    added = load_state("added_expenses.json")
    for trip in trips:
        trip["expenses"] += [e for e in added if e["trip_id"] == trip["id"]]
    return trips


def find_trip(trip_id: str) -> dict[str, Any] | None:
    for trip in load_trips():
        if trip["id"] == trip_id:
            return trip
    return None


def fetch_json(url: str) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def rate_url(currency: str, day: date) -> str:
    # NBP has no rates on weekends and holidays, so ask for the last 7 days
    start = day - timedelta(days=7)
    return f"{NBP_URL}/{currency.lower()}/{start}/{day}/?format=json"


def find_rate(currency: str, day: str) -> dict[str, Any]:
    if currency == "PLN":
        return {"ok": True, "currency": "PLN", "date": day, "rate": 1.0}
    if date.fromisoformat(day) > date.today():
        return {"ok": False, "error": "date_in_future", "date": day}
    try:
        data = fetch_json(rate_url(currency, date.fromisoformat(day)))
    except (urllib.error.URLError, TimeoutError) as exc:
        return {"ok": False, "error": "nbp_unavailable", "message": str(exc)}
    if data is None:
        return {
            "ok": False,
            "error": "rate_not_found",
            "currency": currency,
            "date": day,
            "message": f"NBP table A has no {currency} rate for {day}.",
        }
    last = data["rates"][-1]
    return {
        "ok": True,
        "currency": currency,
        "date": day,
        "rate": last["mid"],
        "rate_date": last["effectiveDate"],
        "table_no": last["no"],
    }


def to_grosze(amount: float, rate: float) -> int:
    value = Decimal(str(amount)) * Decimal(str(rate)) * 100
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def make_transfers(balances: dict[str, int]) -> list[dict[str, Any]]:
    debtors = [[name, -b] for name, b in balances.items() if b < 0]
    creditors = [[name, b] for name, b in balances.items() if b > 0]
    transfers = []
    for debtor in debtors:
        for creditor in creditors:
            amount = min(debtor[1], creditor[1])
            if amount > 0:
                transfers.append(
                    {"from": debtor[0], "to": creditor[0], "amount_pln": amount / 100}
                )
                debtor[1] -= amount
                creditor[1] -= amount
    return transfers


def settle_trip(trip: dict[str, Any]) -> dict[str, Any]:
    rates = {}
    for expense in trip["expenses"]:
        key = (expense["currency"], expense["date"])
        if key not in rates:
            rates[key] = find_rate(expense["currency"], expense["date"])
            if not rates[key]["ok"]:
                return {**rates[key], "trip_id": trip["id"]}

    paid = dict.fromkeys(trip["participants"], 0)
    share = dict.fromkeys(trip["participants"], 0)
    lines = []
    for expense in trip["expenses"]:
        rate = rates[(expense["currency"], expense["date"])]
        grosze = to_grosze(expense["amount"], rate["rate"])
        paid[expense["payer"]] += grosze
        # split equally, the first people on the list get the leftover grosze
        people = expense["split_between"]
        for i, name in enumerate(people):
            share[name] += grosze // len(people) + (i < grosze % len(people))
        lines.append(
            {
                "expense_id": expense["id"],
                "amount": expense["amount"],
                "currency": expense["currency"],
                "rate": rate["rate"],
                "rate_date": rate.get("rate_date", expense["date"]),
                "amount_pln": grosze / 100,
            }
        )

    balances = {name: paid[name] - share[name] for name in trip["participants"]}
    people = {
        name: {
            "paid_pln": paid[name] / 100,
            "share_pln": share[name] / 100,
            "balance_pln": balances[name] / 100,
        }
        for name in trip["participants"]
    }
    return {
        "ok": True,
        "trip_id": trip["id"],
        "total_pln": sum(paid.values()) / 100,
        "expenses": lines,
        "people": people,
        "transfers": make_transfers(balances),
    }


def list_trips(args: ListTripsArgs) -> dict[str, Any]:
    trips = []
    for trip in load_trips():
        trips.append(
            {
                "id": trip["id"],
                "name": trip["name"],
                "start_date": trip["start_date"],
                "end_date": trip["end_date"],
                "participants": trip["participants"],
            }
        )
    return {"ok": True, "trips": trips}


def get_trip(args: GetTripArgs) -> dict[str, Any]:
    trip = find_trip(args.trip_id)
    if trip is None:
        return {"ok": False, "error": "not_found", "trip_id": args.trip_id}
    return {"ok": True, "trip": trip}


def get_exchange_rate(args: GetExchangeRateArgs) -> dict[str, Any]:
    return find_rate(args.currency, args.date)


def get_settlement(args: GetSettlementArgs) -> dict[str, Any]:
    trip = find_trip(args.trip_id)
    if trip is None:
        return {"ok": False, "error": "not_found", "trip_id": args.trip_id}
    return settle_trip(trip)


def add_expense(args: AddExpenseArgs) -> dict[str, Any]:
    trip = find_trip(args.trip_id)
    if trip is None:
        return {"ok": False, "error": "not_found", "trip_id": args.trip_id}
    unknown = [
        name
        for name in [args.payer, *args.split_between]
        if name not in trip["participants"]
    ]
    if unknown:
        return {
            "ok": False,
            "error": "unknown_person",
            "names": unknown,
            "participants": trip["participants"],
        }
    if not trip["start_date"] <= args.date <= trip["end_date"]:
        return {
            "ok": False,
            "error": "date_outside_trip",
            "start_date": trip["start_date"],
            "end_date": trip["end_date"],
        }
    for expense in trip["expenses"]:
        same = (
            expense["date"] == args.date
            and expense["payer"] == args.payer
            and expense["amount"] == args.amount
            and expense["currency"] == args.currency
        )
        if same:
            return {"ok": False, "error": "already_exists", "expense": expense}

    expense = {
        "trip_id": args.trip_id,
        "id": f"E{len(trip['expenses']) + 1:02d}",
        "date": args.date,
        "payer": args.payer,
        "amount": args.amount,
        "currency": args.currency,
        "description": args.description,
        "split_between": args.split_between,
    }
    added = load_state("added_expenses.json")
    write_state("added_expenses.json", added + [expense])
    # read the trip again to check that the expense was really saved
    saved = find_trip(args.trip_id)
    if expense not in saved["expenses"]:
        return {"ok": False, "error": "write_failed"}
    return {"ok": True, "added": expense}


def send_settlement(
    args: SendSettlementArgs, confirmed: bool = False
) -> dict[str, Any]:
    # mock: nothing is sent, the messages are written to state/outbox.json
    trip = find_trip(args.trip_id)
    if trip is None:
        return {"ok": False, "error": "not_found", "trip_id": args.trip_id}
    settlement = settle_trip(trip)
    if not settlement["ok"]:
        return settlement
    messages = [
        {
            "to": t["from"],
            "text": f"Please send {t['amount_pln']:.2f} PLN to {t['to']} "
            f"for {trip['name']}.",
        }
        for t in settlement["transfers"]
    ]
    outbox = load_state("outbox.json")
    for sent in outbox:
        if sent["trip_id"] == args.trip_id and sent["messages"] == messages:
            return {"ok": False, "error": "already_sent", "sent_at": sent["sent_at"]}
    if not confirmed:
        return {
            "ok": False,
            "error": "confirmation_required",
            "messages": messages,
            "message": "The user must confirm before anything is sent.",
        }

    outbox.append(
        {
            "trip_id": args.trip_id,
            "messages": messages,
            "sent_at": f"{datetime.now():%Y-%m-%d %H:%M}",
        }
    )
    write_state("outbox.json", outbox)
    return {"ok": True, "sent": len(messages), "messages": messages}


ToolFunc = Callable[[Any], dict[str, Any]]
ConfirmFunc = Callable[[str, dict[str, Any]], bool]

TOOLS: dict[str, tuple[type[StrictArgs], ToolFunc, str]] = {
    "list_trips": (
        ListTripsArgs,
        list_trips,
        "List all trips with ids, dates and participants.",
    ),
    "get_trip": (
        GetTripArgs,
        get_trip,
        "Read one trip with all expenses: payer, amount, currency, date and "
        "who shares the cost.",
    ),
    "get_exchange_rate": (
        GetExchangeRateArgs,
        get_exchange_rate,
        "Get the NBP average rate (table A) for a currency on a date. On "
        "weekends and holidays it returns the last rate published before that "
        "date. Returns rate_not_found if NBP table A has no rate.",
    ),
    "get_settlement": (
        GetSettlementArgs,
        get_settlement,
        "Convert all expenses of a trip to PLN with NBP rates and compute who "
        "owes whom. Returns rate_not_found if a currency cannot be converted.",
    ),
    "add_expense": (
        AddExpenseArgs,
        add_expense,
        "Add a missing expense to a trip. Returns already_exists if the same "
        "expense (date, payer, amount, currency) is already there.",
    ),
    "send_settlement": (
        SendSettlementArgs,
        send_settlement,
        "Send each person a message with how much to pay and to whom. Needs "
        "the user's confirmation, which the application asks for. Returns "
        "confirmation_required, user_declined or already_sent.",
    ),
}

# tools that only run after the user confirms in the application
NEEDS_CONFIRMATION = {"send_settlement"}
# after these tools the data changes, so earlier results are out of date
WRITE_TOOLS = {"add_expense"}

FINAL_ANSWER_DESCRIPTION = (
    "Finish the task. Use status 'settled' only after get_settlement worked "
    "for this trip, and 'cannot_settle' only after it failed."
)


def tool_schemas() -> list[dict[str, Any]]:
    entries = [(name, model, desc) for name, (model, _, desc) in TOOLS.items()]
    entries.append(("final_answer", FinalAnswerArgs, FINAL_ANSWER_DESCRIPTION))
    schemas = []
    for name, model, description in entries:
        parameters = model.model_json_schema()
        parameters.pop("title", None)
        for prop in parameters.get("properties", {}).values():
            prop.pop("title", None)
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                },
            }
        )
    return schemas


def parse_arguments(
    model: type[StrictArgs], raw_arguments: str | dict[str, Any] | None
) -> tuple[StrictArgs | None, dict[str, Any] | None]:
    try:
        data = raw_arguments
        if isinstance(raw_arguments, str):
            data = json.loads(raw_arguments) if raw_arguments.strip() else {}
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise TypeError("arguments must be a JSON object")
        return model.model_validate(data), None
    except (json.JSONDecodeError, TypeError) as exc:
        return None, {"ok": False, "error": "invalid_json", "message": str(exc)}
    except ValidationError as exc:
        details = [
            {"field": ".".join(map(str, e["loc"])) or "(root)", "message": e["msg"]}
            for e in exc.errors()
        ]
        return None, {"ok": False, "error": "invalid_arguments", "details": details}


def execute_tool(
    name: str,
    raw_arguments: str | dict[str, Any] | None,
    confirm: ConfirmFunc | None = None,
) -> dict:
    if name not in TOOLS:
        return {
            "ok": False,
            "error": "unknown_tool",
            "message": f"Unknown tool '{name}'. Allowed: {', '.join(TOOLS)}.",
        }
    model, func, _ = TOOLS[name]
    args, error = parse_arguments(model, raw_arguments)
    if error:
        return error
    if name not in NEEDS_CONFIRMATION:
        return func(args)

    # the first call only checks the request, nothing is sent yet
    result = func(args)
    if result.get("error") != "confirmation_required" or confirm is None:
        return result
    if not confirm(name, result):
        return {
            "ok": False,
            "error": "user_declined",
            "message": "The user did not confirm. Do not try again.",
        }
    return func(args, confirmed=True)
