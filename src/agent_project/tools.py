import json
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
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


class FinalAnswerArgs(StrictArgs):
    trip_id: str = Field(pattern=r"^T\d{2}$", description="Trip id, e.g. 'T01'.")
    status: Literal["settled", "cannot_settle"]
    summary: str = Field(
        min_length=1,
        max_length=2000,
        description="Short answer for the user. Do not calculate amounts, "
        "the application adds the settlement.",
    )


def load_trips() -> list[dict[str, Any]]:
    return json.loads((DATA_DIR / "trips.json").read_text(encoding="utf-8"))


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


ToolFunc = Callable[[Any], dict[str, Any]]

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
}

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


def execute_tool(name: str, raw_arguments: str | dict[str, Any] | None) -> dict:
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
    return func(args)
