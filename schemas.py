import hashlib
import json
import math
import re
from typing import Any
from jsonschema import validate

CRITERIA_SCHEMA = {
    "type": "object",
    "required": ["criteria"],
    "additionalProperties": False,
    "properties": {
        "criteria": {
            "type": "array",
            "minItems": 4,
            "items": {
                "type": "object",
                "required": ["id", "name", "weight", "goal"],
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "name": {"type": "string", "minLength": 1},
                    "weight": {"type": "number", "minimum": 0.01, "maximum": 1.0},
                    "goal": {"type": "string", "enum": ["max", "min"]},
                },
            },
        }
    },
}

ALTERNATIVES_SCHEMA = {
    "type": "object",
    "required": ["alternatives"],
    "additionalProperties": False,
    "properties": {
        "alternatives": {
            "type": "array",
            "minItems": 4,
            "items": {
                "type": "object",
                "required": ["id", "name", "metrics"],
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "name": {"type": "string", "minLength": 1},
                    "metrics": {
                        "type": "object",
                        "minProperties": 4,
                        "additionalProperties": {
                            "type": "object",
                            "required": ["value", "source_quote"],
                            "additionalProperties": False,
                            "properties": {
                                "value": {"type": "number"},
                                "source_quote": {"type": "string", "minLength": 2},
                            },
                        },
                    },
                },
            },
        }
    },
}

RESULT_SCHEMA = {
    "type": "object",
    "required": ["winner_id", "winner_name", "ranking"],
    "additionalProperties": True,
    "properties": {
        "winner_id": {"type": "string", "minLength": 1},
        "winner_name": {"type": "string", "minLength": 1},
        "ranking": {
            "type": "array",
            "minItems": 4,
            "items": {
                "type": "object",
                "required": ["id", "name", "total_score", "breakdown"],
                "additionalProperties": True,
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "name": {"type": "string", "minLength": 1},
                    "total_score": {"type": "number"},
                    "breakdown": {
                        "type": "object",
                        "minProperties": 4,
                        "additionalProperties": {
                            "type": "object",
                            "required": ["raw", "normalized", "weighted_score"],
                            "additionalProperties": False,
                            "properties": {
                                "raw": {"type": "number"},
                                "normalized": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                                "weighted_score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                            },
                        },
                    },
                },
            },
        },
    },
}


def parse_strict_json(raw: str) -> dict:
    """Parsuje JSON, odrzucając niestandardowe stałe NaN/Infinity."""
    def _reject_const(val: str):
        raise ValueError(f"Niedozwolona stała numeryczna w JSON: {val}")

    parsed = json.loads(raw, parse_constant=_reject_const)
    if not isinstance(parsed, dict):
        raise ValueError("Oczekiwano obiektu JSON (dict) na najwyższym poziomie.")
    return parsed


def compute_hash(obj: dict) -> str:
    canonical = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_ws(text: str) -> str:
    return " ".join(text.split()).lower()


def validate_criteria(data: dict) -> None:
    validate(instance=data, schema=CRITERIA_SCHEMA)
    seen_ids = set()
    for c in data["criteria"]:
        cid = c["id"].strip()
        if not cid:
            raise ValueError("Puste ID kryterium.")
        if cid in seen_ids:
            raise ValueError(f"Zduplikowane ID kryterium: {cid}")
        seen_ids.add(cid)
        if not math.isfinite(c["weight"]):
            raise ValueError(f"Nieskończona waga dla kryterium {cid}")

    total_w = sum(c["weight"] for c in data["criteria"])
    if not (0.999 <= total_w <= 1.001):
        raise ValueError(f"Suma wag musi wynosić 1.0, otrzymano: {total_w:.4f}")


def validate_alternatives(
    data: dict,
    expected_ids: list[str],
    raw_offers: str | None = None,
    metric_bounds: dict[str, tuple[float, float]] | None = None,
    allow_negative: bool = False,
) -> None:
    validate(instance=data, schema=ALTERNATIVES_SCHEMA)
    expected_set = set(expected_ids)
    seen_alt_ids = set()
    normalized_offers = _normalize_ws(raw_offers) if raw_offers is not None else None

    for alt in data["alternatives"]:
        aid = alt["id"].strip()
        if not aid:
            raise ValueError("Puste ID wariantu.")
        if aid in seen_alt_ids:
            raise ValueError(f"Zduplikowane ID wariantu: {aid}")
        seen_alt_ids.add(aid)

        if set(alt["metrics"].keys()) != expected_set:
            raise ValueError(f"Niezgodne klucze kryteriów dla wariantu {alt['id']}")

        for cid, metric in alt["metrics"].items():
            val = metric["value"]
            if not math.isfinite(val):
                raise ValueError(f"Nieskończona wartość dla {aid}.{cid}: {val}")
            if not allow_negative and val < 0:
                raise ValueError(
                    f"Naruszenie zakresu (W8): ujemna wartość {val} dla {aid}.{cid}"
                )
            if metric_bounds and cid in metric_bounds:
                low, high = metric_bounds[cid]
                if not (low <= val <= high):
                    raise ValueError(
                        f"Naruszenie zakresu (W8): wartość {val} dla {aid}.{cid} poza [{low}, {high}]"
                    )

            quote = metric["source_quote"].strip()
            if len(quote) < 2:
                raise ValueError(f"Zbyt krótki cytat źródłowy dla {aid}.{cid}")
            if normalized_offers is not None:
                if _normalize_ws(quote) not in normalized_offers:
                    raise ValueError(
                        f"Naruszenie W2/W8: cytat '{quote}' dla {aid}.{cid} nie występuje w tekście wejściowym."
                    )


def validate_result(data: dict) -> None:
    validate(instance=data, schema=RESULT_SCHEMA)
    ranking_ids = [item["id"] for item in data["ranking"]]
    if data["winner_id"] != ranking_ids[0]:
        raise ValueError("winner_id nie zgadza się z pierwszym elementem rankingu.")


def _collect_numbers_from_obj(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            out.add(float(obj))
        return
    if isinstance(obj, str):
        for match in re.findall(r"-?\d+(?:\.\d+)?", obj):
            out.add(float(match))
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers_from_obj(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_numbers_from_obj(item, out)


def validate_report_traceability(
    report_text: str,
    result_obj: dict,
    criteria_obj: dict | None = None,
    alternatives_obj: dict | None = None,
) -> tuple[bool, list[str]]:
    """Sprawdza (W2), czy liczby w raporcie S4 pochodzą z R (lub p)."""
    allowed: set[float] = set()
    _collect_numbers_from_obj(result_obj, allowed)
    if criteria_obj is not None:
        _collect_numbers_from_obj(criteria_obj, allowed)
    if alternatives_obj is not None:
        _collect_numbers_from_obj(alternatives_obj, allowed)

    # Dozwolone indeksy porządkowe rankingu (np. 1., 2., ..., N) oraz liczba "2" z polecenia "2 główne powody"
    ranking_len = len(result_obj.get("ranking", []))
    for idx in range(1, max(ranking_len, 2) + 1):
        allowed.add(float(idx))

    ungrounded: list[str] = []
    for raw_num in re.findall(r"(?<![A-Za-z0-9_])-?\d+(?:[.,]\d+)?", report_text):
        normalized_num = raw_num.replace(",", ".")
        try:
            val = float(normalized_num)
        except ValueError:
            continue
        if not any(math.isclose(val, a, rel_tol=0.0, abs_tol=1e-6) for a in allowed):
            ungrounded.append(raw_num)

    return len(ungrounded) == 0, ungrounded