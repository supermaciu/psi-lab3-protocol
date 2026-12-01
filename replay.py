import argparse
import json
import sys

from engine import run_full_engine
from schemas import compute_hash, validate_report_traceability


class ReplayError(Exception):
    pass


def load_trace(trace_path: str) -> list[dict]:
    entries = []
    with open(trace_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                entries.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ReplayError(f"Uszkodzony JSON w linii {line_no}: {exc}") from exc
    if not entries:
        raise ReplayError(f"Plik śladu '{trace_path}' jest pusty.")
    return entries


def compute_interaction_cost(entries: list[dict]) -> dict:
    """Oblicza koszt interakcji (W6) na podstawie wpisów JSONL."""
    approvals = 0
    rejections = 0
    model_calls = 0
    retries = 0
    security_events = 0
    prompt_tokens = 0
    candidates_tokens = 0
    total_tokens = 0

    for entry in entries:
        stage = entry.get("stage", "")
        actor = entry.get("actor")
        decision = entry.get("user_decision")
        tokens = entry.get("tokens") or {}

        if stage in ("B1", "B2"):
            if isinstance(decision, str) and decision.startswith("ZATWIERDZAM_"):
                approvals += 1
            elif isinstance(decision, str) and decision.startswith("REJECTED"):
                rejections += 1

        if actor == "model":
            model_calls += 1
        if stage.endswith("_RETRY"):
            retries += 1
            model_calls += 1
        if stage.startswith("W4_") or stage.startswith("W8_"):
            security_events += 1

        prompt_tokens += int(tokens.get("prompt_tokens") or 0)
        candidates_tokens += int(tokens.get("candidates_tokens") or 0)
        total_tokens += int(tokens.get("total_tokens") or 0)

    return {
        "total_events": len(entries),
        "human_approvals": approvals,
        "human_rejections": rejections,
        "model_calls": model_calls,
        "retries": retries,
        "security_events": security_events,
        "prompt_tokens": prompt_tokens,
        "candidates_tokens": candidates_tokens,
        "total_tokens": total_tokens,
    }


def replay_trace(trace_path: str) -> dict:
    """Odtwarza deterministycznie wynik S3 i weryfikuje W1/W2/W4/W6/W7 bez wywołania modelu."""
    entries = load_trace(trace_path)

    criteria = None
    b1_entry = None
    alternatives = None
    b2_entry = None
    s3_entry = None
    s4_entry = None

    for entry in entries:
        stage = entry.get("stage")
        decision = entry.get("user_decision")
        if stage == "S1":
            criteria = entry.get("output")
            b1_entry = None
            alternatives = None
            b2_entry = None
            s3_entry = None
            s4_entry = None
        elif stage == "B1" and decision == "ZATWIERDZAM_B1":
            b1_entry = entry
        elif stage == "S2":
            alternatives = entry.get("output")
            b2_entry = None
            s3_entry = None
            s4_entry = None
        elif stage == "B2" and decision == "ZATWIERDZAM_B2":
            b2_entry = entry
        elif stage == "S3":
            s3_entry = entry
        elif stage == "S4":
            s4_entry = entry
        elif stage == "ROLLBACK_S1":
            b1_entry = None
            alternatives = None
            b2_entry = None
            s3_entry = None
            s4_entry = None
        elif stage == "ROLLBACK_S2":
            alternatives = None
            b2_entry = None
            s3_entry = None
            s4_entry = None

    if criteria is None or b1_entry is None:
        raise ReplayError("Brak zatwierdzonego etapu S1/B1 w śladzie.")
    if alternatives is None or b2_entry is None:
        raise ReplayError("Brak zatwierdzonego etapu S2/B2 w śladzie.")

    recorded_c_hash = (b1_entry.get("input") or {}).get("hash")
    actual_c_hash = compute_hash(criteria)
    if recorded_c_hash != actual_c_hash:
        raise ReplayError(f"Niezgodność skrótu kryteriów (W4): {actual_c_hash} != {recorded_c_hash}")

    recorded_a_hash = (b2_entry.get("input") or {}).get("hash")
    actual_a_hash = compute_hash(alternatives)
    if recorded_a_hash != actual_a_hash:
        raise ReplayError(f"Niezgodność skrótu alternatyw (W4): {actual_a_hash} != {recorded_a_hash}")

    # Deterministyczne odtworzenie obliczeń bez modelu LLM
    replayed_result = run_full_engine(criteria, alternatives)

    s3_matches = None
    if s3_entry is not None:
        recorded_result = s3_entry.get("output")
        if recorded_result != replayed_result:
            raise ReplayError("Niezgodność wyniku S3 z ponownym obliczeniem deterministycznym (W7)!")
        s3_matches = True

    s4_traceable = None
    ungrounded_numbers = []
    if s4_entry is not None:
        report_text = s4_entry.get("output", "")
        s4_traceable, ungrounded_numbers = validate_report_traceability(
            report_text, replayed_result, criteria, alternatives
        )
        if not s4_traceable:
            raise ReplayError(
                f"Naruszenie W2 w raporcie S4: wykryto niezakotwiczone liczby {ungrounded_numbers}"
            )

    return {
        "criteria_hash": actual_c_hash,
        "alternatives_hash": actual_a_hash,
        "replayed_result": replayed_result,
        "s3_exact_match": s3_matches,
        "s4_traceable": s4_traceable,
        "ungrounded_numbers": ungrounded_numbers,
        "interaction_cost": compute_interaction_cost(entries),
    }


def main():
    parser = argparse.ArgumentParser(description="Odtwarza wynik protokołu H-MCDA ze śladu JSONL (W7).")
    parser.add_argument("trace_path", nargs="?", default="session_trace.jsonl", help="Ścieżka do pliku śladu JSONL.")
    args = parser.parse_args()

    try:
        summary = replay_trace(args.trace_path)
    except ReplayError as exc:
        print(f"[BŁĄD REPLAY] {exc}", file=sys.stderr)
        sys.exit(1)

    print("=== WERYFIKACJA REPLAY (W7) ZAKOŃCZONA SUKCESEM ===")
    print(f"criteria_hash:     {summary['criteria_hash']}")
    print(f"alternatives_hash: {summary['alternatives_hash']}")
    print(f"s3_exact_match:    {summary['s3_exact_match']}")
    print(f"s4_traceable:      {summary['s4_traceable']}")
    print("\n--- Odtworzony ranking SAW ---")
    for idx, item in enumerate(summary["replayed_result"]["ranking"], start=1):
        print(f"  {idx}. {item['name']} ({item['id']}): total_score = {item['total_score']}")
    topsis = summary["replayed_result"]["topsis_check"]
    print(f"\n--- Weryfikacja TOPSIS: {topsis['winner_name']} (zgodność z SAW: {topsis['agrees_with_saw']}) ---")
    print(f"--- Margines wrażliwości SAW: {summary['replayed_result']['sensitivity']['score_margin']} ---")
    print("\n--- Koszt interakcji (W6) ---")
    print(json.dumps(summary["interaction_cost"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
