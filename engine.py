import copy
import math


def run_saw_engine(criteria_obj: dict, alternatives_obj: dict) -> dict:
    """Deterministyczna metoda SAW (Simple Additive Weighting) z normalizacją min-max."""
    criteria = criteria_obj["criteria"]
    alternatives = alternatives_obj["alternatives"]

    # Wyznaczenie min i max dla każdego kryterium
    bounds = {}
    for c in criteria:
        cid = c["id"]
        vals = [alt["metrics"][cid]["value"] for alt in alternatives]
        bounds[cid] = (min(vals), max(vals))

    ranking = []
    for alt in alternatives:
        total_score = 0.0
        breakdown = {}
        for c in criteria:
            cid = c["id"]
            val = alt["metrics"][cid]["value"]
            vmin, vmax = bounds[cid]

            if vmax == vmin:
                norm = 1.0
            elif c["goal"] == "max":
                norm = (val - vmin) / (vmax - vmin)
            else:
                norm = (vmax - val) / (vmax - vmin)

            weighted = round(norm * c["weight"], 6)
            breakdown[cid] = {
                "raw": val,
                "normalized": round(norm, 6),
                "weighted_score": weighted,
            }
            total_score += weighted

        ranking.append({
            "id": alt["id"],
            "name": alt["name"],
            "total_score": round(total_score, 4),
            "breakdown": breakdown,
        })

    # Deterministyczne sortowanie z jednoznacznym rozstrzyganiem remisów po id
    ranking.sort(key=lambda x: (-x["total_score"], x["id"]))
    return {
        "winner_id": ranking[0]["id"],
        "winner_name": ranking[0]["name"],
        "ranking": ranking,
    }


def run_topsis_engine(criteria_obj: dict, alternatives_obj: dict) -> dict:
    """Niezależna metoda weryfikacyjna TOPSIS (normalizacja wektorowa + odległość od PIS/NIS)."""
    criteria = criteria_obj["criteria"]
    alternatives = alternatives_obj["alternatives"]

    # 1. Normalizacja wektorowa i macierz ważona
    norms = {}
    for c in criteria:
        cid = c["id"]
        sq_sum = sum(alt["metrics"][cid]["value"] ** 2 for alt in alternatives)
        norms[cid] = math.sqrt(sq_sum)

    weighted_matrix = {alt["id"]: {} for alt in alternatives}
    for c in criteria:
        cid = c["id"]
        denom = norms[cid]
        for alt in alternatives:
            val = alt["metrics"][cid]["value"]
            r_ij = (val / denom) if denom > 0 else 0.0
            weighted_matrix[alt["id"]][cid] = r_ij * c["weight"]

    # 2. Rozwiązanie idealne (PIS) i antyidealne (NIS)
    pis = {}
    nis = {}
    for c in criteria:
        cid = c["id"]
        col = [weighted_matrix[alt["id"]][cid] for alt in alternatives]
        if c["goal"] == "max":
            pis[cid] = max(col)
            nis[cid] = min(col)
        else:
            pis[cid] = min(col)
            nis[cid] = max(col)

    # 3. Odległości euklidesowe i współczynnik bliskości C_i
    ranking = []
    for alt in alternatives:
        aid = alt["id"]
        d_pos = math.sqrt(sum((weighted_matrix[aid][c["id"]] - pis[c["id"]]) ** 2 for c in criteria))
        d_neg = math.sqrt(sum((weighted_matrix[aid][c["id"]] - nis[c["id"]]) ** 2 for c in criteria))
        denom = d_pos + d_neg
        closeness = (d_neg / denom) if denom > 0 else 1.0
        ranking.append({
            "id": aid,
            "name": alt["name"],
            "closeness": round(closeness, 4),
        })

    ranking.sort(key=lambda x: (-x["closeness"], x["id"]))
    return {
        "winner_id": ranking[0]["id"],
        "winner_name": ranking[0]["name"],
        "ranking": ranking,
    }


def run_sensitivity_analysis(criteria_obj: dict, alternatives_obj: dict) -> dict:
    """Analiza wrażliwości: przy jakiej zmianie danych lub wag zmienia się zwycięzca SAW."""
    saw = run_saw_engine(criteria_obj, alternatives_obj)
    ranking = saw["ranking"]
    if len(ranking) < 2:
        return {"score_margin": 0.0, "critical_thresholds": []}

    winner = ranking[0]
    runner_up = ranking[1]
    margin = round(winner["total_score"] - runner_up["total_score"], 4)

    critical_thresholds = []
    for c in criteria_obj["criteria"]:
        cid = c["id"]
        vals = [alt["metrics"][cid]["value"] for alt in alternatives_obj["alternatives"]]
        vmin, vmax = min(vals), max(vals)
        span = vmax - vmin
        if span == 0 or c["weight"] == 0:
            continue

        winner_raw = winner["breakdown"][cid]["raw"]
        # Badamy, przy jakiej zmianie wartości zwycięzcy w kierunku niekorzystnym (w granicach [vmin, vmax]) nastąpi zamiana lidera
        target_extreme = vmin if c["goal"] == "max" else vmax
        if winner_raw == target_extreme:
            continue

        test_alts = copy.deepcopy(alternatives_obj)
        winner_alt = next(a for a in test_alts["alternatives"] if a["id"] == winner["id"])
        winner_alt["metrics"][cid]["value"] = target_extreme
        extreme_saw = run_saw_engine(criteria_obj, test_alts)
        if extreme_saw["winner_id"] == winner["id"]:
            continue

        # Bisekcja po wartości metryki zwycięzcy w [winner_raw, target_extreme]
        lo, hi = winner_raw, target_extreme
        for _ in range(40):
            mid = (lo + hi) / 2.0
            winner_alt["metrics"][cid]["value"] = mid
            mid_saw = run_saw_engine(criteria_obj, test_alts)
            if mid_saw["winner_id"] == winner["id"]:
                lo = mid
            else:
                hi = mid

        threshold_val = round(hi, 4)
        delta_val = round(hi - winner_raw, 4)
        critical_thresholds.append({
            "criterion_id": cid,
            "current_winner_value": winner_raw,
            "flip_threshold_value": threshold_val,
            "delta_to_flip": delta_val,
        })

    return {
        "winner_id": winner["id"],
        "runner_up_id": runner_up["id"],
        "score_margin": margin,
        "critical_thresholds": critical_thresholds,
    }


def run_full_engine(criteria_obj: dict, alternatives_obj: dict) -> dict:
    """Pełna część deterministyczna psi: SAW + niezależna weryfikacja TOPSIS + analiza wrażliwości."""
    saw = run_saw_engine(criteria_obj, alternatives_obj)
    topsis = run_topsis_engine(criteria_obj, alternatives_obj)
    sensitivity = run_sensitivity_analysis(criteria_obj, alternatives_obj)

    saw["topsis_check"] = {
        "winner_id": topsis["winner_id"],
        "winner_name": topsis["winner_name"],
        "agrees_with_saw": topsis["winner_id"] == saw["winner_id"],
        "ranking": topsis["ranking"],
    }
    saw["sensitivity"] = sensitivity
    return saw



def run_topsis_engine(criteria_obj: dict, alternatives_obj: dict) -> dict:
    """Niezależna metoda weryfikacyjna TOPSIS (normalizacja wektorowa + odległość od PIS/NIS)."""
    criteria = criteria_obj["criteria"]
    alternatives = alternatives_obj["alternatives"]

    # 1. Normalizacja wektorowa i macierz ważona
    norms = {}
    for c in criteria:
        cid = c["id"]
        sq_sum = sum(alt["metrics"][cid]["value"] ** 2 for alt in alternatives)
        norms[cid] = math.sqrt(sq_sum)

    weighted_matrix = {alt["id"]: {} for alt in alternatives}
    for c in criteria:
        cid = c["id"]
        denom = norms[cid]
        for alt in alternatives:
            val = alt["metrics"][cid]["value"]
            r_ij = (val / denom) if denom > 0 else 0.0
            weighted_matrix[alt["id"]][cid] = r_ij * c["weight"]

    # 2. Rozwiązanie idealne (PIS) i antyidealne (NIS)
    pis = {}
    nis = {}
    for c in criteria:
        cid = c["id"]
        col = [weighted_matrix[alt["id"]][cid] for alt in alternatives]
        if c["goal"] == "max":
            pis[cid] = max(col)
            nis[cid] = min(col)
        else:
            pis[cid] = min(col)
            nis[cid] = max(col)

    # 3. Odległości euklidesowe i współczynnik bliskości C_i
    ranking = []
    for alt in alternatives:
        aid = alt["id"]
        d_pos = math.sqrt(sum((weighted_matrix[aid][c["id"]] - pis[c["id"]]) ** 2 for c in criteria))
        d_neg = math.sqrt(sum((weighted_matrix[aid][c["id"]] - nis[c["id"]]) ** 2 for c in criteria))
        denom = d_pos + d_neg
        closeness = (d_neg / denom) if denom > 0 else 1.0
        ranking.append({
            "id": aid,
            "name": alt["name"],
            "closeness": round(closeness, 4),
        })

    ranking.sort(key=lambda x: (-x["closeness"], x["id"]))
    return {
        "winner_id": ranking[0]["id"],
        "winner_name": ranking[0]["name"],
        "ranking": ranking,
    }


def run_sensitivity_analysis(criteria_obj: dict, alternatives_obj: dict) -> dict:
    """Analiza wrażliwości: przy jakiej zmianie danych lub wag zmienia się zwycięzca SAW."""
    saw = run_saw_engine(criteria_obj, alternatives_obj)
    ranking = saw["ranking"]
    if len(ranking) < 2:
        return {"score_margin": 0.0, "critical_thresholds": []}

    winner = ranking[0]
    runner_up = ranking[1]
    margin = round(winner["total_score"] - runner_up["total_score"], 4)

    critical_thresholds = []
    for c in criteria_obj["criteria"]:
        cid = c["id"]
        vals = [alt["metrics"][cid]["value"] for alt in alternatives_obj["alternatives"]]
        vmin, vmax = min(vals), max(vals)
        span = vmax - vmin
        if span == 0 or c["weight"] == 0:
            continue

        winner_raw = winner["breakdown"][cid]["raw"]
        # Badamy, przy jakiej zmianie wartości zwycięzcy w kierunku niekorzystnym (w granicach [vmin, vmax]) nastąpi zamiana lidera
        target_extreme = vmin if c["goal"] == "max" else vmax
        if winner_raw == target_extreme:
            continue

        test_alts = copy.deepcopy(alternatives_obj)
        winner_alt = next(a for a in test_alts["alternatives"] if a["id"] == winner["id"])
        winner_alt["metrics"][cid]["value"] = target_extreme
        extreme_saw = run_saw_engine(criteria_obj, test_alts)
        if extreme_saw["winner_id"] == winner["id"]:
            continue

        # Bisekcja po wartości metryki zwycięzcy w [winner_raw, target_extreme]
        lo, hi = winner_raw, target_extreme
        for _ in range(40):
            mid = (lo + hi) / 2.0
            winner_alt["metrics"][cid]["value"] = mid
            mid_saw = run_saw_engine(criteria_obj, test_alts)
            if mid_saw["winner_id"] == winner["id"]:
                lo = mid
            else:
                hi = mid

        threshold_val = round(hi, 4)
        delta_val = round(hi - winner_raw, 4)
        critical_thresholds.append({
            "criterion_id": cid,
            "current_winner_value": winner_raw,
            "flip_threshold_value": threshold_val,
            "delta_to_flip": delta_val,
        })

    return {
        "winner_id": winner["id"],
        "runner_up_id": runner_up["id"],
        "score_margin": margin,
        "critical_thresholds": critical_thresholds,
    }


def run_full_engine(criteria_obj: dict, alternatives_obj: dict) -> dict:
    """Pełna część deterministyczna psi: SAW + niezależna weryfikacja TOPSIS + analiza wrażliwości."""
    saw = run_saw_engine(criteria_obj, alternatives_obj)
    topsis = run_topsis_engine(criteria_obj, alternatives_obj)
    sensitivity = run_sensitivity_analysis(criteria_obj, alternatives_obj)

    saw["topsis_check"] = {
        "winner_id": topsis["winner_id"],
        "winner_name": topsis["winner_name"],
        "agrees_with_saw": topsis["winner_id"] == saw["winner_id"],
        "ranking": topsis["ranking"],
    }
    saw["sensitivity"] = sensitivity
    return saw