
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import numpy as np
import pandas as pd


LAB_LABEL_PATTERNS = {
    "rdw": r"rdw(?:[\s_-]*cv)?",
    "albumin": r"albumin",
    "wbc": r"white blood cells|wbc count",
    "hemoglobin": r"hemoglobin(?:,\s*calculated)?|absolute hemoglobin",
    "hematocrit": r"hematocrit(?:,\s*calculated)?",
    "platelet": r"platelet count",
    "creatinine": r"creatinine",
    "bilirubin": r"bilirubin,?\s*total",
    "lactate": r"lactate",
    "bun": r"urea nitrogen|bun",
    "sodium": r"sodium(?:,\s*whole blood)?",
    "potassium": r"potassium(?:,\s*whole blood)?",
    "chloride": r"chloride(?:,\s*whole blood)?",
    "bicarbonate": r"bicarbonate|calculated bicarbonate,?\s*whole blood",
    "calcium": r"calcium,?\s*total",
    "magnesium": r"magnesium",
    "phosphate": r"phosphate|phosphorus",
    "glucose": r"glucose",
    "anion_gap": r"anion gap",
    "ph": r"ph",
    "pco2": r"pco2",
    "pao2": r"po2",
    "fio2_lab": r"oxygen|fio2",
    "inr": r"inr\s*\(pt\)|inr",
    "pt": r"pt|prothrombin time",
    "ptt": r"ptt|aptt|activated partial thromboplastin time",
    "neutrophil_pct": r"neutrophils(?:,?\s*percent)?",
    "lymphocyte_pct": r"lymphocytes(?:,?\s*percent)?",
    "monocyte_pct": r"monocytes(?:,?\s*percent)?",
    "neutrophil_abs": r"absolute neutrophil(?: count)?",
    "lymphocyte_abs": r"absolute lymphocyte(?: count)?",
    "monocyte_abs": r"absolute monocyte(?: count)?|monocyte count",
    "bnp": r"bnp|b[ -]?type natriuretic peptide|brain natriuretic peptide",
    "ntprobnp": r"nt[ -]?pro[ -]?bnp|n[ -]?terminal pro[ -]?b[ -]?type natriuretic peptide",
}

CHART_SPECS = {
    "heart_rate": {220045: r"heart rate"},
    "resp_rate": {220210: r"respiratory rate", 224690: r"respiratory rate \(total\)"},
    "spo2": {220277: r".*spo2.*|.*o2 saturation.*"},
    "temperature_c": {223762: r"temperature celsius"},
    "temperature_f": {223761: r"temperature fahrenheit"},
    "map": {220052: r"arterial blood pressure mean", 220181: r"non invasive blood pressure mean", 225312: r"art bp mean"},
}

PROCEDURE_SPECS = {
    "mv_inv": {225792: r"invasive ventilation"},
    "mv_niv": {225794: r"non[ -]?invasive ventilation"},
    "rrt": {225441: r"hemodialysis", 225802: r"dialysis[ -]*crrt", 225803: r"dialysis[ -]*cvvhd", 225805: r"peritoneal dialysis", 225809: r"dialysis[ -]*cvvhdf", 225955: r"dialysis[ -]*scuf"},
    "crrt": {225802: r"dialysis[ -]*crrt", 225803: r"dialysis[ -]*cvvhd", 225809: r"dialysis[ -]*cvvhdf", 225955: r"dialysis[ -]*scuf"},
}

INPUT_LABEL_PATTERNS = {
    "norepi": r"^norepinephrine\b",
    "epi": r"^epinephrine\b",
    "vasopressin": r"^vasopressin\b",
    "dopamine": r"^dopamine\b",
    "phenylephrine": r"^phenylephrine\b",
    "dobutamine": r"^dobutamine\b",
    "milrinone": r"^milrinone\b",
    "rbc": r"\bpacked (?:red blood cells?|rbc)\b|\bprbc\b",
    "blood_any": r"\bpacked (?:red blood cells?|rbc)\b|\bprbc\b|\bplatelets?\b|\bcryoprecipitate\b|\bwhole blood\b|\bfresh frozen plasma\b|\bffp\b|^esdep\b|\bautologous blood\b|\bauto transfusion\b",
    "loop_diuretic": r"\bfurosemide\b|\bbumetanide\b|\btorsemide\b|\blasix\b|\bbumex\b",
}

STEROID_PATTERN = re.compile(r"\b(?:hydrocortisone|methylprednisolone|prednisone|prednisolone|dexamethasone)\b", re.I)
SYSTEMIC_ROUTES = {"PO", "ORAL", "IV", "IV DRIP", "IV BOLUS", "IM", "PO/NG", "PO/NG/OG", "NG", "OG", "NG/OG", "G TUBE", "J TUBE", "PEG", "GT", "JT"}
BAD_STATUS_PATTERN = re.compile(r"rewritten|cancel(?:led|ed)?|not\s*given|not\s*administered|void", re.I)


def _require(frame: pd.DataFrame, columns: list[str], source: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError(f"{source}: missing required columns {missing}")


def _json_scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def validate_dictionary(d_labitems: pd.DataFrame, d_items: pd.DataFrame) -> dict:
    """Return validated local mappings and an auditable, JSON-safe manifest.

    No clinical observations are consumed. Required RAR analytes are flagged
    in missing_required, allowing the caller to stop before running extraction.
    """
    _require(d_labitems, ["itemid", "label", "fluid"], "d_labitems")
    _require(d_items, ["itemid", "label", "linksto"], "d_items")
    lab = d_labitems.copy()
    item = d_items.copy()
    for frame in (lab, item):
        frame["itemid"] = pd.to_numeric(frame["itemid"], errors="raise").astype(int)
        if frame.itemid.duplicated().any():
            raise ValueError("Dictionary itemid is not unique")
        frame["label"] = frame.label.fillna("").astype(str).str.strip()
    lab["fluid"] = lab.fluid.fillna("").astype(str).str.strip()
    item["linksto"] = item.linksto.fillna("").astype(str).str.strip().str.lower()
    result = {"lab_itemids": {k: [] for k in LAB_LABEL_PATTERNS}, "lab_itemid_to_name": {},
              "chart_itemids": {}, "procedure_itemids": {},
              "input_itemids": {k: [] for k in INPUT_LABEL_PATTERNS},
              "accepted": [], "rejected": [], "warnings": []}
    for row in lab.itertuples(index=False):
        label = str(row.label)
        matches = [name for name, pattern in LAB_LABEL_PATTERNS.items()
                   if re.fullmatch(pattern, label, flags=re.I)]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous lab dictionary mapping: {row.itemid} {label}: {matches}")
        if matches:
            record = {"source": "d_labitems", "itemid": int(row.itemid), "label": label, "fluid": str(row.fluid), "canonical": matches[0]}
            if str(row.fluid).casefold() != "blood":
                result["rejected"].append({**record, "reason": "non_blood_specimen"})
                continue
            name = matches[0]
            result["lab_itemids"][name].append(int(row.itemid))
            result["lab_itemid_to_name"][int(row.itemid)] = name
            result["accepted"].append(record)
        elif "rdw" in label.casefold():
            result["rejected"].append({"source": "d_labitems", "itemid": int(row.itemid), "label": label, "reason": "not_rdw_cv"})
    by_id = item.set_index("itemid")
    for source, specs, target in (("chartevents", CHART_SPECS, "chart_itemids"), ("procedureevents", PROCEDURE_SPECS, "procedure_itemids")):
        for name, ids in specs.items():
            result[target][name] = []
            for iid, pattern in ids.items():
                if iid not in by_id.index:
                    result["warnings"].append(f"Optional dictionary item {iid} ({name}) absent")
                    continue
                row = by_id.loc[iid]
                record = {"source": "d_items", "itemid": int(iid), "label": str(row.label), "linksto": str(row.linksto), "canonical": name}
                if row.linksto != source or re.fullmatch(pattern, str(row.label), flags=re.I) is None:
                    result["rejected"].append({**record, "reason": "unexpected_label_or_table"})
                    continue
                result[target][name].append(int(iid))
                result["accepted"].append(record)
    for row in item[item.linksto.eq("inputevents")].itertuples(index=False):
        label = str(row.label)
        if re.search(r"pheresis|dialysis|flush", label, re.I):
            continue
        for name, pattern in INPUT_LABEL_PATTERNS.items():
            if re.search(pattern, label, flags=re.I):
                result["input_itemids"][name].append(int(row.itemid))
                result["accepted"].append({"source": "d_items", "itemid": int(row.itemid), "label": label, "linksto": "inputevents", "canonical": name})
    result["missing_required"] = [name for name in ("rdw", "albumin") if not result["lab_itemids"][name]]
    for group in ("lab_itemids", "chart_itemids", "procedure_itemids", "input_itemids"):
        for key, values in result[group].items():
            result[group][key] = sorted(set(values))
    dictionary_records = {
        "labs": lab[["itemid", "label", "fluid"]].sort_values("itemid").to_dict("records"),
        "items": item[["itemid", "label", "linksto"]].sort_values("itemid").to_dict("records"),
    }
    result["dictionary_sha256"] = hashlib.sha256(json.dumps(dictionary_records, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    result["definitions"] = {
        "rdw": "RDW coefficient of variation in percent; excludes RDW-SD",
        "albumin": "Blood albumin; individual measurements require explicit unit harmonization",
        "input_identification": "Actual local dictionary labels; excludes pheresis/dialysis/flush products",
        "source": "d_labitems and d_items supplied from the same local MIMIC release as the clinical data",
    }
    return result


def _window_rows(frame: pd.DataFrame | None, cohort: pd.DataFrame, source: str,
                 start_col: str, end_col: str | None, key: str, hours: float,
                 qc: dict) -> pd.DataFrame | None:
    """Select interval overlap; retain start-in-window points, flag ambiguous ends."""
    if frame is None:
        qc[source] = {"source_available": False}
        return None
    _require(frame, [key, start_col], source)
    s = frame.copy()
    s[key] = s[key].astype("string")
    keys = cohort[[key, "intime"]].copy()
    if key != "stay_id":
        keys["stay_id"] = cohort["stay_id"].values
    s = s.merge(keys, on=key, how="inner", validate="many_to_one", suffixes=("", "_cohort"))
    if "intime_cohort" in s:
        s["intime"] = s.pop("intime_cohort")
    start = pd.to_datetime(s[start_col], errors="coerce")
    end = pd.to_datetime(s[end_col], errors="coerce") if end_col and end_col in s else pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    w0 = pd.to_datetime(s.intime, errors="raise")
    w1 = w0 + pd.to_timedelta(hours, unit="h")
    bad_start = start.isna()
    reversed_interval = end.notna() & start.notna() & end.lt(start)
    known_interval = start.lt(w1) & end.gt(w0) & end.gt(start)
    point_or_missing_end = (end.isna() | end.eq(start)) & start.ge(w0) & start.lt(w1)
    overlap = (known_interval | point_or_missing_end) & ~bad_start & ~reversed_interval
    qc[source] = {"source_available": True, "cohort_rows": int(len(s)),
                  "missing_start": int(bad_start.sum()), "end_before_start": int(reversed_interval.sum()),
                  "missing_end_start_before_window": int((end.isna() & start.lt(w0)).sum()),
                  "start_in_window_missing_end": int((end.isna() & start.ge(w0) & start.lt(w1)).sum()),
                  "overlap_rows": int(overlap.sum())}
    return s.loc[overlap].copy()


def _flag(out: pd.DataFrame, rows: pd.DataFrame | None, name: str, mask=None) -> None:
    if rows is None:
        out[name] = pd.Series(pd.NA, index=out.index, dtype="Int8")
        return
    chosen = rows if mask is None else rows.loc[mask]
    ids = set(chosen["stay_id"].dropna().astype(str))
    out[name] = out.stay_id.astype(str).isin(ids).astype("Int8")


def _union(out: pd.DataFrame, sources: list[str], name: str) -> None:
    a = out[sources]
    any_known = a.notna().any(axis=1)
    has_positive = a.eq(1).fillna(False).any(axis=1)
    out[name] = pd.Series(pd.NA, index=out.index, dtype="Int8")
    out.loc[any_known, name] = has_positive[any_known].astype("Int8")


def _exclude_invalid_status(rows: pd.DataFrame | None, qc: dict, source: str) -> pd.DataFrame | None:
    if rows is None:
        return None
    if "statusdescription" not in rows:
        qc[source]["status_column_available"] = False
        return rows
    invalid = rows.statusdescription.fillna("").astype(str).str.contains(BAD_STATUS_PATTERN, na=False)
    qc[source]["status_column_available"] = True
    qc[source]["excluded_cancelled_or_rewritten"] = int(invalid.sum())
    return rows.loc[~invalid].copy()


def derive_support(cohort: pd.DataFrame, procedures: pd.DataFrame | None,
                   inputs: pd.DataFrame | None, prescriptions: pd.DataFrame | None,
                   emar: pd.DataFrame | None = None,
                   official_ventilation: pd.DataFrame | None = None,
                   config: dict | None = None,
                   official_rrt: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Derive documented support during the baseline window.

    config['dictionary_audit'] must be validate_dictionary's result when inputs
    are supplied. Procedures can use official fixed IDs if no audit is supplied.
    The emar argument is accepted for compatibility but cannot establish a
    systemic route without the linked pharmacy/administration details; this
    module deliberately reports systemic steroid *prescriptions* only.
    official_rrt is the official rrt concept, with charttime and dialysis_type;
    point records at charttime are used as evidence and never extrapolated.
    """
    config = config or {}
    hours = float(config.get("baseline_hours", 24))
    if not (0 < hours <= 168):
        raise ValueError("baseline_hours must be positive and at most 168")
    _require(cohort, ["stay_id", "hadm_id", "intime"], "cohort")
    c = cohort[["stay_id", "hadm_id", "intime"]].copy()
    c[["stay_id", "hadm_id"]] = c[["stay_id", "hadm_id"]].astype("string")
    c["intime"] = pd.to_datetime(c.intime, errors="raise")
    if c.stay_id.isna().any() or c.stay_id.duplicated().any() or c.intime.isna().any():
        raise ValueError("cohort requires unique nonmissing stay_id and valid intime")
    if c.hadm_id.duplicated().any() and prescriptions is not None:
        raise ValueError("Prescription mapping requires one index ICU stay per hospital admission")
    out = c[["stay_id"]].copy()
    qc = {"window_hours": [0, hours], "window_upper_inclusive": False,
          "flag_semantics": "1=documented qualifying use; 0=no qualifying documentation in supplied sources; NA=all relevant sources unavailable",
          "steroids": "Systemic prescription, not verified administration",
          "emar_supplied_but_not_used": bool(emar is not None)}
    audit = config.get("dictionary_audit")
    proc_ids = audit["procedure_itemids"] if audit else {k: list(v) for k, v in PROCEDURE_SPECS.items()}
    p = _window_rows(procedures, c, "procedureevents", "starttime", "endtime", "stay_id", hours, qc)
    p = _exclude_invalid_status(p, qc, "procedureevents")
    if p is not None:
        _require(p, ["itemid"], "procedureevents")
        p["itemid"] = pd.to_numeric(p.itemid, errors="coerce")
    for field in ("mv_inv", "mv_niv", "rrt", "crrt"):
        mask = p.itemid.isin(proc_ids.get(field, [])) if p is not None else None
        _flag(out, p, field + "_procedure_documented", mask)

    v = _window_rows(official_ventilation, c, "official_ventilation", "starttime", "endtime", "stay_id", hours, qc)
    if v is not None:
        _require(v, ["ventilation_status"], "official_ventilation")
    for field, state in (("mv_inv", "InvasiveVent"), ("mv_niv", "NonInvasiveVent")):
        _flag(out, v, field + "_official_documented", v.ventilation_status.eq(state) if v is not None else None)
        _union(out, [field + "_procedure_documented", field + "_official_documented"], field)
        a, b = out[field + "_procedure_documented"], out[field + "_official_documented"]
        qc[field + "_source_disagreement_patients"] = int((a.notna() & b.notna() & a.ne(b).fillna(False)).sum())
    _union(out, ["mv_inv", "mv_niv"], "mv_any")
    out["mv"] = out.mv_any

    rr = _window_rows(official_rrt, c, "official_rrt", "charttime", None, "stay_id", hours, qc)
    if rr is not None:
        if "dialysis_active" in rr:
            active = pd.to_numeric(rr.dialysis_active, errors="coerce").eq(1)
        else:
            raise ValueError("official_rrt requires dialysis_active; presence of a catheter is not RRT")
        _require(rr, ["dialysis_type"], "official_rrt")
        rr = rr.loc[active].copy()
    _flag(out, rr, "rrt_official_documented")
    continuous = {"CRRT", "CVVH", "CVVHD", "CVVHDF", "SCUF"}
    _flag(out, rr, "crrt_official_documented", rr.dialysis_type.astype(str).str.upper().isin(continuous) if rr is not None else None)
    for field in ("rrt", "crrt"):
        _union(out, [field + "_procedure_documented", field + "_official_documented"], field)

    ie = _window_rows(inputs, c, "inputevents", "starttime", "endtime", "stay_id", hours, qc)
    ie = _exclude_invalid_status(ie, qc, "inputevents")
    if ie is not None:
        if not audit:
            raise ValueError("inputevents classification requires config['dictionary_audit']; refusing unverified medication IDs")
        _require(ie, ["itemid", "rate", "amount"], "inputevents")
        ie["itemid"] = pd.to_numeric(ie.itemid, errors="coerce")
        rate, amount = pd.to_numeric(ie.rate, errors="coerce"), pd.to_numeric(ie.amount, errors="coerce")
        negative = rate.lt(0) | amount.lt(0)
        positive = (rate.gt(0) | amount.gt(0)) & ~negative
        qc["inputevents"]["negative_rate_or_amount"] = int(negative.sum())
        qc["inputevents"]["no_positive_rate_or_amount"] = int((~(rate.gt(0) | amount.gt(0))).sum())
        ie = ie.loc[positive].copy()
    in_ids = audit["input_itemids"] if audit else {}
    for field in INPUT_LABEL_PATTERNS:
        _flag(out, ie, field + "_input_documented", ie.itemid.isin(in_ids.get(field, [])) if ie is not None else None)
    _union(out, [x + "_input_documented" for x in ("norepi", "epi", "vasopressin", "dopamine", "phenylephrine")], "vaso")
    _union(out, [x + "_input_documented" for x in ("dobutamine", "milrinone")], "inotrope")
    out["vasopressor_documented"] = out.vaso
    out["rbc_transfusion"] = out.rbc_input_documented
    out["transfusion"] = out.blood_any_input_documented
    out["diuretic_iv"] = out.loop_diuretic_input_documented

    rx = _window_rows(prescriptions, c, "prescriptions", "starttime", "stoptime", "hadm_id", hours, qc)
    if rx is not None:
        _require(rx, ["drug", "route"], "prescriptions")
        steroid = rx.drug.fillna("").astype(str).str.contains(STEROID_PATTERN, na=False)
        route = rx.route.fillna("").astype(str).str.upper().str.strip().str.replace(r"\s+", " ", regex=True)
        systemic = route.isin(SYSTEMIC_ROUTES)
        qc["prescriptions"]["steroid_rows_without_known_systemic_route"] = int((steroid & ~systemic).sum())
        rx = rx.loc[steroid & systemic].copy()
    _flag(out, rx, "steroid_systemic_prescribed24h")
    for field in ("mv_inv", "mv_niv", "mv", "vaso", "inotrope", "rrt", "crrt", "rbc_transfusion", "transfusion", "diuretic_iv", "steroid_systemic_prescribed24h"):
        qc[field] = {"documented_patients": int(out[field].fillna(0).sum()), "unavailable_source_patients": int(out[field].isna().sum())}
    qc["definition_notes"] = [
        "Vasopressors exclude dobutamine and milrinone, which are reported separately as inotropes.",
        "RRT catheters without active treatment are not counted as RRT.",
        "RBC transfusion and any blood-product transfusion are separate variables; plasma pheresis is excluded.",
        "Inputevents evidence requires a positive documented amount or rate and no negative amount/rate or cancelled/rewritten status.",
        "Missing endtime with a start before ICU admission is ambiguous and is not presumed to overlap the baseline window.",
    ]
    return out, qc
