
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


class CoreDataError(ValueError):
    """Invalid input that should not be silently repaired."""


DEFAULT_LAB_ITEM_MAP = {
    "rdw": [51277, 53165], "albumin": [50862, 53085],
    "hemoglobin": [51222], "creatinine": [50912],
}


ICD_PATTERNS = {
    "copd": (r"^(491|492|496)", r"^J4[1-4]"),
    "hf_all": (r"^428", r"^I50"),
    "HTN": (r"^40[1-5]", r"^I1[0-5]"),
    "DM": (r"^250", r"^E(?:0[89]|1[013])"),
    "CAD": (r"^41[0-4]", r"^I2[0-5]"),
    "CVD": (r"^43[0-8]", r"^I6[0-9]"),
    "CKD": (r"^585", r"^N18"),
    "Liver": (r"^57[0-3]", r"^K7[0-7]"),
    "Cancer": (r"^(?:1[4-9][0-9]|20[0-9])", r"^C(?:[0-8][0-9]|9[0-7])"),
    "AF": (r"^4273", r"^I48"),
}


def _required(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df]
    if missing:
        raise CoreDataError(f"{name}: missing columns: {missing}")


def _ids(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ["subject_id", "hadm_id", "stay_id"]:
        if c in out:
            out[c] = out[c].astype("string").str.strip().str.replace(r"^([0-9]+)\.0$", r"\1", regex=True)
    return out


def _unique(df: pd.DataFrame, key: str, name: str) -> None:
    if df[key].isna().any() or df[key].duplicated().any():
        raise CoreDataError(f"{name}.{key}: null or duplicated identifiers; resolve before extraction")


def _dt(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


def build_cohort(patients, admissions, icustays, diagnoses, config=None):
    """Return one adult, first-ICU, COPD+HF admission per subject and flow QC.

    ``first_icu_rule='first_ever'`` selects each subject's first ICU admission
    before applying COPD/HF criteria. ``'first_eligible'`` is an explicit
    alternative. No LOS >=24 h restriction is applied here.
    """
    config = config or {}
    p, a, i, d = map(_ids, (patients, admissions, icustays, diagnoses))
    _required(p, ["subject_id", "anchor_age", "anchor_year"], "patients")
    _required(a, ["subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "hospital_expire_flag"], "admissions")
    _required(i, ["subject_id", "hadm_id", "stay_id", "intime", "outtime"], "icustays")
    _required(d, ["hadm_id", "icd_code", "icd_version"], "diagnoses_icd")
    for frame, key, name in [(p, "subject_id", "patients"), (a, "hadm_id", "admissions"), (i, "stay_id", "icustays")]:
        _unique(frame, key, name)
    for frame, cols in [(p, ["dod"]), (a, ["admittime", "dischtime", "deathtime"]), (i, ["intime", "outtime"])]:
        for c in cols:
            if c in frame:
                frame[c] = _dt(frame[c])
    if i.intime.isna().any():
        raise CoreDataError("icustays.intime is missing/invalid; first-stay ordering cannot be established")
    p["anchor_age"] = pd.to_numeric(p.anchor_age, errors="coerce")
    p["anchor_year"] = pd.to_numeric(p.anchor_year, errors="coerce")
    d["icd_code"] = d.icd_code.astype("string").str.upper().str.replace(".", "", regex=False).str.strip()
    d["icd_version"] = pd.to_numeric(d.icd_version, errors="coerce")
    phenotypes = config.get("icd_patterns", ICD_PATTERNS)
    coded = pd.DataFrame({"hadm_id": a.hadm_id})
    for label, patterns in phenotypes.items():
        p9, p10 = patterns
        hit = ((d.icd_version.eq(9) & d.icd_code.str.match(p9, na=False)) |
               (d.icd_version.eq(10) & d.icd_code.str.match(p10, na=False)))
        coded[label] = coded.hadm_id.isin(d.loc[hit, "hadm_id"]).astype("int8")
    merged = i.merge(a, on=["subject_id", "hadm_id"], how="left", validate="many_to_one", indicator=True)
    if merged["_merge"].ne("both").any():
        raise CoreDataError("Some ICU stays could not be linked to the same subject's hospital admission")
    merged = merged.drop(columns="_merge").merge(p, on="subject_id", how="left", validate="many_to_one")
    merged = merged.merge(coded, on="hadm_id", how="left", validate="many_to_one")
    merged["age"] = merged.anchor_age + merged.intime.dt.year - merged.anchor_year
    merged["age_is_topcoded"] = merged.anchor_age.eq(91)
    if "gender" in merged:
        merged["sex"] = merged.gender
    merged["coded_diagnosis_source"] = "index_hospitalization_ICD; onset/POA not established"
    rule = config.get("first_icu_rule", "first_ever")
    ordered = merged.sort_values(["intime", "stay_id"], kind="stable")
    if rule == "first_ever":
        first = ordered.drop_duplicates("subject_id", keep="first").copy()
        adult = first[first.age.ge(18)].copy()
        selected = adult[adult.copd.eq(1) & adult.hf_all.eq(1)].copy()
        flow = {"all_icu_stays": len(i), "first_ever_icu_stays": len(first), "adult_first_icu_stays": len(adult), "adult_first_icu_COPD_HF": len(selected)}
    elif rule == "first_eligible":
        adult = ordered[ordered.age.ge(18)].copy()
        eligible = adult[adult.copd.eq(1) & adult.hf_all.eq(1)].copy()
        selected = eligible.drop_duplicates("subject_id", keep="first").copy()
        flow = {"all_icu_stays": len(i), "adult_icu_stays": len(adult), "adult_COPD_HF_stays": len(eligible), "first_eligible_COPD_HF_per_subject": len(selected)}
    else:
        raise CoreDataError("first_icu_rule must be 'first_ever' or 'first_eligible'")
    selected = selected.reset_index(drop=True)
    qc = {"flow": {k: int(v) for k, v in flow.items()}, "first_icu_rule": rule,
          "age_time_origin": "ICU admission year", "missing_age_before_adult_filter": int(merged.age.isna().sum()),
          "n_topcoded_age_selected": int(selected.age_is_topcoded.sum()),
          "no_automatic_24h_survival_exclusion": True,
          "icd_patterns": {k: list(v) for k, v in phenotypes.items()},
          "comorbidity_interpretation": "ICD-coded conditions during index hospitalization; not proven pre-existing",
          "n_unknown_icd_versions": int((~d.icd_version.isin([9, 10])).sum())}
    return selected, qc


def derive_outcomes(cohort, config=None):

    config = config or {}
    n_days = float(config.get("horizon_days", 28))
    if not 0 < n_days <= 365:
        raise CoreDataError("horizon_days must be within (0,365] for this implementation")
    out = _ids(cohort).reset_index(drop=True)
    _required(out, ["intime", "dischtime", "deathtime", "hospital_expire_flag"], "cohort")
    for c in ["intime", "outtime", "admittime", "dischtime", "deathtime", "dod"]:
        if c in out:
            out[c] = _dt(out[c])
    if "dod" not in out:
        out["dod"] = pd.NaT
    flags = pd.to_numeric(out.hospital_expire_flag, errors="coerce").astype(float)
    out["hosp_mort"] = flags.where(flags.isin([0, 1])).astype("Int64")
    t0, discharge, death = out.intime, out.dischtime, out.deathtime
    h = t0 + pd.to_timedelta(n_days, unit="D")
    landmark = t0 + pd.Timedelta(hours=24)
    out["hosp_los_d"] = (discharge - t0).dt.total_seconds() / 86400
    if "outtime" in out:
        out["icu_los_d"] = (out.outtime - t0).dt.total_seconds() / 86400
    out["t_death_d"] = (death - t0).dt.total_seconds() / 86400
    reasons = [[] for _ in range(len(out))]

    def flag(mask, reason):
        for j in np.flatnonzero(pd.Series(mask).fillna(False).to_numpy(dtype=bool)):
            reasons[j].append(reason)

    status_known = flags.isin([0, 1])
    bad_start = t0.isna()
    negative_discharge = discharge.notna() & discharge.lt(t0)
    negative_death = death.notna() & death.lt(t0)
    conflicting_alive = flags.eq(0) & death.notna()
    death_after_hospital_end = flags.eq(1) & death.notna() & discharge.notna() & death.gt(discharge)
    invalid = bad_start | negative_discharge | negative_death | conflicting_alive | death_after_hospital_end | ~status_known
    flag(bad_start, "missing_ICU_admission_time")
    flag(~status_known, "missing_or_invalid_hospital_death_flag")
    flag(negative_discharge, "hospital_end_before_ICU_admission")
    flag(negative_death, "death_before_ICU_admission")
    flag(conflicting_alive, "alive_discharge_flag_with_inhospital_deathtime")
    flag(death_after_hospital_end, "inhospital_death_after_recorded_hospital_end")
    flag(flags.eq(1) & death.isna(), "inhospital_death_time_missing")
    flag(flags.eq(0) & discharge.isna(), "live_discharge_time_missing")
    if "outtime" in out:
        flag(out.outtime.notna() & out.outtime.lt(t0), "ICU_exit_before_ICU_admission")
    primary = pd.Series(pd.NA, index=out.index, dtype="Int64")
    primary.loc[~invalid & flags.eq(0)] = 0
    dead_valid = ~invalid & flags.eq(1) & death.notna()
    primary.loc[dead_valid] = death.loc[dead_valid].le(h.loc[dead_valid]).astype(int)
    out["inhosp28"] = primary  # horizon_days is recorded in QC; default 28
    out["primary_outcome_valid"] = primary.notna()
    event = pd.Series(pd.NA, index=out.index, dtype="Int64")
    cr_time = pd.Series(np.nan, index=out.index, dtype=float)
    alive_valid = ~invalid & flags.eq(0) & discharge.notna()
    follow_valid = dead_valid | alive_valid
    event.loc[follow_valid] = 0
    cr_time.loc[follow_valid] = n_days
    in_horizon_death = dead_valid & death.le(h)
    in_horizon_discharge = alive_valid & discharge.le(h)
    event.loc[in_horizon_death] = 1
    event.loc[in_horizon_discharge] = 2
    cr_time.loc[in_horizon_death] = out.loc[in_horizon_death, "t_death_d"]
    cr_time.loc[in_horizon_discharge] = out.loc[in_horizon_discharge, "hosp_los_d"]
    out["cr_event"], out["cr_time"] = event, cr_time
    out["cr_valid"] = follow_valid
    out["outcome_valid"] = out.primary_outcome_valid & out.cr_valid
    out["outcome_qc_reason"] = [";".join(x) for x in reasons]
    out["alive_inhosp_at_28"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[follow_valid, "alive_inhosp_at_28"] = event.loc[follow_valid].eq(0).astype(int)
    out["early_inhospital_death_24h"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[follow_valid, "early_inhospital_death_24h"] = (dead_valid & death.le(landmark)).loc[follow_valid].astype(int)
    out["early_live_hospital_discharge_24h"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[follow_valid, "early_live_hospital_discharge_24h"] = (alive_valid & discharge.le(landmark)).loc[follow_valid].astype(int)
    out["landmark24_eligible_hospital"] = follow_valid & ~((dead_valid & death.le(landmark)) | (alive_valid & discharge.le(landmark)))
    out["cr_time_landmark24_d"] = out.cr_time.sub(1).where(out.landmark24_eligible_hospital)

    lower = pd.Series(pd.NA, index=out.index, dtype="Int64")
    upper = lower.copy()
    date_based = lower.copy()
    post_lower, post_upper = lower.copy(), lower.copy()
    source = pd.Series("unknown", index=out.index, dtype="string")
    d_lo = out.dod.dt.normalize()
    d_hi = d_lo + pd.Timedelta(days=1)
    dod_before_icu = out.dod.notna() & d_hi.le(t0)
    dod_before_live_discharge = flags.eq(0) & discharge.notna() & out.dod.notna() & d_hi.le(discharge)
    dod_disagrees_with_exact_death = death.notna() & out.dod.notna() & death.dt.normalize().ne(d_lo)
    flag(dod_before_icu, "DOD_date_before_ICU_admission")
    flag(dod_before_live_discharge, "DOD_date_before_documented_live_discharge")
    flag(dod_disagrees_with_exact_death, "DOD_date_disagrees_with_inhospital_deathtime")
    for j in out.index:
        if pd.isna(t0[j]) or negative_death[j]:
            continue
        if pd.notna(death[j]):
            v = int(t0[j] <= death[j] <= h[j])
            lower[j] = upper[j] = date_based[j] = v
            source[j] = "admissions.deathtime_exact"
            # A valid index-hospital death is not a post-discharge death.
            if dead_valid[j]:
                post_lower[j] = post_upper[j] = 0
            continue
        if pd.isna(out.dod[j]):
            if config.get("assume_missing_dod_alive_to_horizon", True) and flags[j] == 0:
                lower[j] = upper[j] = date_based[j] = 0
                post_lower[j] = post_upper[j] = 0
                source[j] = "no_recorded_DOD_within_supported_MIMIC_followup"
            continue
        if dod_before_icu[j] or dod_before_live_discharge[j]:
            continue
        lo = max(d_lo[j], t0[j])
        hi = d_hi[j]
        lower[j] = int(hi <= h[j])
        upper[j] = int(lo <= h[j])
        date_based[j] = int(t0[j].date() <= out.dod[j].date() <= h[j].date())
        source[j] = "patients.dod_date_interval"
        if flags[j] == 1:
            post_lower[j] = post_upper[j] = 0
        elif flags[j] == 0 and pd.notna(discharge[j]) and not negative_discharge[j]:
            post_lower[j] = int(lo > discharge[j] and hi <= h[j])
            post_upper[j] = int(hi > discharge[j] and lo <= h[j])
    out["mort28_all_lower"], out["mort28_all_upper"] = lower, upper
    out["mort28_all"] = lower.where(lower.eq(upper).fillna(False))
    out["mort28_all_date_based_sensitivity"] = date_based
    out["mort28_all_boundary_ambiguous"] = (lower.notna() & upper.notna() & lower.ne(upper)).fillna(False)
    out["death_after_discharge_28_lower"], out["death_after_discharge_28_upper"] = post_lower, post_upper
    out["death_after_discharge_28"] = post_lower.where(post_lower.eq(post_upper).fillna(False))
    out["death_time_source"] = source
    out["outcome_qc_reason"] = [";".join(x) for x in reasons]
    counts = pd.Series([r for group in reasons for r in group], dtype="string").value_counts().to_dict()
    qc = {"horizon_days": n_days, "time_origin": "ICU admission", "primary_endpoint": "death during index hospitalization by horizon",
          "n": len(out), "n_primary_valid": int(out.primary_outcome_valid.sum()), "n_cr_valid": int(out.cr_valid.sum()),
          "n_inhospital_deaths": int(primary.eq(1).sum()), "n_live_discharges_by_horizon": int(event.eq(2).sum()),
          "n_administratively_censored": int(event.eq(0).sum()), "n_zero_event_times": int((cr_time.eq(0) & event.isin([1, 2])).sum()),
          "n_early_inhospital_death_24h": int(out.early_inhospital_death_24h.eq(1).sum()),
          "n_early_live_hospital_discharge_24h": int(out.early_live_hospital_discharge_24h.eq(1).sum()),
          "n_landmark24_hospital_eligible": int(out.landmark24_eligible_hospital.sum()),
          "n_DOD_horizon_boundary_ambiguous": int(out.mort28_all_boundary_ambiguous.sum()),
          "issue_counts": {str(k): int(v) for k, v in counts.items()},
          "no_time_clipping_or_missing_status_filling": True,
          "all_cause_note": "Date-only DOD boundary cases retain NA with lower/upper bounds; date-based endpoint is sensitivity only.",
          "landmark_note": "Eligibility flags only; no patients removed. Follow-up still ends 28 days after original ICU admission."}
    return out, qc


def _norm_unit(unit: Any) -> str:
    if pd.isna(unit):
        return ""
    return (str(unit).strip().lower().replace("μ", "u").replace("µ", "u")
            .replace(" ", "").replace("³", "3").replace("×", "x"))


def _unit_factor(name: str, unit: str):
    """Return (factor, canonical unit), or (None, expected unit)."""
    counts = {"k/ul", "k/mcl", "10^3/ul", "10*3/ul", "x10^3/ul", "x10e3/ul", "10^9/l", "10*9/l", "x10^9/l"}
    if name in {"wbc", "platelet", "neutrophil_abs", "lymphocyte_abs", "monocyte_abs"}:
        return (1 if unit in counts else .001 if unit in {"/ul", "cells/ul", "#/ul"} else None, "10^9/L")
    if name in {"rdw", "hematocrit", "neutrophil_pct", "lymphocyte_pct", "monocyte_pct"}:
        return (1 if unit in {"%", "percent", "pct"} else None, "%")
    if name in {"albumin", "hemoglobin"}:
        return (1 if unit == "g/dl" else .1 if unit == "g/l" else None, "g/dL")
    if name == "creatinine":
        return (1 if unit == "mg/dl" else 1 / 88.4 if unit in {"umol/l", "micromol/l"} else None, "mg/dL")
    if name == "bilirubin":
        return (1 if unit == "mg/dl" else 1 / 17.104 if unit in {"umol/l", "micromol/l"} else None, "mg/dL")
    if name == "lactate":
        return (1 if unit in {"mmol/l", "meq/l"} else 1 / 9.008 if unit == "mg/dl" else None, "mmol/L")
    if name == "bun":
        return (1 if unit == "mg/dl" else 2.801 if unit == "mmol/l" else None, "mg/dL")
    if name in {"sodium", "potassium", "chloride", "bicarbonate", "anion_gap"}:
        return (1 if unit in {"mmol/l", "meq/l", "meq"} else None, "mmol/L")
    if name == "glucose":
        return (1 if unit == "mg/dl" else 18.018 if unit == "mmol/l" else None, "mg/dL")
    if name in {"calcium", "magnesium", "phosphate"}:
        conversion = {"calcium": 4.008, "magnesium": 2.4305, "phosphate": 3.0974}[name]
        return (1 if unit == "mg/dl" else conversion if unit == "mmol/l" else None, "mg/dL")
    if name in {"pt", "ptt"}:
        return (1 if unit in {"sec", "s", "seconds", "second"} else None, "s")
    if name in {"inr", "ph"}:
        return (1 if unit in {"", "units", "unit", "ratio", "inr", "ph"} else None, "unitless")
    if name in {"pao2", "po2_blood_unspecified", "pco2"}:
        return (1 if unit == "mmhg" else 7.50062 if unit == "kpa" else None, "mmHg")
    if name == "fio2_lab":
        return (1 if unit in {"%", "percent"} else 100 if unit in {"fraction", "l/l"} else None, "%")
    if name in {"bnp", "ntprobnp"}:
        return (1 if unit in {"pg/ml", "ng/l"} else None, "pg/mL")
    return None, "undefined"



def add_exposure_timing_flags(cohort):

    out = cohort.copy().reset_index(drop=True)
    _required(out, ["intime", "deathtime", "dischtime", "hospital_expire_flag",
                    "t_both_measurement_h", "t_both_available_h",
                    "landmark24_eligible_hospital"], "cohort")
    t0 = _dt(out.intime)
    death = _dt(out.deathtime)
    discharge = _dt(out.dischtime)
    status = pd.to_numeric(out.hospital_expire_flag, errors="coerce").astype(float)
    meas_h = pd.to_numeric(out.t_both_measurement_h, errors="coerce").astype(float)
    avail_h = pd.to_numeric(out.t_both_available_h, errors="coerce").astype(float)
    meas_h = meas_h.where(np.isfinite(meas_h))
    avail_h = avail_h.where(np.isfinite(avail_h))
    measurement_time = t0 + pd.to_timedelta(meas_h, unit="h")
    availability_time = t0 + pd.to_timedelta(avail_h, unit="h")
    death_ok = status.eq(1) & death.notna() & t0.notna() & death.ge(t0)
    death_ok &= discharge.isna() | death.le(discharge)
    live_ok = status.eq(0) & discharge.notna() & t0.notna() & discharge.ge(t0) & death.isna()
    if "cr_valid" in out:
        validity = out.cr_valid.astype("boolean").fillna(False)
        death_ok &= validity
        live_ok &= validity
    event = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    event.loc[death_ok] = death.loc[death_ok]
    event.loc[live_ok] = discharge.loc[live_ok]
    kind = pd.Series(pd.NA, index=out.index, dtype="string")
    kind.loc[death_ok] = "in_hospital_death"
    kind.loc[live_ok] = "live_hospital_discharge"
    out["rar_timing_reference_event"] = kind


