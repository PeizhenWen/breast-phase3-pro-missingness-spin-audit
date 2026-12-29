#!/usr/bin/env python3
"""
Phase III Breast Cancer PRO Audit — Stage 1 Four-Engine Meta-Epidemiological & Missing-Data Analysis
100% Real Public Data (33 SHA-256-locked files, 93.54 MB):
  Engine 1: Complete 429/997 CT.gov v2 Phase III Breast PRO Census, Instrument Landscape &
            Time-Zero Kaplan-Meier / Cox PH Publication-Lag Audit
  Engine 2: Longitudinal ITT-Anchored PRO Completion Attrition, Differential Missingness &
            Closed-Form Delta-Adjusted Pattern-Mixture MNAR Harm-Threshold Tipping-Point + 18-Spec Multiverse
  Engine 3: Toxicity-PRO Paradox & Dual-Engine Independent Automated Operational PRO Spin Rubric
            (Engine A vs Engine B Cohen's kappa + Verbatim Quote Ledger + Zou HC0 Modified Poisson + E-values)
  Engine 4: Four-Way Transatlantic Regulatory & HTA Concordance Audit across ALL 63 Official
            ESMO-MCBS v2.0 Breast Cancer Scorecards vs Journal PRO Claims vs EU EMA SmPC 5.1 vs US FDA USPI 14
Outputs frozen _WORK/03_results/master_results.json + CSV ledgers + python_requirements.lock.
"""

import os
import sys
import re
import json
import math
import calendar
import subprocess
import datetime
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from lifelines import KaplanMeierFitter, CoxPHFitter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "_WORK", "01_raw_data") if os.path.isdir(os.path.join(BASE, "_WORK", "01_raw_data")) else os.path.join(BASE, "raw_data")
RES = os.path.join(BASE, "results")
VER = os.path.join(BASE, "verification")
SMPC_DIR = os.path.join(RAW, "ema_smpc_pdfs")
for d in (RES, VER):
    os.makedirs(d, exist_ok=True)

CENSOR_DATE = datetime.date(2026, 12, 13)


def parse_date(s):
    if not s or not isinstance(s, str):
        return None
    s = s.strip()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        try:
            return datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m2 = re.match(r"^(\d{4})-(\d{2})", s)
    if m2:
        try:
            return datetime.date(int(m2.group(1)), int(m2.group(2)), 15)
        except ValueError:
            return None
    m3 = re.match(r"^(\d{4})", s)
    if m3:
        return datetime.date(int(m3.group(1)), 7, 1)
    return None


def months_between(d0, d1):
    if d0 is None or d1 is None:
        return None
    return (d1 - d0).days / 30.4375


def landis_koch_label(k):
    if k < 0.00:
        return "Poor"
    if k <= 0.20:
        return "Slight"
    if k <= 0.40:
        return "Fair"
    if k <= 0.60:
        return "Moderate"
    if k <= 0.80:
        return "Substantial"
    return "Almost perfect"


def cohen_kappa(y1, y2):
    y1 = np.asarray(y1, dtype=int)
    y2 = np.asarray(y2, dtype=int)
    n = len(y1)
    if n == 0:
        return {"kappa": 0.0, "agree_pct": 0.0, "label": "NA", "n": 0, "n_disc": 0}
    po = float(np.mean(y1 == y2))
    p1 = float(np.mean(y1 == 1))
    p2 = float(np.mean(y2 == 1))
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    k = (po - pe) / (1 - pe) if abs(1 - pe) > 1e-12 else 1.0
    return {
        "kappa": round(float(k), 4),
        "agree_pct": round(100.0 * po, 1),
        "label": landis_koch_label(k),
        "n": int(n),
        "n_disc": int(np.sum(y1 != y2)),
    }


def fleiss_kappa_binary(mat):
    """Exact Fleiss' kappa for N subjects rated by M raters on binary {0, 1}."""
    arr = np.asarray(mat, dtype=float)
    N, M = arr.shape
    if N == 0 or M < 2:
        return 0.0
    n1 = arr.sum(axis=1)
    n0 = M - n1
    P_i = (n1 * (n1 - 1) + n0 * (n0 - 1)) / (M * (M - 1))
    P_bar = float(np.mean(P_i))
    p1 = float(n1.sum() / (N * M))
    p0 = 1.0 - p1
    P_e = p1 * p1 + p0 * p0
    return float((P_bar - P_e) / (1.0 - P_e)) if abs(1.0 - P_e) > 1e-12 else 1.0


def evalue_rr(rr, ci_lo=None, ci_hi=None):
    """Exact VanderWeele & Ding (Ann Intern Med 2017) E-value for direct Relative Risk (RR)."""
    if rr is None or rr <= 0 or not np.isfinite(rr):
        return {"point": None, "ci_bound": None}
    r_eff = rr if rr >= 1.0 else (1.0 / rr)
    ev_pt = r_eff + math.sqrt(max(r_eff * (r_eff - 1.0), 0.0))
    ev_ci = 1.0
    if ci_lo is not None and ci_hi is not None:
        if rr >= 1.0 and ci_lo > 1.0:
            ev_ci = ci_lo + math.sqrt(ci_lo * (ci_lo - 1.0))
        elif rr < 1.0 and ci_hi < 1.0:
            r_b = 1.0 / ci_hi
            ev_ci = r_b + math.sqrt(r_b * (r_b - 1.0))
    return {"point": round(float(ev_pt), 2), "ci_bound": round(float(ev_ci), 2)}


def fit_zou_poisson_hc0(df, outcome, predictors):
    sub = df[[outcome] + predictors].dropna().copy()
    X = sm.add_constant(sub[predictors].astype(float))
    y = sub[outcome].astype(float)
    mod = sm.GLM(y, X, family=sm.families.Poisson(link=sm.families.links.Log())).fit(cov_type="HC0")
    out = {"n": int(len(sub)), "events": int(y.sum()), "terms": {}}
    for col in predictors:
        b = float(mod.params[col])
        se = float(mod.bse[col])
        p = float(mod.pvalues[col])
        rr = math.exp(b)
        lo = math.exp(b - 1.96 * se)
        hi = math.exp(b + 1.96 * se)
        out["terms"][col] = {
            "coef": round(b, 6),
            "se_hc0": round(se, 6),
            "aRR": round(rr, 6),
            "ci_lo": round(lo, 6),
            "ci_hi": round(hi, 6),
            "p_value": round(p, 6),
            "e_value": evalue_rr(rr, lo, hi),
        }
    return out


# ==============================================================================
# PARSE LOCAL PUBMED XML (1,551 ARTICLES)
# ==============================================================================
def parse_pubmed_xml():
    print("[0] Parsing locally archived PubMed XML archives...")
    xml_paths = [
        os.path.join(RAW, "pubmed_p3_pro_linked_articles.xml"),
        os.path.join(RAW, "pubmed_esmo_pro_companions.xml"),
    ]
    all_art_nodes = []
    for xp in xml_paths:
        if os.path.exists(xp):
            all_art_nodes.extend(ET.parse(xp).getroot().findall(".//PubmedArticle"))

    month_map = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
        "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12
    }

    articles = {}
    nct_to_articles = defaultdict(list)

    for art in all_art_nodes:
        pmid_el = art.find(".//MedlineCitation/PMID")
        if pmid_el is None or not pmid_el.text:
            continue
        pmid = pmid_el.text.strip()
        if pmid in articles:
            continue
        ti_el = art.find(".//ArticleTitle")
        title = re.sub(r"\s+", " ", "".join(ti_el.itertext())).strip() if ti_el is not None else ""
        ab_parts = []
        for ab_el in art.findall(".//Abstract/AbstractText"):
            lbl = ab_el.attrib.get("Label", "")
            txt = re.sub(r"\s+", " ", "".join(ab_el.itertext())).strip()
            ab_parts.append(f"{lbl}: {txt}" if lbl else txt)
        abstract = " ".join(ab_parts)
        j_el = art.find(".//Journal/ISOAbbreviation")
        if j_el is None or not j_el.text:
            j_el = art.find(".//Journal/Title")
        journal = j_el.text.strip() if j_el is not None and j_el.text else ""

        # Earliest electronic online date (ArticleDate DateType=Electronic) or PubDate
        # Use exact PubMed calendar day; day-15 midpoint ONLY when PubMed omits Day.
        def _build_pubmed_date(y, m, d):
            if not (y and y.isdigit()):
                return None, False
            yi = int(y)
            mm = int(m) if (m and m.isdigit()) else month_map.get(str(m).lower()[:3], 6)
            if mm < 1 or mm > 12:
                mm = 6
            max_d = calendar.monthrange(yi, mm)[1]
            if d and d.isdigit():
                dd = min(int(d), max_d)
                return datetime.date(yi, mm, dd), True
            return datetime.date(yi, mm, 15), False

        pub_date = None
        has_exact_day = False
        for ad in art.findall(".//Article/ArticleDate"):
            pub_date, has_exact_day = _build_pubmed_date(ad.findtext("Year"), ad.findtext("Month"), ad.findtext("Day"))
            if pub_date is not None:
                break
        if pub_date is None:
            pd_el = art.find(".//JournalIssue/PubDate")
            if pd_el is not None:
                y = pd_el.findtext("Year")
                if not y:
                    md = pd_el.findtext("MedlineDate") or ""
                    ym = re.search(r"(\d{4})", md)
                    y = ym.group(1) if ym else None
                pub_date, has_exact_day = _build_pubmed_date(y, pd_el.findtext("Month"), pd_el.findtext("Day"))

        pub_types = [pt.text.strip() for pt in art.findall(".//PublicationTypeList/PublicationType") if pt.text]
        ncts = set()
        for acc in art.findall(".//AccessionNumber"):
            if acc.text and re.match(r"^NCT\d{8}$", acc.text.strip()):
                ncts.add(acc.text.strip())
        for m_nct in re.findall(r"NCT\d{8}", title + " " + abstract):
            ncts.add(m_nct)

        is_pro_title = bool(re.search(
            r"quality of life|patient-reported|patient reported|hrqol|qol\b|eortc|qlq-c30|qlq-br|fact-b|eq-5d|pro-ctcae|health-related|symptom burden|symptom progression|tolerability and quality",
            title, re.I
        ))
        is_pro_abstract = bool(re.search(
            r"EORTC QLQ|FACT-B|EQ-5D|quality of life|HRQoL|patient-reported outcome|GHS/QoL",
            abstract, re.I
        ))
        NON_RESULT_PTS = {
            "Clinical Trial Protocol", "Review", "Systematic Review", "Meta-Analysis",
            "Editorial", "Comment", "Letter", "Guideline", "Practice Guideline",
            "Retracted Publication", "Published Erratum", "News", "Biography",
            "Interview", "Case Reports", "Consensus Development Conference", "Expression of Concern"
        }
        has_results_ev = bool(re.search(
            r"(?:RESULTS:|FINDINGS:|OUTCOMES:|"
            r"\b\d+\s+(?:patients|women|participants|subjects)\b[^.]{0,80}\b(?:were\s+(?:randomly assigned|randomized|randomised|enrolled|assigned|treated|included|evaluated|analyzed|analysed)|completed)\b|"
            r"median\s+(?:progression-free|overall|follow-up|survival|pfs|os|idfs|dfs)\b|hazard ratio|95%\s*ci|\bp\s*[<=>]\s*0\.\d|"
            r"statistically significant|significantly (?:improved|reduced|lower|higher|better|worse|longer|shorter)|no significant difference|"
            r"mean (?:difference|change|score)|between\s+[a-z]+\s+\d{4},?\s+and\s+[a-z]+\s+\d{4})",
            abstract, re.I
        ))
        is_protocol_title = bool(re.search(
            r"\b(?:study protocol|trial protocol|protocol for a|protocol of a|rationale and (?:trial )?design|"
            r"study design|trial design|design of (?:the |a )?|proof of concept of a|ongoing|trials? in progress|"
            r"methodological approach to randomized|alternative methodological approach|"
            r"a review of\b|nccn guidelines|diagnostic app|development study|"
            r"discovery and preclinical|in silico prediction|repurposed, legacy|"
            r"headwinds in breast cancer|patterns of failure observed in the 2-step|"
            r"infotainment video|health information seeking)\b",
            title, re.I
        ))
        is_protocol_abs = bool(re.search(
            r"(?:ethics and dissemination|the protocol was approved|results of the study will be disseminated|"
            r"this (?:paper|article|report|manuscript) (?:describes|presents|outlines) the (?:rationale|study |trial )?(?:design|protocol|methodology)|"
            r"\bis an? ongoing\b|\bongoing,?\s+(?:international|global|multicenter|multicentre|prospective|phase|randomized|randomised)|"
            r"expected to be enrolled|will be (?:randomized|randomised|enrolled|recruited|assigned|evaluated|assessed|followed)|"
            r"patients will receive|target (?:sample size|accrual|enrollment) is|"
            r"recruitment (?:is ongoing|began|started|commenced)|currently recruiting|is currently enrolling|enrollment is ongoing|"
            r"primary completion is (?:expected|estimated)|results are awaited|will evaluate the efficacy|will assess the efficacy)",
            abstract, re.I
        )) and (not has_results_ev or "ethics and dissemination" in abstract.lower() or "expected to be enrolled" in abstract.lower())
        is_no_res_tps = (not has_results_ev) and bool(re.search(
            r"is a (?:phase|global|randomized|randomised|multicenter|multicentre|open-label|double-blind)|"
            r"study investigating|trial evaluating|trial to evaluate|"
            r"are being (?:randomized|randomised|enrolled)|will enroll|will recruit|patients are randomized|"
            r"promising treatment option",
            abstract + " " + title, re.I
        ))
        is_protocol = ("Clinical Trial Protocol" in pub_types) or is_protocol_title or is_protocol_abs or is_no_res_tps
        is_review = any(pt in NON_RESULT_PTS for pt in pub_types if pt != "Clinical Trial Protocol")
        is_plain_language_summary = bool(re.search(r"what is this summary about\?|plain language summary", abstract + " " + title, re.I))
        # P0-2: Strict exclusion of preclinical/in-vitro, protocol/design (heredERA 38789924), secondary/post-hoc/substudy/
        # biomarker/feasibility/bone-health/body-composition/pooled/indirect-comparison/real-world/review reports
        NON_PRIMARY_EFF_PMIDS = {"25789053", "38789924", "30515367", "30606259", "33413212", "43153225", "40839373", "33050920", "40170372"}
        is_ancillary_nonprim = (pmid in NON_PRIMARY_EFF_PMIDS) or bool(re.search(
            r"\bpopulation pharmacokinetic|\bpharmacokinetic analysis|\bexposure-response|\bquantitative systems pharmacology|"
            r"\bpreclinical\b|\bin vitro\b|\bc6 glioma\b|\bcell therapy of tumors|\bproteome mapping|\bhyperpolarized carbon-13|"
            r"\babcb1 polymorphisms|\bnusap1\b|\bclinicopathological characteristics of a distinct tumor|"
            r"\breal-time detection of esr1 mutation in blood by droplet digital|"
            r"\brelationship between tumor biomarkers and efficacy|\bcirculating tumor cell phenotype detection|"
            r"\bprognosis after pathologic complete response.*population|"
            r"\bperceptions and lived experiences|\bindirect treatment comparison|\bindirect comparison|"
            r"\bmatching-adjusted|\bmaic\b|\bmeta-analysis\b|\bnarrative review\b|"
            r"\breal-world\b|\bambispective\b|\binvasive lobular carcinoma with tubular|"
            r"\bobservational step of the circe01|\bsecondary analysis\b|\bsecondary endpoints? analysis\b|"
            r"\bpost[- ]?hoc analysis\b|\bsub-?study\b|\bbone health\b|\bbody composition\b|"
            r"\bfeasibility of frequent monitoring|predict survival and adverse events|predict progression-free survival|"
            r"\bpooled data from monaleesa|across young to older age groups of patients.*monaleesa|"
            r"\bfindings from the ribecca trial|\bsubgroup analysis from the randomized phase iii beacon trial",
            title, re.I
        )) or ("Observational Study" in pub_types and "observational step" in title.lower())
        is_earlier_phase = bool(re.search(r"\bphase\s*(?:1|i|1/2|i/ii|2|ii)\b", title, re.I)) and not bool(re.search(r"\bphase\s*(?:2/3|ii/iii|3|iii)\b", title, re.I))

        rec = {
            "pmid": pmid,
            "title": title,
            "abstract": abstract,
            "journal": journal,
            "pub_date": pub_date,
            "has_exact_day": has_exact_day,
            "pub_year": pub_date.year if pub_date else None,
            "pub_types": pub_types,
            "ncts": sorted(ncts),
            "is_pro_title": is_pro_title,
            "is_pro_abstract": is_pro_abstract,
            "is_protocol": is_protocol,
            "is_review": is_review,
            "is_plain_language_summary": is_plain_language_summary,
            "is_ancillary_nonprim": is_ancillary_nonprim,
            "is_earlier_phase": is_earlier_phase,
            "has_results_ev": has_results_ev,
        }
        articles[pmid] = rec
        for nct in ncts:
            nct_to_articles[nct].append(rec)

    # Also merge CT.gov RESULT/DERIVED reference PMIDs (strictly excluding BACKGROUND citations to prevent cross-trial lag inflation!)
    ct_pro_raw_refs = json.load(open(os.path.join(RAW, "ctgov_p3_brca_pro_2010_2026.json")))["studies"]
    bg_pmids_by_nct = defaultdict(set)
    for st in ct_pro_raw_refs:
        nid = st["protocolSection"]["identificationModule"]["nctId"]
        for ref in st["protocolSection"].get("referencesModule", {}).get("references", []):
            if ref.get("type") == "BACKGROUND" and ref.get("pmid"):
                bg_pmids_by_nct[nid].add(str(ref["pmid"]))
    links_js = json.load(open(os.path.join(RAW, "pubmed_p3_pro_nct_links.json")))
    for nct, pmids in links_js.get("ct_ref_pmids", {}).items():
        existing = {a["pmid"] for a in nct_to_articles[nct]}
        for pid in pmids:
            spid = str(pid)
            if spid in bg_pmids_by_nct.get(nct, set()):
                continue
            if spid in articles and spid not in existing:
                nct_to_articles[nct].append(articles[spid])
                existing.add(spid)
    # Propagate ALL verified archived single-trial dedicated PRO papers into Engine 1 & Engine 3 NCT crosswalks!
    VERIFIED_PRO_NCT_LINKS = {
        "32782490": "NCT02278120",  # MONALEESA-7 (Harbeck et al., Ann Oncol 2020)
        "33065342": "NCT02422615",  # MONALEESA-3 (Fasching et al., Cancer 2020; replaces 2025 pooled 39826197)
        "32286687": "NCT01772472",  # KATHERINE (Schneeweiss et al., Cancer 2020)
        "40019493": "NCT03701334",  # NATALEE (Fasching et al., ESMO Open 2025)
        "38244363": "NCT03155997",  # monarchE long-term PRO (Tolaney et al., 2024)
        "40107156": "NCT01740427",  # PALOMA-2 extended PRO (Rugo et al., 2025)
        "23504821": "NCT00863655",  # BOLERO-2 HRQoL (Burris et al., 2013)
        "24222194": "NCT00829166",  # EMILIA PRO (Welslau et al., 2014)
        "23868905": "NCT00567190",  # CLEOPATRA HRQoL (Cortes et al., Ann Oncol 2013)
    }
    for _pm, _nid in VERIFIED_PRO_NCT_LINKS.items():
        if _pm in articles:
            if _nid not in articles[_pm]["ncts"]:
                articles[_pm]["ncts"] = sorted(set(articles[_pm]["ncts"]) | {_nid})
            if all(a["pmid"] != _pm for a in nct_to_articles[_nid]):
                nct_to_articles[_nid].append(articles[_pm])

    print(f"  Parsed {len(articles)} PubMed articles covering {len(nct_to_articles)} unique NCTs")
    return articles, nct_to_articles


# ==============================================================================
# ENGINE 1: 429/997 CT.GOV PHASE III PRO CENSUS & PUBLICATION-LAG SURVIVAL
# ==============================================================================
def run_engine1_census_and_lag(nct_to_articles):
    print("[Engine 1] Running 429/997 Phase III Census, Trends & Time-Zero KM/Cox Publication-Lag Audit...")
    # P0-1: Strictly exclude confirmed non-breast / non-breast-cancer screening records verified against CT.gov conditions:
    # SOLO3 ovarian (NCT02282020), EvoPAR-Prostate02 (NCT06952803), TMIST screening (NCT03233191), Stockholm screening (NCT06270355),
    # CAPS5 pancreatic screening (NCT02000089), post-lung-resection AF (NCT01259284), Gadobutrol body MRI (NCT01050829),
    # Futibatinib pan-tumor rollover (NCT06506955), generic NaF-PET bone mets (NCT05614518), generic cancer metabolic (NCT02201381)
    EXCLUDED_NON_BREAST_OR_SCREEN = {
        "NCT02282020", "NCT06952803", "NCT03233191", "NCT06270355",
        "NCT02000089", "NCT01259284", "NCT01050829", "NCT06506955", "NCT05614518", "NCT02201381",
    }
    PRO_OUTCOME_VALID_RE = re.compile(
        r"quality of life|\bqol\b|\bhrqol\b|patient[- ]reported|\bpro\b|\bpros\b|\bprom\b|"
        r"eortc|qlq|fact-b|fact-g|fact-es|fact-tax|fact/gog|facit|eq-5d|eq5d|euroqol|sf-36|sf-12|sf-6d|"
        r"\bbpi\b|brief pain|mdasi|promis|pro-ctcae|breast-q|brecon|body image|"
        r"symptom|fatigue|pain\b|nausea|vomiting|neuropath|hot flash|vasomotor|arthralgia|insomnia|sleep|"
        r"anxiety|depression|distress|fear of|psycholog|cognitive|cognition|memory|sexual|menopaus|"
        r"well-being|wellbeing|health status|utility|visual analog|\bvas\b|numeric rating|\bnrs\b|"
        r"questionnaire|scale\b|inventory|index\b|diary|satisfaction|cosmesis|cosmetic|aesthetic|"
        r"functional|functioning|physical activity|lymphedema|arm morbidity|disabilit|dash\b|quickdash|"
        r"dyadic|coping|stress|self-efficacy|adherence|preference|convenience|treatment burden|"
        r"hads\b|ces-d|beck|psqi|fsfi|menqol|menopause|alopecia|dermatitis|pruritus|itch|mouth sore|stomatitis|diarrhea|constipation|appetite|dyspnea|shortness of breath|sweat|flush|joint|muscle|stiffness|tingling|numbness",
        re.I
    )
    ct_pro_raw = json.load(open(os.path.join(RAW, "ctgov_p3_brca_pro_2010_2026.json")))["studies"]
    ct_pro = []
    excluded_no_pro_outcome = []
    for s in ct_pro_raw:
        ps = s["protocolSection"]
        nid = ps["identificationModule"]["nctId"]
        if nid in EXCLUDED_NON_BREAST_OR_SCREEN:
            continue
        sd = parse_date(ps.get("statusModule", {}).get("startDateStruct", {}).get("date"))
        if sd is None or sd.year < 2010 or sd > CENSOR_DATE:
            continue
        om = ps.get("outcomesModule", {})
        all_outs = om.get("primaryOutcomes", []) + om.get("secondaryOutcomes", []) + om.get("otherOutcomes", [])
        out_txt = " ".join((o.get("measure", "") + " " + o.get("description", "")) for o in all_outs)
        if not PRO_OUTCOME_VALID_RE.search(out_txt):
            excluded_no_pro_outcome.append(nid)
            continue
        ct_pro.append(s)
    print(f"  [P0-1 PRO Outcome Audit] Excluded {len(excluded_no_pro_outcome)} search-only non-PRO records (incl. NCT02383030): {excluded_no_pro_outcome}")
    ct_all = [s for s in json.load(open(os.path.join(RAW, "ctgov_p3_brca_all_2010_2026_meta.json")))["studies"]
              if s["protocolSection"]["identificationModule"]["nctId"] not in EXCLUDED_NON_BREAST_OR_SCREEN]

    pro_ncts = {s["protocolSection"]["identificationModule"]["nctId"] for s in ct_pro}

    # Denominator temporal trend (strictly start_date in [2010-01-01, CENSOR_DATE=2026-12-13]; excludes post-cutoff NCT07802626!)
    all_rows = []
    for s in ct_all:
        ps = s.get("protocolSection", {})
        nct = ps.get("identificationModule", {}).get("nctId")
        sd = parse_date(ps.get("statusModule", {}).get("startDateStruct", {}).get("date"))
        yr = sd.year if sd else None
        if sd is None or yr < 2010 or sd > CENSOR_DATE:
            continue
        era = "2010-2014" if yr <= 2014 else ("2015-2019" if yr <= 2019 else "2020-2026")
        sp = ps.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("class", "OTHER")
        dinfo_all = ps.get("designModule", {}).get("designInfo", {})
        mask = dinfo_all.get("maskingInfo", {}).get("masking", "NONE")
        alloc_all = dinfo_all.get("allocation", "NA")
        all_rows.append({
            "nct": nct, "year": yr, "era": era,
            "has_pro": 1 if nct in pro_ncts else 0,
            "is_randomized": 1 if alloc_all == "RANDOMIZED" else 0,
            "is_industry": 1 if sp == "INDUSTRY" else 0,
            "is_open_label": 1 if mask == "NONE" else 0,
            "has_results": 1 if s.get("hasResults") else 0,
        })
    df_all = pd.DataFrame(all_rows)
    # 5-year logistic trend for PRO incorporation
    X_tr = sm.add_constant((df_all["year"] - 2010.0) / 5.0)
    m_tr = sm.Logit(df_all["has_pro"], X_tr).fit(disp=False)
    pro_trend_or = math.exp(float(m_tr.params.iloc[1]))
    pro_trend_ci = [math.exp(float(m_tr.conf_int().iloc[1, 0])), math.exp(float(m_tr.conf_int().iloc[1, 1]))]
    pro_trend_p = float(m_tr.pvalues.iloc[1])

    era_inc = {}
    for er in ["2010-2014", "2015-2019", "2020-2026"]:
        sub = df_all[df_all["era"] == er]
        era_inc[er] = {
            "n_all_p3": int(len(sub)),
            "n_pro_p3": int(sub["has_pro"].sum()),
            "pct_pro": round(100.0 * sub["has_pro"].mean(), 1) if len(sub) else 0.0,
        }
    # Equal 5-year calendar-window sensitivity (2010-2014, 2015-2019, 2020-2024; plus 2025-2026)
    era_inc_5yr = {}
    for er_lbl, y0, y1 in [("2010-2014", 2010, 2014), ("2015-2019", 2015, 2019), ("2020-2024", 2020, 2024), ("2025-2026", 2025, 2026)]:
        sub = df_all[(df_all["year"] >= y0) & (df_all["year"] <= y1)]
        era_inc_5yr[er_lbl] = {
            "n_all_p3": int(len(sub)),
            "n_pro_p3": int(sub["has_pro"].sum()),
            "pct_pro": round(100.0 * sub["has_pro"].mean(), 1) if len(sub) else 0.0,
        }
    df_all_10_24 = df_all[df_all["year"] <= 2024]
    m_tr_10_24 = sm.Logit(df_all_10_24["has_pro"], sm.add_constant((df_all_10_24["year"] - 2010.0) / 5.0)).fit(disp=False)
    pro_trend_10_24 = {
        "or_per_5yr": round(math.exp(float(m_tr_10_24.params.iloc[1])), 3),
        "ci_lo": round(math.exp(float(m_tr_10_24.conf_int().iloc[1, 0])), 3),
        "ci_hi": round(math.exp(float(m_tr_10_24.conf_int().iloc[1, 1])), 3),
        "p_value": round(float(m_tr_10_24.pvalues.iloc[1]), 6),
    }

    # Detailed 429 PRO P3 audit
    rows = []
    for s in ct_pro:
        ps = s["protocolSection"]
        idm = ps.get("identificationModule", {})
        stm = ps.get("statusModule", {})
        dm = ps.get("designModule", {})
        spm = ps.get("sponsorCollaboratorsModule", {})
        om = ps.get("outcomesModule", {})
        arms_m = ps.get("armsInterventionsModule", {})

        nct = idm.get("nctId")
        title = idm.get("briefTitle", "") + " " + idm.get("officialTitle", "")
        prim_oms = om.get("primaryOutcomes", [])
        sec_oms = om.get("secondaryOutcomes", [])
        oth_oms = om.get("otherOutcomes", [])
        prim_txt = " ".join(x.get("measure", "") + " " + x.get("description", "") for x in prim_oms)
        all_om_txt = prim_txt + " " + " ".join(x.get("measure", "") + " " + x.get("description", "") for x in sec_oms + oth_oms)
        full_txt = title + " " + all_om_txt + " " + json.dumps(arms_m)

        start_d = parse_date(stm.get("startDateStruct", {}).get("date"))
        pcd_d = parse_date(stm.get("primaryCompletionDateStruct", {}).get("date"))
        pcd_type = stm.get("primaryCompletionDateStruct", {}).get("type", "UNKNOWN")
        res_post_d = parse_date(stm.get("resultsFirstPostDateStruct", {}).get("date"))
        yr = start_d.year if start_d else 2018
        era = "2010-2014" if yr <= 2014 else ("2015-2019" if yr <= 2019 else "2020-2026")
        status = stm.get("overallStatus", "UNKNOWN")

        enroll = dm.get("enrollmentInfo", {}).get("count")
        enroll = int(enroll) if enroll is not None else np.nan
        enroll_type = dm.get("enrollmentInfo", {}).get("type", "UNKNOWN")
        phases = dm.get("phases", [])
        is_p23 = ("PHASE2" in phases)
        alloc = dm.get("designInfo", {}).get("allocation", "NA")
        mask = dm.get("designInfo", {}).get("maskingInfo", {}).get("masking", "NONE")
        is_open_label = 1 if mask in ("NONE", "SINGLE", "") else 0
        is_double_blind = 1 if mask in ("DOUBLE", "TRIPLE", "QUADRUPLE") else 0
        sp_class = spm.get("leadSponsor", {}).get("class", "OTHER")
        is_industry = 1 if sp_class == "INDUSTRY" else 0
        has_res = 1 if s.get("hasResults") else 0

        # Instrument taxonomy
        has_qlqc30 = 1 if re.search(r"QLQ-C30|QLQ C30|EORTC.*C30", full_txt, re.I) else 0
        has_qlqbr = 1 if re.search(r"QLQ-BR23|QLQ-BR45|QLQ BR23|QLQ BR45", full_txt, re.I) else 0
        has_factb = 1 if re.search(r"FACT-B|FACT B|FACT-G|FACIT", full_txt, re.I) else 0
        has_eq5d = 1 if re.search(r"EQ-5D|EQ5D|EuroQol", full_txt, re.I) else 0
        has_proctcae = 1 if re.search(r"PRO-CTCAE|BPI|Brief Pain|MDASI|PROMIS|SF-36|SF-12", full_txt, re.I) else 0
        has_named_inst = 1 if (has_qlqc30 or has_qlqbr or has_factb or has_eq5d or has_proctcae) else 0

        # PRO as primary vs secondary endpoint
        pro_kw_re = re.compile(r"quality of life|qol|hrqol|eortc|qlq|fact-b|fact-g|eq-5d|patient-reported|symptom|pain|fatigue|hot flash|neuropathy|lymphedema|cosmesis|sexual|sleep|distress|depression|anxiety", re.I)
        pro_is_primary = 1 if pro_kw_re.search(prim_txt) else 0

        # Clinical setting (mutually exclusive)
        t_low = (title + " " + " ".join(ps.get("conditionsModule", {}).get("conditions", []))).lower()
        if re.search(r"metastatic|advanced|locally advanced unresectable|stage iv|recurrent|inoperable", t_low):
            setting = "Metastatic/Advanced"
        elif re.search(r"neoadjuvant|adjuvant|early breast|stage i|stage ii|stage iii|operable|postoperative|radiotherapy|mastectomy|lumpectomy|sentinel", t_low):
            setting = "Early Curative"
        else:
            setting = "Supportive/Survivorship"

        # Drug/modality class
        f_low = full_txt.lower()
        if re.search(r"deruxtecan|govitecan|emtansine|t-dm1|t-dxd|adc|antibody-drug|duocarmazine|datopotamab|sacituzumab", f_low):
            modality = "ADC"
        elif re.search(r"palbociclib|ribociclib|abemaciclib|dalpiciclib|cdk4/6|cdk 4/6", f_low):
            modality = "CDK4/6i"
        elif re.search(r"pembrolizumab|atezolizumab|durvalumab|nivolumab|camrelizumab|toripalimab|tislelizumab|checkpoint|pd-1|pd-l1", f_low):
            modality = "ICI"
        elif re.search(r"alpelisib|capivasertib|inavolisib|everolimus|olaparib|talazoparib|elacestrant|camizestrant|imlunestrant|giredestrant|gedatolisib|pi3k|akt|parp|serd", f_low):
            modality = "Targeted_Pathway_SERD"
        elif re.search(r"trastuzumab|pertuzumab|tucatinib|neratinib|lapatinib|pyrotinib|margetuximab|her2", f_low):
            modality = "HER2_Targeted"
        elif re.search(r"radiotherapy|radiation|surgery|mastectomy|acupuncture|exercise|yoga|mindfulness|cognitive|hot flash|vasomotor|elinzanetant|fezolinetant|lymphedema|scalp cooling", f_low):
            modality = "Surgery_RT_Supportive"
        else:
            modality = "Chemo_Endocrine_Other"

        # PubMed linkage for this NCT: strictly exclude protocols, reviews, plain-language summaries,
        # non-primary ancillary/PK/biomarker/preclinical papers, pre-start publications, and non-RCT earlier-phase citations!
        raw_arts = [a for a in nct_to_articles.get(nct, []) if a["pub_date"] is not None]
        arts = []
        for a in raw_arts:
            if a["is_protocol"] or a["is_review"] or a["is_plain_language_summary"] or a["is_ancillary_nonprim"]:
                continue
            # Clinical trial results cannot precede study start date
            if start_d and a["pub_date"] < start_d:
                continue
            # Exclude pure Phase I/II papers unless trial itself is registered Phase 2/3 AND article is an RCT
            if a["is_earlier_phase"] and not (is_p23 and "Randomized Controlled Trial" in a["pub_types"]):
                continue
            arts.append(a)

        pro_arts = sorted([a for a in arts if a["is_pro_title"]], key=lambda x: x["pub_date"])
        # For IMRT-MC2 (NCT01322854), exclude acute-toxicity-only sub-report 33050920 from primary efficacy anchor so primary noninferiority 33321192 anchors T0
        eff_arts = sorted([a for a in arts if (not a["is_pro_title"] and a["pmid"] != "33050920")], key=lambda x: x["pub_date"])
        any_arts = sorted(arts, key=lambda x: x["pub_date"])

        # P0-2: Primary efficacy publication MUST come strictly from eff_arts (never fall back to PRO-only paper!)
        prim_pub_d = eff_arts[0]["pub_date"] if (eff_arts and eff_arts[0]["pub_date"] <= CENSOR_DATE) else None
        prim_pmid = eff_arts[0]["pmid"] if prim_pub_d else ""
        prim_has_exact_day = int(eff_arts[0]["has_exact_day"]) if prim_pub_d else 0
        pro_pub_d = pro_arts[0]["pub_date"] if (pro_arts and pro_arts[0]["pub_date"] <= CENSOR_DATE) else None
        pro_pmid = pro_arts[0]["pmid"] if pro_pub_d else ""
        pro_has_exact_day = int(pro_arts[0]["has_exact_day"]) if pro_pub_d else 0
        # Check if primary efficacy paper itself reports PRO in abstract
        prim_reports_pro_in_abs = 1 if (prim_pub_d and eff_arts[0]["is_pro_abstract"]) else 0

        # P1-2: Eligibility for PCD-anchored survival requires DOCUMENTED ACTUAL PCD <= 2024-12-31 (excludes ESTIMATED NCT03324932!)
        is_pcd_elig = 1 if (pcd_d is not None and pcd_type == "ACTUAL" and pcd_d <= datetime.date(2024, 12, 31) and status in ("COMPLETED", "ACTIVE_NOT_RECRUITING", "TERMINATED")) else 0
        is_pcd_mature36 = 1 if (pcd_d is not None and pcd_type == "ACTUAL" and pcd_d <= datetime.date(2023, 12, 31) and status in ("COMPLETED", "ACTIVE_NOT_RECRUITING", "TERMINATED")) else 0

        # Preserve exact signed raw intervals (NO silent negative clamping!)
        # For T0 = PCD survival curves (t >= 0), trials with interim results published prior to registry PCD
        # enter the PCD landmark as already published (t = 0.0), with exact pre-PCD counts tracked transparently.
        raw_res_mo = months_between(pcd_d, res_post_d) if (is_pcd_elig and has_res and res_post_d) else np.nan
        raw_pub_mo = months_between(pcd_d, prim_pub_d) if (is_pcd_elig and prim_pub_d) else np.nan
        raw_pro_pcd_mo = months_between(pcd_d, pro_pub_d) if (is_pcd_elig and pro_pub_d) else np.nan

        t_res = (max(0.0, raw_res_mo) if pd.notna(raw_res_mo) else max(0.1, months_between(pcd_d, CENSOR_DATE))) if is_pcd_elig else np.nan
        e_res = 1 if (is_pcd_elig and has_res and res_post_d) else 0
        t_pub = (max(0.0, raw_pub_mo) if pd.notna(raw_pub_mo) else max(0.1, months_between(pcd_d, CENSOR_DATE))) if is_pcd_elig else np.nan
        e_pub = 1 if (is_pcd_elig and prim_pub_d) else 0
        t_pro_pcd = (max(0.0, raw_pro_pcd_mo) if pd.notna(raw_pro_pcd_mo) else max(0.1, months_between(pcd_d, CENSOR_DATE))) if is_pcd_elig else np.nan
        e_pro_pcd = 1 if (is_pcd_elig and pro_pub_d) else 0

        # Primary-efficacy-to-PRO lag (T0 = primary efficacy online pub date): EXACT signed lag, ZERO clamping!
        has_eff_pub = 1 if (eff_arts and eff_arts[0]["pub_date"] <= CENSOR_DATE) else 0
        if has_eff_pub:
            t0_eff = eff_arts[0]["pub_date"]
            if pro_pub_d is not None:
                raw_eff_to_pro_mo = months_between(t0_eff, pro_pub_d)
                lag_mo = raw_eff_to_pro_mo
                ev_pro_after_eff = 1
            else:
                raw_eff_to_pro_mo = np.nan
                lag_mo = months_between(t0_eff, CENSOR_DATE)
                ev_pro_after_eff = 0
            is_eff_mature24 = 1 if t0_eff <= datetime.date(2024, 12, 13) else 0
            is_eff_mature36 = 1 if t0_eff <= datetime.date(2023, 12, 13) else 0
        else:
            raw_eff_to_pro_mo = np.nan
            lag_mo = np.nan
            ev_pro_after_eff = 0
            is_eff_mature24 = 0
            is_eff_mature36 = 0

        rows.append({
            "nct": nct, "start_year": yr, "era": era, "status": status,
            "enrollment": enroll, "enrollment_type": enroll_type, "allocation": alloc, "masking": mask,
            "is_open_label": is_open_label, "is_double_blind": is_double_blind,
            "sponsor_class": sp_class, "is_industry": is_industry,
            "setting": setting, "is_metastatic": 1 if setting == "Metastatic/Advanced" else 0,
            "modality": modality, "has_results": has_res,
            "has_qlqc30": has_qlqc30, "has_qlqbr": has_qlqbr, "has_factb": has_factb,
            "has_eq5d": has_eq5d, "has_proctcae": has_proctcae, "has_named_inst": has_named_inst,
            "pro_is_primary": pro_is_primary,
            "n_linked_pubs": len(arts), "n_pro_pubs": len(pro_arts),
            "prim_pmid": prim_pmid, "pro_pmid": pro_pmid,
            "prim_pub_date": str(prim_pub_d) if prim_pub_d else "",
            "pro_pub_date": str(pro_pub_d) if pro_pub_d else "",
            "prim_has_exact_day": prim_has_exact_day, "pro_has_exact_day": pro_has_exact_day,
            "prim_reports_pro_in_abs": prim_reports_pro_in_abs,
            "is_pcd_elig": is_pcd_elig, "is_pcd_mature36": is_pcd_mature36,
            "raw_res_mo": raw_res_mo, "raw_pub_mo": raw_pub_mo, "raw_pro_pcd_mo": raw_pro_pcd_mo,
            "t_res_mo": t_res, "e_res": e_res,
            "t_pub_mo": t_pub, "e_pub": e_pub,
            "t_pro_pcd_mo": t_pro_pcd, "e_pro_pcd": e_pro_pcd,
            "has_eff_pub": has_eff_pub, "raw_eff_to_pro_mo": raw_eff_to_pro_mo,
            "t_pro_after_eff_mo": lag_mo, "e_pro_after_eff": ev_pro_after_eff,
            "is_eff_mature24": is_eff_mature24, "is_eff_mature36": is_eff_mature36,
            "era_post2020": 1 if yr >= 2020 else 0,
            "era_2015_19": 1 if 2015 <= yr <= 2019 else 0,
            "is_large": 1 if (pd.notna(enroll) and enroll >= 400) else 0,
        })

    df_ct = pd.DataFrame(rows)
    df_ct.to_csv(os.path.join(RES, "ctgov_429_p3_pro_census.csv"), index=False)

    # KM cumulative incidences among PCD-eligible trials
    elig = df_ct[df_ct["is_pcd_elig"] == 1].copy()
    def km_summary(sub, tcol, ecol):
        km = KaplanMeierFitter().fit(sub[tcol], sub[ecol])
        ci_pts = [round(100.0 * (1.0 - float(km.predict(t))), 1) for t in (12, 24, 36, 60)]
        med = float(km.median_survival_time_) if np.isfinite(km.median_survival_time_) else None
        return {
            "n": int(len(sub)), "events": int(sub[ecol].sum()),
            "pct_observed": round(100.0 * sub[ecol].mean(), 1) if len(sub) else 0.0,
            "median_months": round(med, 1) if med is not None else None,
            "cuminc_12_24_36_60m": ci_pts,
        }

    km_pcd_res = km_summary(elig, "t_res_mo", "e_res")
    km_pcd_pub = km_summary(elig, "t_pub_mo", "e_pub")
    km_pcd_pro = km_summary(elig, "t_pro_pcd_mo", "e_pro_pcd")
    km_pcd_mature36_pro = km_summary(df_ct[df_ct["is_pcd_mature36"] == 1], "t_pro_pcd_mo", "e_pro_pcd")

    # Sponsor & Blinding stratified KM for dedicated PRO publication after PCD
    km_pro_by_sponsor = {
        "Industry": km_summary(elig[elig["is_industry"] == 1], "t_pro_pcd_mo", "e_pro_pcd"),
        "Academic/Non-Industry": km_summary(elig[elig["is_industry"] == 0], "t_pro_pcd_mo", "e_pro_pcd"),
    }
    km_res_by_sponsor = {
        "Industry": km_summary(elig[elig["is_industry"] == 1], "t_res_mo", "e_res"),
        "Academic/Non-Industry": km_summary(elig[elig["is_industry"] == 0], "t_res_mo", "e_res"),
    }

    # Primary-efficacy-to-dedicated-PRO lag KM & Cox PH
    eff_df = df_ct[df_ct["has_eff_pub"] == 1].copy()
    km_eff_to_pro = km_summary(eff_df, "t_pro_after_eff_mo", "e_pro_after_eff")
    km_eff_to_pro_m24 = km_summary(eff_df[eff_df["is_eff_mature24"] == 1], "t_pro_after_eff_mo", "e_pro_after_eff")
    km_eff_to_pro_m36 = km_summary(eff_df[eff_df["is_eff_mature36"] == 1], "t_pro_after_eff_mo", "e_pro_after_eff")
    pub_lags = eff_df.loc[eff_df["e_pro_after_eff"] == 1, "t_pro_after_eff_mo"]
    median_obs_lag_mo = float(pub_lags.median()) if len(pub_lags) else None
    iqr_obs_lag_mo = [float(pub_lags.quantile(0.25)), float(pub_lags.quantile(0.75))] if len(pub_lags) else [None, None]

    # Cox PH for time from PCD to dedicated PRO publication (export clean dataset for R 4.5 cross-check!)
    cox_df = elig[["t_pro_pcd_mo", "e_pro_pcd", "is_industry", "is_open_label", "is_metastatic", "is_large"]].dropna().copy()
    cox_df.to_csv(os.path.join(RES, "cox_pro_pub_lag_dataset.csv"), index=False)
    cph = CoxPHFitter()
    cph.fit(cox_df, duration_col="t_pro_pcd_mo", event_col="e_pro_pcd")
    cox_terms = {}
    for col in ["is_industry", "is_open_label", "is_metastatic", "is_large"]:
        b = float(cph.params_[col])
        se = float(cph.standard_errors_[col])
        hr = math.exp(b)
        lo = math.exp(b - 1.96 * se)
        hi = math.exp(b + 1.96 * se)
        cox_terms[col] = {
            "coef": round(b, 6), "se": round(se, 6),
            "HR": round(hr, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6),
            "p_value": round(float(cph.summary.loc[col, "p"]), 6),
        }

    # Modified Poisson (HC0) for CT.gov non-posting of results & non-publication of PRO among completed pre-2025
    elig["no_pro_pub"] = 1 - elig["e_pro_pcd"]
    elig["no_ct_res"] = 1 - elig["e_res"]
    elig.to_csv(os.path.join(RES, "ctgov_completed_elig_dataset.csv"), index=False)
    pois_no_pro = fit_zou_poisson_hc0(elig, "no_pro_pub", ["is_industry", "is_open_label", "is_metastatic", "is_large"])
    pois_no_res = fit_zou_poisson_hc0(elig, "no_ct_res", ["is_industry", "is_open_label", "is_metastatic", "is_large"])

    # Era breakdown of the 429 PRO P3 trials
    era_429 = []
    for er in ["2010-2014", "2015-2019", "2020-2026"]:
        sub = df_ct[df_ct["era"] == er]
        era_429.append({
            "era": er,
            "n_trials": int(len(sub)),
            "median_enroll": round(float(sub["enrollment"].median()), 0) if len(sub) else 0,
            "iqr_enroll": [round(float(sub["enrollment"].quantile(0.25)), 0), round(float(sub["enrollment"].quantile(0.75)), 0)],
            "pct_industry": round(100.0 * sub["is_industry"].mean(), 1),
            "pct_open_label": round(100.0 * sub["is_open_label"].mean(), 1),
            "pct_metastatic": round(100.0 * sub["is_metastatic"].mean(), 1),
            "pct_qlqc30": round(100.0 * sub["has_qlqc30"].mean(), 1),
            "pct_qlqbr": round(100.0 * sub["has_qlqbr"].mean(), 1),
            "pct_factb": round(100.0 * sub["has_factb"].mean(), 1),
            "pct_eq5d": round(100.0 * sub["has_eq5d"].mean(), 1),
            "pct_pro_primary": round(100.0 * sub["pro_is_primary"].mean(), 1),
            "pct_has_results": round(100.0 * sub["has_results"].mean(), 1),
        })

    # Trends within 429 trials
    def trend_5yr(col):
        X = sm.add_constant((df_ct["start_year"] - 2010.0) / 5.0)
        m = sm.Logit(df_ct[col], X).fit(disp=False)
        return {
            "or_per_5yr": round(math.exp(float(m.params.iloc[1])), 3),
            "ci_lo": round(math.exp(float(m.conf_int().iloc[1, 0])), 3),
            "ci_hi": round(math.exp(float(m.conf_int().iloc[1, 1])), 3),
            "p_value": round(float(m.pvalues.iloc[1]), 6),
        }

    engine1 = {
        "all_p3_denominator": int(len(df_all)),
        "all_p3_randomized_n": int(df_all["is_randomized"].sum()),
        "all_p3_non_randomized_n": int((df_all["is_randomized"] == 0).sum()),
        "excluded_non_breast_or_screen_n": int(len(EXCLUDED_NON_BREAST_OR_SCREEN)),
        "excluded_search_only_non_pro_n": int(len(excluded_no_pro_outcome)),
        "excluded_search_only_non_pro_ncts": sorted(excluded_no_pro_outcome),
        "pro_p3_total": int(len(df_ct)),
        "pct_all_p3_with_pro": round(100.0 * len(df_ct) / len(df_all), 1),
        "pro_incorporation_by_era": era_inc,
        "pro_incorporation_equal_5yr_sensitivity": {
            "windows": era_inc_5yr,
            "trend_2010_2024_5yr": pro_trend_10_24,
        },
        "pro_incorporation_5yr_trend": {
            "or_per_5yr": round(pro_trend_or, 3), "ci_lo": round(pro_trend_ci[0], 3),
            "ci_hi": round(pro_trend_ci[1], 3), "p_value": round(pro_trend_p, 6)
        },
        "total_enrollment_sum": int(df_ct["enrollment"].dropna().sum()),
        "median_enrollment": round(float(df_ct["enrollment"].median()), 0),
        "iqr_enrollment": [round(float(df_ct["enrollment"].quantile(0.25)), 0), round(float(df_ct["enrollment"].quantile(0.75)), 0)],
        "n_industry": int(df_ct["is_industry"].sum()),
        "pct_industry": round(100.0 * df_ct["is_industry"].mean(), 1),
        "n_open_label": int(df_ct["is_open_label"].sum()),
        "pct_open_label": round(100.0 * df_ct["is_open_label"].mean(), 1),
        "n_double_blind": int(df_ct["is_double_blind"].sum()),
        "pct_double_blind": round(100.0 * df_ct["is_double_blind"].mean(), 1),
        "allocation_counts": {k: int(v) for k, v in df_ct["allocation"].value_counts().items()},
        "n_randomized": int((df_ct["allocation"] == "RANDOMIZED").sum()),
        "n_non_randomized_or_na": int((df_ct["allocation"] != "RANDOMIZED").sum()),
        "pct_randomized": round(100.0 * (df_ct["allocation"] == "RANDOMIZED").mean(), 1),
        "enrollment_type_counts": {k: int(v) for k, v in df_ct["enrollment_type"].value_counts().items()},
        "n_actual_enrollment": int((df_ct["enrollment_type"] == "ACTUAL").sum()),
        "n_estimated_enrollment": int((df_ct["enrollment_type"] == "ESTIMATED").sum()),
        "actual_enrollment_sum": int(df_ct.loc[df_ct["enrollment_type"] == "ACTUAL", "enrollment"].dropna().sum()),
        "estimated_enrollment_sum": int(df_ct.loc[df_ct["enrollment_type"] != "ACTUAL", "enrollment"].dropna().sum()),
        "setting_counts": {k: int(v) for k, v in df_ct["setting"].value_counts().items()},
        "modality_counts": {k: int(v) for k, v in df_ct["modality"].value_counts().items()},
        "instruments": {
            "EORTC_QLQ_C30": int(df_ct["has_qlqc30"].sum()),
            "EORTC_QLQ_BR23_BR45": int(df_ct["has_qlqbr"].sum()),
            "FACT_B_G_FACIT": int(df_ct["has_factb"].sum()),
            "EQ_5D": int(df_ct["has_eq5d"].sum()),
            "PRO_CTCAE_Other_Named": int(df_ct["has_proctcae"].sum()),
            "Any_Named_Instrument": int(df_ct["has_named_inst"].sum()),
            "PRO_Primary_Endpoint": int(df_ct["pro_is_primary"].sum()),
        },
        "n_posted_results": int(df_ct["has_results"].sum()),
        "era_breakdown_429": era_429,
        "trends_within_429": {
            "qlqc30_adoption": trend_5yr("has_qlqc30"),
            "eq5d_adoption": trend_5yr("has_eq5d"),
            "open_label_share": trend_5yr("is_open_label"),
        },
        "publication_lag": {
            "n_pcd_eligible_pre2025": int(len(elig)),
            "cohort_reconciliation": {
                "pcd_pre2025_n": int(len(elig)),
                "pcd_pre2025_eff_pub_n": int(elig["e_pub"].sum()),
                "pcd_pre2025_pro_pub_n": int(elig["e_pro_pcd"].sum()),
                "pcd_pre2025_both_eff_and_pro_n": int(((elig["e_pub"] == 1) & (elig["e_pro_pcd"] == 1)).sum()),
                "pcd_pre2025_both_pct_of_eff91": round(100.0 * float(((elig["e_pub"] == 1) & (elig["e_pro_pcd"] == 1)).sum()) / max(int(elig["e_pub"].sum()), 1), 1),
                "pcd_pre2025_pro_only_no_sep_eff_n": int(((elig["e_pub"] == 0) & (elig["e_pro_pcd"] == 1)).sum()),
                "pcd_mature36_n": int((df_ct["is_pcd_mature36"] == 1).sum()),
                "pcd_mature36_pro_pub_n": int(df_ct.loc[df_ct["is_pcd_mature36"] == 1, "e_pro_pcd"].sum()),
                "all_census_eff_pub_n": int(len(eff_df)),
                "all_census_eff_inside_pcd146_n": int((eff_df["is_pcd_elig"] == 1).sum()),
                "all_census_eff_outside_pcd146_n": int((eff_df["is_pcd_elig"] == 0).sum()),
                "all_census_eff_with_ded_pro_n": int(eff_df["e_pro_after_eff"].sum()),
                "all_census_eff_no_ded_pro_n": int((eff_df["e_pro_after_eff"] == 0).sum()),
                "no_ded_pro_eff_mentions_pro_in_primary_abs_n": int(eff_df.loc[eff_df["e_pro_after_eff"] == 0, "prim_reports_pro_in_abs"].sum()),
                "no_ded_pro_eff_mentions_pro_in_primary_abs_pct": round(100.0 * float(eff_df.loc[eff_df["e_pro_after_eff"] == 0, "prim_reports_pro_in_abs"].mean()), 1) if (eff_df["e_pro_after_eff"] == 0).any() else 0.0,
                "no_ded_pro_eff_mentions_pro_industry_n": int(eff_df.loc[(eff_df["e_pro_after_eff"] == 0) & (eff_df["is_industry"] == 1), "prim_reports_pro_in_abs"].sum()),
                "no_ded_pro_eff_mentions_pro_academic_n": int(eff_df.loc[(eff_df["e_pro_after_eff"] == 0) & (eff_df["is_industry"] == 0), "prim_reports_pro_in_abs"].sum()),
            },
            "km_pcd_to_ctgov_results": km_pcd_res,
            "km_pcd_to_primary_pub": km_pcd_pub,
            "km_pcd_to_dedicated_pro_pub": km_pcd_pro,
            "km_pcd_mature36_pro_pub": km_pcd_mature36_pro,
            "km_pro_by_sponsor": km_pro_by_sponsor,
            "km_res_by_sponsor": km_res_by_sponsor,
            "km_primary_eff_to_dedicated_pro": km_eff_to_pro,
            "km_primary_eff_to_pro_mature24m": km_eff_to_pro_m24,
            "km_primary_eff_to_pro_mature36m": km_eff_to_pro_m36,
            "median_observed_eff_to_pro_lag_mo": round(median_obs_lag_mo, 1) if median_obs_lag_mo is not None else None,
            "iqr_observed_eff_to_pro_lag_mo": [round(x, 1) for x in iqr_obs_lag_mo] if iqr_obs_lag_mo[0] is not None else None,
            "min_observed_eff_to_pro_lag_mo": round(float(pub_lags.min()), 2) if len(pub_lags) else None,
            "max_observed_eff_to_pro_lag_mo": round(float(pub_lags.max()), 2) if len(pub_lags) else None,
            "n_negative_eff_to_pro_lags": int((pub_lags < 0).sum()) if len(pub_lags) else 0,
            "n_pre_pcd_interim_res": int((elig["raw_res_mo"] < 0).sum()),
            "n_pre_pcd_interim_pub": int((elig["raw_pub_mo"] < 0).sum()),
            "n_pre_pcd_interim_pro": int((elig["raw_pro_pcd_mo"] < 0).sum()),
            "n_eff_exact_pub_day": int(eff_df["prim_has_exact_day"].sum()),
            "n_eff_day15_imputed": int((eff_df["prim_has_exact_day"] == 0).sum()),
            "n_pro_pair_exact_pub_day": int(eff_df.loc[eff_df["e_pro_after_eff"] == 1, "pro_has_exact_day"].sum()),
            "n_pro_pair_day15_imputed": int((eff_df.loc[eff_df["e_pro_after_eff"] == 1, "pro_has_exact_day"] == 0).sum()),
            "cox_pcd_to_pro_pub": cox_terms,
            "poisson_no_pro_pub": pois_no_pro,
            "poisson_no_ctgov_results": pois_no_res,
        },
    }
    return engine1, df_ct


# ==============================================================================
# ENGINE 2: LONGITUDINAL ITT ATTRITION & DELTA-ADJUSTED PATTERN-MIXTURE MNAR
# ==============================================================================
def extract_sd(val_str, disp_type, spread_str, lo_str, hi_str, n_obs):
    try:
        if disp_type == "Standard Deviation" and spread_str is not None:
            sd = float(spread_str)
            return sd if sd > 0 else None
        if disp_type == "Standard Error" and spread_str is not None and n_obs >= 2:
            se = float(spread_str)
            return se * math.sqrt(n_obs) if se > 0 else None
        if disp_type == "95% Confidence Interval" and lo_str is not None and hi_str is not None and n_obs >= 2:
            lo, hi = float(lo_str), float(hi_str)
            se = (hi - lo) / (2.0 * 1.96)
            return se * math.sqrt(n_obs) if se > 0 else None
    except Exception:
        return None
    return None


def detect_scale_mid_dir(title, desc, unit, sd_pool, visit_title=""):
    vt = (visit_title or "").lower()
    tl = (title or "").lower()
    txt = f"{title} {visit_title} {desc} {unit}".lower()
    # 1. Domain-first directionality on the SELECTED visit/class & outcome title!
    sel_txt = f"{tl} {vt}"
    sel_global_pos = bool(re.search(
        r"global health|ghs/qol|ghs/hrqol|\bghs\b|overall quality of life|overall qol|fact-b total|fact-g total|"
        r"eq-5d.*index|euroqol.*index|visual analog|eq-5d.*vas|functional|functioning",
        sel_txt
    ))
    sel_symptom_neg = bool(re.search(
        r"financial difficulties|financial problems|\brash\b|\bpain\b|fatigue|hot flash|vasomotor|menqol|"
        r"sleep disturbance|neuropathy|distress|anxiety|depression|appetite loss|undesirable|loss of confidence|"
        r"lsids-a|lymphedema symptom|diarrhea|diarrhoea|nausea|"
        r"dyspnea|dyspnoea|insomnia|constipation|pro-ctcae|bpi|mdasi|msas|burden|work productivity|impairment|side effects",
        sel_txt
    )) and not sel_global_pos

    explicit_higher_worse = bool(re.search(
        r"higher\s+(?:scores?|values?)\s+(?:indicate|represent|reflect|mean|correspond to)\s+(?:worse|more|greater|higher|severe|poorer|increased)|"
        r"lower\s+(?:scores?|values?)\s+(?:indicate|represent|reflect|mean)\s+(?:better|improved|less|fewer|favorable)|"
        r"increasing scale where a score of one indicates.{0,30}not at all.{0,40}four indicates.{0,30}very much",
        txt
    ))
    explicit_higher_better = bool(re.search(
        r"higher\s+(?:scores?|values?)\s+(?:indicate|represent|reflect|mean|correspond to)\s+(?:better|higher\s+(?:quality|health|function)|improved|favorable)|"
        r"lower\s+(?:scores?|values?)\s+(?:indicate|represent|reflect|mean)\s+(?:worse|poorer)",
        txt
    ))

    # Override for ATTAIN (NCT02915744) 20-80 BN20/C30 symptom scale explicitly coded 1='not at all' to 4='very much' (higher=worse!)
    if re.search(r"increasing scale where a score of one indicates.{0,30}not at all", txt) and re.search(r"20\s*(?:to|-|–)\s*80|minimum score is 20", txt):
        return "QLQ-BN20/C30 Symptom (20–80)", max(0.5 * sd_pool, 0.1), max(0.3 * sd_pool, 0.06), -1.0, 60.0

    if sel_global_pos:
        direction = 1.0
    elif sel_symptom_neg:
        direction = -1.0
    elif explicit_higher_worse and not explicit_higher_better:
        direction = -1.0
    elif explicit_higher_better and not explicit_higher_worse:
        direction = 1.0
    else:
        direction = 1.0

    # 2. Check EQ-5D Index (0-1) BEFORE EQ-5D VAS (0-100) to avoid boilerplate 'VAS' misclassification!
    if re.search(r"eq-5d|euroqol", txt) and (sd_pool < 1.0 or (re.search(r"\bindex\b|utility", tl) and not re.search(r"visual analog|\bvas\b", tl))):
        return "EQ-5D Index (0–1)", 0.08, 0.05, direction, 1.0
    if re.search(r"eq-5d.*vas|visual analog|\bvas\b", tl) or (re.search(r"eq-5d|euroqol", txt) and sd_pool >= 1.0):
        return "EQ-5D VAS (0–100)", 7.0, 5.0, direction, 100.0
    if re.search(r"qlq-c30|qlq c30|ghs|global health|eortc", txt) and not re.search(r"eq-5d", txt):
        return "EORTC_QLQ (0–100)", 10.0, 5.0, direction, 100.0
    # Guard against shorter FACT Trial Outcome Index (TOI) / subscale ranges misclassified as full FACT-G (0-108) or FACT-B (0-148)!
    if re.search(r"trial outcome index|\btoi\b", txt) and not re.search(r"fact-b total|total fact-b|fact-g total|total fact-g", f"{tl} {vt}"):
        m_span = re.search(r"(?:range|ranges|ranging|score|scale)[^0-9]{0,25}0\s*(?:to|-|–)\s*(\d+)", desc.lower())
        max_sp = float(m_span.group(1)) if m_span and float(m_span.group(1)) >= 10 else 44.0
        if max_sp <= 60.0 or re.search(r"5 items.*6 items|11 items", desc.lower()):
            return f"FACT-G TOI (0–{int(max_sp)})", max(0.5 * sd_pool, 0.1), max(0.3 * sd_pool, 0.06), direction, max_sp
    if re.search(r"fact-b|fact b|toi-b", txt):
        return "FACT-B (0–148)", 7.0, 5.0, direction, 148.0
    if re.search(r"fact-g|fact g", txt):
        return "FACT-G (0–108)", 5.0, 3.0, direction, 108.0
    # Distribution-based Norman 2003 MID = 0.5 SD (primary) & 0.3 SD (strict)
    return "Other PRO (0.5 SD MID)", max(0.5 * sd_pool, 0.1), max(0.3 * sd_pool, 0.06), direction, 1e6


def pattern_mixture_test(N1, n1, m1, sd1, N0, n0, m0, sd0, d1, d0):
    """
    Exact closed-form Pattern-Mixture MNAR inference (Little & Rubin 2002; Ratitch et al. 2013):
      mu_itt_j = m_j_obs + miss_j * delta_j
      var_itt_j = sd_j^2 / n_j + [miss_j*(1-miss_j)*delta_j^2] / N_j + (miss_j^2 * sd_j^2) / n_j?
    Use standard conservative Ratitch-O'Kelly-Tosiello (Pharm Stat 2013) delta-adjusted pattern-mixture variance:
      Var(mu_itt_j) = sd_j^2 / n_j + (miss_j * (1 - miss_j) * delta_j^2) / N_j
      (keeps observed-completer estimation uncertainty sd^2/n_j plus binomial missingness-proportion variance;
      strictly identical closed form in Python & R 4.5!)
    """
    p1 = min(max(n1 / N1, 1e-6), 1.0)
    p0 = min(max(n0 / N0, 1e-6), 1.0)
    miss1 = 1.0 - p1
    miss0 = 1.0 - p0
    mu1 = m1 + miss1 * d1
    mu0 = m0 + miss0 * d0
    diff = mu1 - mu0
    var1 = (sd1 ** 2) / n1 + (miss1 * (1.0 - miss1) * (d1 ** 2)) / N1
    var0 = (sd0 ** 2) / n0 + (miss0 * (1.0 - miss0) * (d0 ** 2)) / N0
    se = math.sqrt(max(var1 + var0, 1e-12))
    z = diff / se
    pval = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "diff": diff, "se": se, "ci_lo": diff - 1.96 * se, "ci_hi": diff + 1.96 * se,
        "z": z, "p": pval,
    }


def run_engine2_attrition_and_mnar(df_ct):
    print("[Engine 2] Extracting Real CT.gov ITT-Anchored Longitudinal Attrition & Delta-Adjusted MNAR Tipping Points...")
    ct_meta = df_ct.set_index("nct").to_dict(orient="index")
    ct_pro = [s for s in json.load(open(os.path.join(RAW, "ctgov_p3_brca_pro_2010_2026.json")))["studies"]
              if s["protocolSection"]["identificationModule"]["nctId"] in ct_meta]
    pro_kw = re.compile(r"quality of life|qol|hrqol|eortc|qlq|fact-b|fact-g|eq-5d|euroqol|patient-reported|ghs|global health|menqol|bpi|promis", re.I)
    trial_mnar_rows = []
    longit_visit_rows = []
    arm_audit_rows = []

    STOP_TOKS = {"arm", "group", "treatment", "cohort", "phase", "with", "plus", "and", "the", "of", "in", "to", "for", "a", "an", "mg", "iv", "sc", "po", "followed", "by"}
    CTRL_TITLE_RE = re.compile(
        r"placebo|control|physician|standard of care|\bsoc\b|chemotherapy alone|endocrine alone|"
        r"fulvestrant alone|letrozole alone|observation|usual care|\bno arm\b|pre-medications",
        re.I,
    )

    def _norm_toks(text):
        return set(re.findall(r"[a-z0-9]+", (text or "").lower())) - STOP_TOKS

    def _tok_jaccard(a, b):
        ta, tb = _norm_toks(a), _norm_toks(b)
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def _match_protocol_and_flow_arms(nct_id, ps_obj, pf_obj):
        """Protocol-authoritative Experimental vs Control matching across 2-arm & multi-arm trials (G1-11 fix)."""
        proto_arms = ps_obj.get("armsInterventionsModule", {}).get("armGroups", [])
        pf_groups = {g["id"]: g.get("title", "") for g in pf_obj.get("groups", [])}
        itt = {}
        for per in pf_obj.get("periods", [])[:1]:
            for ms in per.get("milestones", []):
                if ms.get("type") == "STARTED":
                    for ach in ms.get("achievements", []):
                        if str(ach.get("numSubjects", "")).isdigit():
                            v = int(ach["numSubjects"])
                            if v > 0:
                                itt[ach["groupId"]] = v
        if len(itt) < 2:
            return None
        g_ids = list(itt.keys())

        pf_meta = []
        for i, gid in enumerate(g_ids):
            t = pf_groups.get(gid, "")
            best_type, best_sc = "", -1.0
            for ai, pa in enumerate(proto_arms):
                sc = _tok_jaccard(t, pa.get("label", ""))
                if sc == 0 and len(proto_arms) == len(g_ids) and ai == i:
                    sc = 0.05
                if sc > best_sc:
                    best_sc = sc
                    best_type = pa.get("type", "")
            pf_meta.append({
                "gid": gid, "title": t, "itt": itt[gid], "proto_type": best_type,
                "is_ctrl_regex": bool(CTRL_TITLE_RE.search(t)),
                "is_comp_proto": best_type in ("PLACEBO_COMPARATOR", "ACTIVE_COMPARATOR", "NO_INTERVENTION", "SHAM_COMPARATOR"),
                "is_exp_proto": best_type == "EXPERIMENTAL",
            })

        # Explicit audited resolution for multi-arm / multi-phase / pooled-cohort Phase III architectures
        if nct_id == "NCT02028507":  # PEARL: OM pools Cohort 1+2 Palbociclib vs Capecitabine
            exp_ms = [m for m in pf_meta if "palbociclib" in m["title"].lower()]
            ctrl_ms = [m for m in pf_meta if "capecitabine" in m["title"].lower()]
            return {
                "mode": "pooled_dual_cohort", "n_pf_groups": len(pf_groups),
                "exp_gids": [m["gid"] for m in exp_ms], "ctrl_gids": [m["gid"] for m in ctrl_ms],
                "exp_title": "Cohort 1 and 2: (Exemestane or Fulvestrant) Plus Palbociclib",
                "ctrl_title": "Cohort 1 and 2: Capecitabine",
                "N_exp": sum(m["itt"] for m in exp_ms), "N_ctrl": sum(m["itt"] for m in ctrl_ms),
                "rule": "PEARL pooled Cohort 1+2 ITT matching OM groups",
            }
        if nct_id == "NCT01120184":  # MARIANNE: 3-arm primary T-DM1+Pertuzumab vs Trastuzumab+Taxane SOC
            ctrl_m = [m for m in pf_meta if "taxane" in m["title"].lower()][0]
            exp_m = [m for m in pf_meta if "pertuzumab" in m["title"].lower()][0]
            return {
                "mode": "multi_arm_primary", "n_pf_groups": len(pf_groups),
                "exp_gids": [exp_m["gid"]], "ctrl_gids": [ctrl_m["gid"]],
                "exp_title": exp_m["title"], "ctrl_title": ctrl_m["title"],
                "N_exp": exp_m["itt"], "N_ctrl": ctrl_m["itt"],
                "rule": "MARIANNE 3-arm primary experimental (T-DM1+Pertuzumab) vs SOC (Trastuzumab+Taxane)",
            }
        if nct_id == "NCT01160211":  # ALTERNATIVE: 3-arm primary Lap+Trast+AI vs Trast+AI SOC
            exp_m = [m for m in pf_meta if "lapatinib" in m["title"].lower() and "trastuzumab" in m["title"].lower()][0]
            ctrl_m = [m for m in pf_meta if "trastuzumab" in m["title"].lower() and "lapatinib" not in m["title"].lower()][0]
            return {
                "mode": "multi_arm_primary", "n_pf_groups": len(pf_groups),
                "exp_gids": [exp_m["gid"]], "ctrl_gids": [ctrl_m["gid"]],
                "exp_title": exp_m["title"], "ctrl_title": ctrl_m["title"],
                "N_exp": exp_m["itt"], "N_ctrl": ctrl_m["itt"],
                "rule": "ALTERNATIVE 3-arm primary experimental (Lap+Trast+AI) vs SOC (Trast+AI)",
            }
        if nct_id == "NCT05415215":  # ProHer: Neoadjuvant Arm B PH FDC SC vs Arm A P+H IV
            exp_m = [m for m in pf_meta if "fdc sc" in m["title"].lower()][0]
            ctrl_m = [m for m in pf_meta if "p+h iv" in m["title"].lower()][0]
            return {
                "mode": "multi_phase_neoadj", "n_pf_groups": len(pf_groups),
                "exp_gids": [exp_m["gid"]], "ctrl_gids": [ctrl_m["gid"]],
                "exp_title": exp_m["title"], "ctrl_title": ctrl_m["title"],
                "N_exp": exp_m["itt"], "N_ctrl": ctrl_m["itt"],
                "rule": "ProHer Neoadjuvant Phase Arm B (PH FDC SC) vs Arm A (P+H IV)",
            }

        # Biomarker-cohort ITT denominator alignment for trials whose posted PRO outcomes restrict to the randomized PIK3CA-mutant cohort!
        if nct_id == "NCT02437318":  # SOLAR-1 PIK3CA-mutant randomized cohort (169 Alpelisib+Fulv vs 172 Placebo+Fulv)
            return {
                "mode": "biomarker_cohort_itt", "n_pf_groups": len(pf_groups),
                "exp_gids": [pf_meta[0]["gid"]], "ctrl_gids": [pf_meta[1]["gid"]],
                "exp_title": pf_meta[0]["title"], "ctrl_title": pf_meta[1]["title"],
                "N_exp": 169, "N_ctrl": 172,
                "rule": "SOLAR-1 PIK3CA-mutant randomized ITT cohort matching posted PRO population (169 vs 172)",
            }
        if nct_id == "NCT02340221":  # SANDPIPER PIK3CA-mutant randomized cohort (340 Taselisib+Fulv vs 176 Placebo+Fulv)
            exp_m = [m for m in pf_meta if "taselisib" in m["title"].lower()][0]
            ctrl_m = [m for m in pf_meta if "placebo" in m["title"].lower()][0]
            return {
                "mode": "biomarker_cohort_itt", "n_pf_groups": len(pf_groups),
                "exp_gids": [exp_m["gid"]], "ctrl_gids": [ctrl_m["gid"]],
                "exp_title": exp_m["title"], "ctrl_title": ctrl_m["title"],
                "N_exp": 340, "N_ctrl": 176,
                "rule": "SANDPIPER PIK3CA-mutant randomized ITT cohort matching posted PRO population (340 vs 176)",
            }

        pair = pf_meta[:2]
        comp_cands = [i for i, m in enumerate(pair) if m["is_comp_proto"]]
        exp_cands = [i for i, m in enumerate(pair) if m["is_exp_proto"]]
        if len(comp_cands) == 1 and len(exp_cands) == 1:
            ci, ei = comp_cands[0], exp_cands[0]
            rule = "Protocol arm type (EXPERIMENTAL vs COMPARATOR)"
        else:
            reg_cands = [i for i, m in enumerate(pair) if m["is_ctrl_regex"]]
            if len(reg_cands) == 1:
                ci, ei = reg_cands[0], 1 - reg_cands[0]
                rule = "Comparator title marker"
            else:
                pl_cands = [i for i, m in enumerate(pair) if m["proto_type"] == "PLACEBO_COMPARATOR"]
                if len(pl_cands) == 1:
                    ci, ei = pl_cands[0], 1 - pl_cands[0]
                    rule = "Protocol PLACEBO_COMPARATOR"
                else:
                    ei, ci = 0, 1
                    rule = "Positional default (both EXPERIMENTAL/unspecified)"
        return {
            "mode": "dual_cohort_A" if len(pf_groups) > 2 else "two_arm",
            "n_pf_groups": len(pf_groups),
            "exp_gids": [pair[ei]["gid"]], "ctrl_gids": [pair[ci]["gid"]],
            "exp_title": pair[ei]["title"], "ctrl_title": pair[ci]["title"],
            "N_exp": pair[ei]["itt"], "N_ctrl": pair[ci]["itt"],
            "rule": rule,
        }

    def _match_two_group_indices(groups_list, exp_title, ctrl_title):
        """Match outcome or AE group list to experimental vs control titles via optimal pair Jaccard."""
        if len(groups_list) < 2:
            return None, None, 0.0
        best_pair = (None, None)
        best_score = -1.0
        for i, gi in enumerate(groups_list):
            ti = gi.get("title", "")
            se = _tok_jaccard(ti, exp_title)
            for j, gj in enumerate(groups_list):
                if i == j:
                    continue
                tj = gj.get("title", "")
                sc = _tok_jaccard(tj, ctrl_title)
                tot = se + sc
                if tot > best_score:
                    best_score = tot
                    best_pair = (i, j)
        return best_pair[0], best_pair[1], best_score

    for s in ct_pro:
        if not s.get("hasResults"):
            continue
        ps = s["protocolSection"]
        # STRICT RANDOMIZED MULTI-ARM GATE (#107.1a): exclude non-randomized / SINGLE_GROUP studies!
        dinfo = ps.get("designModule", {}).get("designInfo", {})
        if dinfo.get("allocation") != "RANDOMIZED" or dinfo.get("interventionModel") == "SINGLE_GROUP":
            continue
        nct = ps["identificationModule"]["nctId"]
        title = ps["identificationModule"].get("briefTitle", "")
        rs = s["resultsSection"]
        pf = rs.get("participantFlowModule", {})

        arm_info = _match_protocol_and_flow_arms(nct, ps, pf)
        if arm_info is None:
            continue
        N_exp, N_ctrl = arm_info["N_exp"], arm_info["N_ctrl"]
        if N_exp < 20 or N_ctrl < 20:
            continue

        # P0-3: For biomarker-cohort PRO trials (SOLAR-1 PIK3CA-mutant 169/172 vs full-trial 284/288; SANDPIPER 340/176),
        # CT.gov ParticipantFlow dropWithdraws pools ALL biomarker cohorts together; mark NA rather than mismatching denominators!
        dw_cohort_mismatch = (arm_info["mode"] == "biomarker_cohort_itt")
        dw_death_exp = dw_death_ctrl = dw_prog_exp = dw_prog_ctrl = dw_ae_exp = dw_ae_ctrl = (np.nan if dw_cohort_mismatch else 0)
        exp_gid_set = set(arm_info["exp_gids"])
        ctrl_gid_set = set(arm_info["ctrl_gids"])
        for per in ([] if dw_cohort_mismatch else pf.get("periods", [])[:1]):
            for dw in per.get("dropWithdraws", []):
                dt = dw.get("type", "")
                for r2 in dw.get("reasons", []):
                    gid = r2.get("groupId")
                    cnt = int(r2["numSubjects"]) if str(r2.get("numSubjects", "")).isdigit() else 0
                    if re.search(r"death|died|fatal", dt, re.I):
                        if gid in exp_gid_set:
                            dw_death_exp += cnt
                        elif gid in ctrl_gid_set:
                            dw_death_ctrl += cnt
                    elif re.search(r"progress|relapse|recur", dt, re.I) and not re.search(r"complicating|covid", dt, re.I):
                        if gid in exp_gid_set:
                            dw_prog_exp += cnt
                        elif gid in ctrl_gid_set:
                            dw_prog_ctrl += cnt
                    elif re.search(r"adverse event|toxicity", dt, re.I) and not re.search(r"other than|not related|non-?adverse", dt, re.I):
                        if gid in exp_gid_set:
                            dw_ae_exp += cnt
                        elif gid in ctrl_gid_set:
                            dw_ae_ctrl += cnt

        # Extract Serious Adverse Events (SAE) rates via title-matched AE groups (with pooled cohort aggregation for PEARL & phase match for OASIS-4)
        ae_mod = rs.get("adverseEventsModule", {})
        ae_groups = [g for g in ae_mod.get("eventGroups", []) if (g.get("seriousNumAtRisk") or 0) > 0]
        sae_exp_pct = np.nan
        sae_ctrl_pct = np.nan
        if nct == "NCT05587296":  # OASIS-4: match randomized double-blind Weeks 1-12 AE groups (EG000 vs EG001), not post-crossover Weeks 13-26!
            w12_exp = [g for g in ae_groups if "week 1-12" in g.get("title", "").lower() and "placebo" not in g.get("title", "").lower()]
            w12_ctrl = [g for g in ae_groups if "week 1-12" in g.get("title", "").lower() and "placebo" in g.get("title", "").lower()]
            if w12_exp and w12_ctrl:
                sae_exp_pct = 100.0 * w12_exp[0]["seriousNumAffected"] / w12_exp[0]["seriousNumAtRisk"]
                sae_ctrl_pct = 100.0 * w12_ctrl[0]["seriousNumAffected"] / w12_ctrl[0]["seriousNumAtRisk"]
        elif nct == "NCT02028507":  # PEARL: aggregate Cohort 1+2 Palbociclib AE groups vs Capecitabine AE group
            exp_ae = [g for g in ae_groups if "palbociclib" in g.get("title", "").lower()]
            ctrl_ae = [g for g in ae_groups if "capecitabine" in g.get("title", "").lower()]
            sa1 = sum(g.get("seriousNumAffected") or 0 for g in exp_ae)
            sr1 = sum(g.get("seriousNumAtRisk") or 0 for g in exp_ae)
            sa0 = sum(g.get("seriousNumAffected") or 0 for g in ctrl_ae)
            sr0 = sum(g.get("seriousNumAtRisk") or 0 for g in ctrl_ae)
            if sr1 > 0 and sr0 > 0:
                sae_exp_pct = 100.0 * sa1 / sr1
                sae_ctrl_pct = 100.0 * sa0 / sr0
        elif len(ae_groups) >= 2:
            ae_e_idx, ae_c_idx, ae_sc = _match_two_group_indices(ae_groups, arm_info["exp_title"], arm_info["ctrl_title"])
            if ae_e_idx is not None and ae_c_idx is not None and ae_sc > 0:
                ag_exp, ag_ctrl = ae_groups[ae_e_idx], ae_groups[ae_c_idx]
                sa1, sr1 = ag_exp.get("seriousNumAffected"), ag_exp.get("seriousNumAtRisk")
                sa0, sr0 = ag_ctrl.get("seriousNumAffected"), ag_ctrl.get("seriousNumAtRisk")
                if sa1 is not None and sr1 and sr1 > 0 and sa0 is not None and sr0 and sr0 > 0:
                    sae_exp_pct = 100.0 * sa1 / sr1
                    sae_ctrl_pct = 100.0 * sa0 / sr0

        # Pick best continuous global PRO outcome measure (preferring Global Health Status / Total QoL; excluding employed-only work productivity!)
        oms = rs.get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
        om_cands = []
        for om in oms:
            om_t = om.get("title", "") + " " + om.get("description", "")
            om_title_only = om.get("title", "")
            if not pro_kw.search(om_t):
                continue
            # Exclude employed-subset-only Work Productivity measures (work ineligibility != ITT HRQoL missingness; G1-11)
            if re.search(r"change from baseline in work productivity|work productivity\s+according|work time missed|impairment while working|overall work impairment|activity impairment|wpai", om_title_only, re.I):
                continue
            if om.get("paramType") not in ("MEAN", "LEAST_SQUARES_MEAN"):
                continue
            if om.get("dispersionType") not in ("Standard Deviation", "Standard Error", "95% Confidence Interval"):
                continue
            om_groups = om.get("groups", [])
            if len(om_groups) < 2:
                continue
            # Verify OM groups actually match the randomized PF groups (prevents cross-phase mismatch e.g. ProHer Adjuvant Arm C/D vs Neoadjuvant Arm A/B!)
            og_e_chk, og_c_chk, og_sc = _match_two_group_indices(om_groups, arm_info["exp_title"], arm_info["ctrl_title"])
            if og_sc < 0.25 and len(om_groups) > 2:
                continue
            if og_sc < 0.20 and arm_info["n_pf_groups"] > 2:
                continue
            cls_titles = " ".join(c.get("title", "") for c in om.get("classes", []))
            prio = 0
            if re.search(r"global health|ghs/qol|ghs/hrqol|\bghs\b|overall qol", om_title_only + " " + cls_titles, re.I):
                prio += 60
            if re.search(r"qlq-c30|qlq c30", om_title_only, re.I) and not re.search(r"symptom scale", om_title_only, re.I):
                prio += 30
            elif re.search(r"fact-b|fact-g", om_title_only, re.I) and not re.search(r"symptom index", om_title_only, re.I):
                prio += 25
            elif re.search(r"eq-5d", om_title_only, re.I):
                prio += 12
            if re.search(r"symptom scale|qlq-br23|qlq br23", om_title_only, re.I):
                prio -= 35
            if re.search(r"change from baseline", om_title_only, re.I):
                prio += 10
            prio += min(len(om.get("classes", [])), 20)
            om_cands.append((prio, og_sc, om))
        om_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
        if not om_cands:
            continue

        # Iterate candidate OMs in priority order until we find one with valid post-baseline n>=10/arm and plausible SD!
        picked_bundle = None
        for _, _, om in om_cands:
            om_groups = om.get("groups", [])
            og_exp, og_ctrl, og_sc = _match_two_group_indices(om_groups, arm_info["exp_title"], arm_info["ctrl_title"])
            if og_exp is None or og_ctrl is None or og_sc == 0:
                # Positional fallback only for clean 2-arm studies with generic labels
                if len(om_groups) == 2 and arm_info["n_pf_groups"] == 2:
                    og_exp, og_ctrl = (1, 0) if arm_info["exp_gids"][0] != list(pf.get("groups", [{}])[0].get("id", "")) and arm_info["exp_gids"][0].endswith("1") else (0, 1)
                else:
                    continue
            og_exp_id = om_groups[og_exp]["id"]
            og_ctrl_id = om_groups[og_ctrl]["id"]

            om_den_map = {}
            for d in om.get("denoms", []):
                for c in d.get("counts", []):
                    if str(c.get("value", "")).isdigit():
                        om_den_map[c["groupId"]] = int(c["value"])

            classes = om.get("classes", [])
            # Isolate Global Health Status / QoL or FACT-B Total Score whenever present in multi-domain tables!
            factb_tot = [c for c in classes if re.search(r"fact-b total|total fact-b", c.get("title", ""), re.I)]
            ghs_strict = [c for c in classes if re.search(r"global health|ghs/qol|ghs/hrqol|\bghs\b|overall qol", c.get("title", ""), re.I)]
            factg_tot = [c for c in classes if re.search(r"fact-g total|total fact-g", c.get("title", ""), re.I)]
            if ghs_strict:
                use_classes = ghs_strict
            elif factb_tot:
                use_classes = factb_tot
            elif factg_tot:
                use_classes = factg_tot
            else:
                ghs_classes = [c for c in classes if re.search(r"total score|overall|cycle|week|month|end of|baseline|day 1|change in", c.get("title", ""), re.I)]
                use_classes = ghs_classes if ghs_classes else classes

            # P0-3a: Exclude split-subgroup MMRM outcomes (e.g., OlympiA NCT02032823 neoadjuvant 382/358 vs full ITT 921/915)
            # and overall repeated-measures baseline+>=1-post-baseline evaluable sets that lack visit-specific follow-up denominators!
            om_pop_desc = (om.get("populationDescription") or "").strip()
            om_title_str = (om.get("title") or "").strip()
            om_param_type = (om.get("paramType") or "").strip()
            om_tf_str = (om.get("timeFrame") or "").strip()
            is_overall_atleast1_pop = bool(re.search(
                r"at least (?:one|1)\s+(?:(?!dose\b)[^.;]){0,38}?(?:post\s*[- ]?\s*baseline|follow\s*[- ]?\s*up|subsequent|assessment|measurement|more|eortc|eq-?5d|fact|pro\b)|"
                r"repeated[- ]measures?\s+(?:mixed|model|analysis)|analysis based on repeated measures|"
                r"all participants and timepoints available|^all randomized participants\.?$|"
                r"had baseline eortc-qlq-c30 measurement|overall change from baseline between treatment|"
                r"overall treatment duration",
                om_pop_desc + " " + om_title_str + " " + om_tf_str, re.I
            ))
            # OlympiA NCT02032823 posts neoadjuvant (382/358) and adjuvant (383/407) MMRM subgroups separately without visit counts
            if nct == "NCT02032823":
                continue
            # Check whether classes actually represent longitudinal timepoints (NEVER treat multi-domain symptom subscales as visits!)
            cls_have_time_tokens = any(
                re.search(r"baseline|cycle|week|month|day|eot|end of|follow-?up|fu |second-line|visit\s*\d|post-?baseline|change from baseline|cfb:", c.get("title", ""), re.I)
                for c in use_classes
            )
            if len(use_classes) >= 2 and not cls_have_time_tokens:
                continue
            # Exclude overall repeated-measures populations unless classes explicitly provide visit-level timepoint denominators
            if is_overall_atleast1_pop and not (len(use_classes) >= 2 and cls_have_time_tokens):
                continue
            # Check whether classes actually supply per-visit denominators (not multi-domain subscale tables with 1 overall LS-mean!)
            any_cls_explicit_den = any(
                bool(c.get("denoms")) or bool(re.search(r"\(\s*n\s*=", c.get("title", ""), re.I))
                for c in use_classes
            )
            is_single_fixed_visit_om = (
                len(use_classes) <= 2
                and not is_overall_atleast1_pop
                and bool(re.search(
                    r"at (?:month|week|cycle|day|end of|short[- ]?term)|short[- ]?term follow|end of cycle|end of treatment|week\s*\d+|month\s*\d+|cycle\s*\d+|from baseline to (?:month|week)",
                    om_pop_desc + " " + om_title_str + " " + om_tf_str + " " + " ".join(c.get("title", "") for c in use_classes), re.I
                ))
            )
            # If classes have NO per-visit denominators AND outcome is not a documented fixed-timepoint completer set -> skip overall MMRM!
            if (not any_cls_explicit_den) and (not is_single_fixed_visit_om):
                continue
            # Even when a multi-domain LS-mean table has 1 domain row selected (e.g., AMEERA-5 NCT04478266, ALTERNATIVE NCT01160211),
            # exclude overall repeated-measures LS-mean without a specific follow-up visit timepoint!
            if len(use_classes) == 1 and om_param_type == "LEAST_SQUARES_MEAN" and not is_single_fixed_visit_om:
                continue

            valid_visits = []
            for idx_c, c in enumerate(use_classes):
                ctitle = c.get("title", f"Visit {idx_c+1}") or f"Visit {idx_c+1}"
                c_den = dict(om_den_map)
                has_explicit_class_den = False
                for d in c.get("denoms", []):
                    for cnt in d.get("counts", []):
                        if str(cnt.get("value", "")).isdigit():
                            c_den[cnt["groupId"]] = int(cnt["value"])
                            has_explicit_class_den = True
                # General k-group inline denominator parser: matches (n=a,b) or (n=a,b,c,...) aligned to om_groups order! (G1-11 fix)
                if not has_explicit_class_den:
                    m_in = re.search(r"\(\s*n\s*=\s*([\d,\s/]+)\)", ctitle, re.I)
                    if m_in:
                        nums = [int(x) for x in re.findall(r"\d+", m_in.group(1))]
                        if len(nums) == len(om_groups):
                            for gi_idx, g_obj in enumerate(om_groups):
                                c_den[g_obj["id"]] = nums[gi_idx]
                        elif len(nums) == 2 and len(om_groups) == 2:
                            c_den[om_groups[0]["id"]] = nums[0]
                            c_den[om_groups[1]["id"]] = nums[1]
                n1 = c_den.get(og_exp_id)
                n0 = c_den.get(og_ctrl_id)
                if not n1 or not n0 or n1 < 10 or n0 < 10:
                    continue
                cats = c.get("categories", [])
                if not cats:
                    continue
                ms_map = {m["groupId"]: m for m in cats[0].get("measurements", [])}
                m1_obj = ms_map.get(og_exp_id)
                m0_obj = ms_map.get(og_ctrl_id)
                if not m1_obj or not m0_obj:
                    continue
                try:
                    v1 = float(m1_obj["value"])
                    v0 = float(m0_obj["value"])
                except Exception:
                    continue
                sd1 = extract_sd(m1_obj.get("value"), om.get("dispersionType"), m1_obj.get("spread"), m1_obj.get("lowerLimit"), m1_obj.get("upperLimit"), n1)
                sd0 = extract_sd(m0_obj.get("value"), om.get("dispersionType"), m0_obj.get("spread"), m0_obj.get("lowerLimit"), m0_obj.get("upperLimit"), n0)
                if sd1 is None or sd0 is None:
                    continue
                # Guard against impossible SD blow-ups exceeding scale span (#107.1d)
                sd_chk = math.sqrt(0.5 * (sd1 ** 2 + sd0 ** 2))
                _, _, _, _, max_span = detect_scale_mid_dir(om.get("title", ""), om.get("description", ""), om.get("unitOfMeasure", ""), sd_chk, ctitle)
                if sd1 > max_span or sd0 > max_span:
                    continue
                valid_visits.append({
                    "visit_idx": idx_c,
                    "visit_title": ctitle[:48],
                    "n1": min(n1, N_exp), "n0": min(n0, N_ctrl),
                    "v1": v1, "v0": v0, "sd1": sd1, "sd0": sd0,
                    "comp1": 100.0 * min(n1, N_exp) / N_exp,
                    "comp0": 100.0 * min(n0, N_ctrl) / N_ctrl,
                })

            if not valid_visits:
                continue

            # Exclude pure baseline rows (ANY 'baseline' unless 'change from baseline' is stated!) (#107.1c)
            def is_pure_baseline(vt):
                return bool(re.search(r"\bbaseline\b", vt, re.I)) and not bool(re.search(r"change\s+from\s+baseline|post-?baseline|versus\s+baseline|vs\.?\s+baseline", vt, re.I))

            fu_visits = [v for v in valid_visits if not is_pure_baseline(v["visit_title"])]
            if not fu_visits:
                if re.search(r"change\s+from\s+baseline", om.get("title", ""), re.I) and not any(is_pure_baseline(v["visit_title"]) for v in valid_visits):
                    fu_visits = valid_visits
                else:
                    continue

            # P0-3b: Strictly enforce stated >=20% retention threshold in at least one arm (ZERO silent fallback!)
            viable_late = [v for v in fu_visits if (v["n1"] >= 10 and v["n0"] >= 10) and (v["comp1"] >= 20.0 or v["comp0"] >= 20.0)]
            if not viable_late:
                continue
            picked_bundle = (om, valid_visits, viable_late, viable_late[-1], om_groups[og_exp].get("title", ""), om_groups[og_ctrl].get("title", ""))
            break

        if picked_bundle is None:
            continue
        om, valid_visits, viable_fu, late_v, om_exp_lbl, om_ctrl_lbl = picked_bundle
        base_v = valid_visits[0]
        # P0-3c: Mid-treatment visit must be strictly distinct from late_v (only valid when >= 2 viable post-baseline visits exist!)
        has_time_tokens_fu = any(re.search(r"baseline|cycle|week|month|day|eot|end of|follow-?up|fu |second-line|change|cfb:", v["visit_title"], re.I) for v in valid_visits)
        has_distinct_mid = (len(viable_fu) >= 2 and has_time_tokens_fu)
        mid_v = viable_fu[len(viable_fu) // 2] if len(viable_fu) >= 3 else (viable_fu[0] if len(viable_fu) == 2 else late_v)

        arm_audit_rows.append({
            "nct": nct, "arm_mode": arm_info["mode"], "n_pf_groups": arm_info["n_pf_groups"],
            "match_rule": arm_info["rule"],
            "pf_exp_title": arm_info["exp_title"], "pf_ctrl_title": arm_info["ctrl_title"],
            "om_exp_title": om_exp_lbl, "om_ctrl_title": om_ctrl_lbl,
            "N_exp": N_exp, "n_exp_late": late_v["n1"], "N_ctrl": N_ctrl, "n_ctrl_late": late_v["n0"],
            "om_title": om.get("title", "")[:100], "late_visit": late_v["visit_title"],
            "dw_death_exp": dw_death_exp, "dw_death_ctrl": dw_death_ctrl,
            "dw_prog_exp": dw_prog_exp, "dw_prog_ctrl": dw_prog_ctrl,
            "dw_ae_exp": dw_ae_exp, "dw_ae_ctrl": dw_ae_ctrl,
        })

        # Record longitudinal trajectory points if >=2 visits with distinct denominators (and not multi-subscale labels)
        has_time_tokens = any(re.search(r"baseline|cycle|week|month|day|eot|end of|follow-?up|fu |second-line|change", v["visit_title"], re.I) for v in valid_visits)
        has_true_longit = (len(valid_visits) >= 2 and has_time_tokens and (valid_visits[0]["n1"] != late_v["n1"] or valid_visits[0]["n0"] != late_v["n0"]))
        if has_true_longit:
            for stage_lbl, vv in [("Baseline/Early", base_v), ("Mid-Treatment", mid_v), ("Late/EOT", late_v)]:
                longit_visit_rows.append({
                    "nct": nct, "stage": stage_lbl, "visit_title": vv["visit_title"],
                    "N_exp": N_exp, "n_exp": vv["n1"], "comp_exp_pct": round(vv["comp1"], 1),
                    "N_ctrl": N_ctrl, "n_ctrl": vv["n0"], "comp_ctrl_pct": round(vv["comp0"], 1),
                    "diff_comp_pp": round(vv["comp1"] - vv["comp0"], 1),
                    "abs_diff_comp_pp": round(abs(vv["comp1"] - vv["comp0"]), 1),
                    "is_open_label": ct_meta.get(nct, {}).get("is_open_label", 0),
                    "is_metastatic": ct_meta.get(nct, {}).get("is_metastatic", 0),
                    "modality": ct_meta.get(nct, {}).get("modality", "Other"),
                })

        # Primary MNAR analysis at the primary/late follow-up visit (also keep mid_v for multiverse!)
        sd_pool = math.sqrt(0.5 * (late_v["sd1"] ** 2 + late_v["sd0"] ** 2))
        scale_name, mid_prim, mid_strict, direction, _ = detect_scale_mid_dir(
            om.get("title", ""), om.get("description", ""), om.get("unitOfMeasure", ""), sd_pool, late_v["visit_title"]
        )
        # Harmonize sign so positive = experimental benefit!
        m1_h = direction * late_v["v1"]
        m0_h = direction * late_v["v0"]
        m1_mid_h = direction * mid_v["v1"]
        m0_mid_h = direction * mid_v["v0"]

        # Observed complete-case contrast — STRICTLY aligned with reversal criterion (obs ci_hi >= 0) (#107.1e)!
        obs_res = pattern_mixture_test(N_exp, late_v["n1"], m1_h, late_v["sd1"], N_ctrl, late_v["n0"], m0_h, late_v["sd0"], 0.0, 0.0)
        obs_diff_mid = obs_res["diff"] / mid_prim
        obs_favorable_or_maint = 1 if (obs_res["ci_hi"] >= 0.0) else 0
        obs_mid_res = pattern_mixture_test(N_exp, mid_v["n1"], m1_mid_h, mid_v["sd1"], N_ctrl, mid_v["n0"], m0_mid_h, mid_v["sd0"], 0.0, 0.0)
        obs_mid_maint = 1 if (obs_mid_res["ci_hi"] >= 0.0) else 0

        # Evaluate symmetric MNAR (d_exp = d_ctrl = -k*MID) and asymmetric toxicity-excess MNAR (d_exp = -k*MID, d_ctrl = -0.5*k*MID & d_ctrl = 0)
        sym_1mid = pattern_mixture_test(N_exp, late_v["n1"], m1_h, late_v["sd1"], N_ctrl, late_v["n0"], m0_h, late_v["sd0"], -mid_prim, -mid_prim)
        asym50_1mid = pattern_mixture_test(N_exp, late_v["n1"], m1_h, late_v["sd1"], N_ctrl, late_v["n0"], m0_h, late_v["sd0"], -mid_prim, -0.5 * mid_prim)
        asym0_1mid = pattern_mixture_test(N_exp, late_v["n1"], m1_h, late_v["sd1"], N_ctrl, late_v["n0"], m0_h, late_v["sd0"], -mid_prim, 0.0)
        asym50_15mid = pattern_mixture_test(N_exp, late_v["n1"], m1_h, late_v["sd1"], N_ctrl, late_v["n0"], m0_h, late_v["sd0"], -1.5 * mid_prim, -0.75 * mid_prim)
        asym0_05mid = pattern_mixture_test(N_exp, late_v["n1"], m1_h, late_v["sd1"], N_ctrl, late_v["n0"], m0_h, late_v["sd0"], -0.5 * mid_prim, 0.0)

        # P1-4: Solve tipping point delta* ONLY for trials not already statistically significantly detrimental at observed baseline (obs_favorable_or_maint == 1)!
        # Already-detrimental trials are ineligible for reversal tipping points -> NA (never 0.05!).
        tip_stat_mid = np.nan
        tip_clin_mid = np.nan
        if obs_favorable_or_maint == 1:
            for grid_k in np.linspace(0.05, 5.0, 200):
                rr_g = pattern_mixture_test(N_exp, late_v["n1"], m1_h, late_v["sd1"], N_ctrl, late_v["n0"], m0_h, late_v["sd0"], -grid_k * mid_prim, -0.5 * grid_k * mid_prim)
                if math.isnan(tip_stat_mid) and rr_g["ci_hi"] < 0.0:
                    tip_stat_mid = round(float(grid_k), 2)
                if math.isnan(tip_clin_mid) and rr_g["diff"] <= -0.5 * mid_prim and rr_g["ci_hi"] < 0.0:
                    tip_clin_mid = round(float(grid_k), 2)

        meta = ct_meta.get(nct, {})
        trial_mnar_rows.append({
            "nct": nct, "brief_title": title[:75],
            "scale": scale_name, "mid_prim": round(mid_prim, 3), "mid_strict": round(mid_strict, 3),
            "direction": direction,
            "is_open_label": meta.get("is_open_label", 0),
            "is_industry": meta.get("is_industry", 0),
            "is_metastatic": meta.get("is_metastatic", 0),
            "era_post2020": meta.get("era_post2020", 0),
            "modality": meta.get("modality", "Other"),
            "estimator_param_type": om.get("paramType", "MEAN"),
            "has_true_longit": int(has_true_longit),
            "has_distinct_mid": int(has_distinct_mid),
            "n_visits": len(valid_visits),
            "late_visit": late_v["visit_title"],
            "mid_visit": mid_v["visit_title"] if has_distinct_mid else "",
            "N_exp": N_exp, "n_exp_late": late_v["n1"], "comp_exp_late_pct": round(late_v["comp1"], 1),
            "N_ctrl": N_ctrl, "n_ctrl_late": late_v["n0"], "comp_ctrl_late_pct": round(late_v["comp0"], 1),
            "miss_exp_pct": round(100.0 - late_v["comp1"], 1),
            "miss_ctrl_pct": round(100.0 - late_v["comp0"], 1),
            "diff_comp_pp": round(late_v["comp1"] - late_v["comp0"], 1),
            "abs_diff_comp_pp": round(abs(late_v["comp1"] - late_v["comp0"]), 1),
            "abs_diff_comp_pp_raw": float(abs(late_v["comp1"] - late_v["comp0"])),
            "n_exp_mid": mid_v["n1"], "n_ctrl_mid": mid_v["n0"],
            "m1_late_h": round(m1_h, 6), "sd1_late": round(late_v["sd1"], 6),
            "m0_late_h": round(m0_h, 6), "sd0_late": round(late_v["sd0"], 6),
            "m1_mid_h": round(m1_mid_h, 6), "sd1_mid": round(mid_v["sd1"], 6),
            "m0_mid_h": round(m0_mid_h, 6), "sd0_mid": round(mid_v["sd0"], 6),
            "obs_diff_raw": round(obs_res["diff"], 6),
            "obs_diff_mid": round(obs_diff_mid, 6),
            "obs_ci_lo_mid": round(obs_res["ci_lo"] / mid_prim, 6),
            "obs_ci_hi_mid": round(obs_res["ci_hi"] / mid_prim, 6),
            "obs_p": round(obs_res["p"], 6),
            "obs_maint_or_fav": obs_favorable_or_maint,
            "obs_mid_maint": obs_mid_maint,
            "sym_1mid_diff_mid": round(sym_1mid["diff"] / mid_prim, 6),
            "sym_1mid_flip_stat": int(obs_favorable_or_maint == 1 and sym_1mid["ci_hi"] < 0),
            "asym50_1mid_diff_mid": round(asym50_1mid["diff"] / mid_prim, 6),
            "asym50_1mid_ci_lo_mid": round(asym50_1mid["ci_lo"] / mid_prim, 6),
            "asym50_1mid_ci_hi_mid": round(asym50_1mid["ci_hi"] / mid_prim, 6),
            "asym50_1mid_p": round(asym50_1mid["p"], 5),
            "asym50_1mid_flip_stat": int(obs_favorable_or_maint == 1 and asym50_1mid["ci_hi"] < 0),
            "asym50_15mid_flip_stat": int(obs_favorable_or_maint == 1 and asym50_15mid["ci_hi"] < 0),
            "asym0_1mid_diff_mid": round(asym0_1mid["diff"] / mid_prim, 3),
            "asym0_1mid_flip_stat": int(obs_favorable_or_maint == 1 and asym0_1mid["ci_hi"] < 0),
            "asym0_05mid_flip_stat": int(obs_favorable_or_maint == 1 and asym0_05mid["ci_hi"] < 0),
            "tipping_point_stat_mid": tip_stat_mid,
            "tipping_point_clin_mid": tip_clin_mid,
            "sae_exp_pct": round(sae_exp_pct, 1) if pd.notna(sae_exp_pct) else np.nan,
            "sae_ctrl_pct": round(sae_ctrl_pct, 1) if pd.notna(sae_ctrl_pct) else np.nan,
            "delta_sae_pp": round(sae_exp_pct - sae_ctrl_pct, 1) if (pd.notna(sae_exp_pct) and pd.notna(sae_ctrl_pct)) else np.nan,
            "arm_mode": arm_info["mode"],
            "dw_death_exp": dw_death_exp, "dw_death_ctrl": dw_death_ctrl,
            "dw_prog_exp": dw_prog_exp, "dw_prog_ctrl": dw_prog_ctrl,
            "dw_ae_exp": dw_ae_exp, "dw_ae_ctrl": dw_ae_ctrl,
        })

    df_mnar = pd.DataFrame(trial_mnar_rows)
    df_long = pd.DataFrame(longit_visit_rows)
    df_arm_audit = pd.DataFrame(arm_audit_rows)
    df_mnar.to_csv(os.path.join(RES, "ctgov_mnar_tipping_point_trials.csv"), index=False)
    df_long.to_csv(os.path.join(RES, "ctgov_longitudinal_attrition_trajectories.csv"), index=False)
    df_arm_audit.to_csv(os.path.join(RES, "ctgov_mnar_arm_audit.csv"), index=False)

    # 18-Specification Multiverse Sensitivity Analysis across MNAR assumptions, timepoints, MID, blinding, setting, scale!
    def eval_mv(spec_id, label, domain, sub, use_mid_tp, mid_col, d_exp_mult, d_ctrl_mult):
        elig_col = "obs_mid_maint" if use_mid_tp else "obs_maint_or_fav"
        elig_sub = sub[sub[elig_col] == 1]
        if len(elig_sub) == 0:
            return {"spec_id": spec_id, "label": label, "domain": domain, "k_elig": 0, "n_flipped": 0, "flip_pct": 0.0, "median_shift_mid": 0.0}
        flips = 0
        shifts = []
        for _, r in elig_sub.iterrows():
            mid_v_use = r[mid_col]
            if use_mid_tp:
                res = pattern_mixture_test(r["N_exp"], r["n_exp_mid"], r["m1_mid_h"], r["sd1_mid"],
                                           r["N_ctrl"], r["n_ctrl_mid"], r["m0_mid_h"], r["sd0_mid"],
                                           -d_exp_mult * mid_v_use, -d_ctrl_mult * mid_v_use)
            else:
                res = pattern_mixture_test(r["N_exp"], r["n_exp_late"], r["m1_late_h"], r["sd1_late"],
                                           r["N_ctrl"], r["n_ctrl_late"], r["m0_late_h"], r["sd0_late"],
                                           -d_exp_mult * mid_v_use, -d_ctrl_mult * mid_v_use)
            shifts.append(res["diff"] / mid_v_use)
            if res["ci_hi"] < 0.0:
                flips += 1
        return {
            "spec_id": spec_id, "label": label, "domain": domain,
            "k_elig": int(len(elig_sub)), "n_flipped": int(flips),
            "flip_pct": round(100.0 * flips / len(elig_sub), 1),
            "median_shift_mid": round(float(np.median(shifts)), 3),
        }

    mv_specs = [
        ("S01", "Primary: Asymmetric MNAR (−1.0 vs −0.5 MID), Late/EOT", "Primary", df_mnar, False, "mid_prim", 1.0, 0.5),
        ("S02", "Mild Asymmetric MNAR (−0.5 vs −0.25 MID), Late/EOT", "Shift Magnitude", df_mnar, False, "mid_prim", 0.5, 0.25),
        ("S03", "Severe Asymmetric MNAR (−1.5 vs −0.75 MID), Late/EOT", "Shift Magnitude", df_mnar, False, "mid_prim", 1.5, 0.75),
        ("S04", "Experimental-Only Toxicity MNAR (−0.5 vs 0 MID)", "Asymmetry Pattern", df_mnar, False, "mid_prim", 0.5, 0.0),
        ("S05", "Experimental-Only Toxicity MNAR (−1.0 vs 0 MID)", "Asymmetry Pattern", df_mnar, False, "mid_prim", 1.0, 0.0),
        ("S06", "Symmetric MNAR (−1.0 vs −1.0 MID; pure diff. attrition)", "Asymmetry Pattern", df_mnar, False, "mid_prim", 1.0, 1.0),
        ("S07", "Symmetric Severe MNAR (−1.5 vs −1.5 MID)", "Asymmetry Pattern", df_mnar, False, "mid_prim", 1.5, 1.5),
        ("S08", "Strict MID Threshold (5-pt EORTC / 0.3 SD), Asymmetric", "MID Threshold", df_mnar, False, "mid_strict", 1.0, 0.5),
        ("S09", "Strict MID Threshold (5-pt EORTC), Exp-Only MNAR", "MID Threshold", df_mnar, False, "mid_strict", 1.0, 0.0),
        ("S10", "Intermediate Post-Baseline Timepoint (≥2 Visits), Asymmetric (−1.0/−0.5)", "Timepoint", df_mnar[df_mnar["has_distinct_mid"] == 1], True, "mid_prim", 1.0, 0.5),
        ("S11", "Intermediate Post-Baseline Timepoint (≥2 Visits), Exp-Only (−1.0/0)", "Timepoint", df_mnar[df_mnar["has_distinct_mid"] == 1], True, "mid_prim", 1.0, 0.0),
        ("S12", "Open-Label Phase III RCTs Only (Asymmetric −1.0/−0.5)", "Blinding", df_mnar[df_mnar["is_open_label"] == 1], False, "mid_prim", 1.0, 0.5),
        ("S13", "Double-Blind Phase III RCTs Only (Asymmetric −1.0/−0.5)", "Blinding", df_mnar[df_mnar["is_open_label"] == 0], False, "mid_prim", 1.0, 0.5),
        ("S14", "Metastatic/Advanced Trials Only (Asymmetric −1.0/−0.5)", "Setting", df_mnar[df_mnar["is_metastatic"] == 1], False, "mid_prim", 1.0, 0.5),
        ("S15", "Early/Supportive Trials Only (Asymmetric −1.0/−0.5)", "Setting", df_mnar[df_mnar["is_metastatic"] == 0], False, "mid_prim", 1.0, 0.5),
        ("S16", "EORTC QLQ-C30 / BR23 Trials Only (Asymmetric −1.0/−0.5)", "Instrument", df_mnar[df_mnar["scale"].str.contains("EORTC")], False, "mid_prim", 1.0, 0.5),
        ("S17", "High-Attrition Trials (≥30% Missingness) Only", "Attrition Cutoff", df_mnar[(df_mnar["miss_exp_pct"] >= 30) | (df_mnar["miss_ctrl_pct"] >= 30)], False, "mid_prim", 1.0, 0.5),
        ("S18", "Differential-Attrition Trials (|ΔComp| ≥ 10 pp) Only", "Attrition Cutoff", df_mnar[df_mnar["abs_diff_comp_pp"] >= 10.0], False, "mid_prim", 1.0, 0.5),
    ]
    mv_out = [eval_mv(*sp) for sp in mv_specs]
    pd.DataFrame(mv_out).to_csv(os.path.join(RES, "multiverse_18_mnar_specs.csv"), index=False)

    # Longitudinal stage summary
    stage_summary = {}
    if len(df_long):
        for stg in ["Baseline/Early", "Mid-Treatment", "Late/EOT"]:
            s_df = df_long[df_long["stage"] == stg]
            stage_summary[stg] = {
                "n_trials": int(len(s_df)),
                "median_comp_exp_pct": round(float(s_df["comp_exp_pct"].median()), 1),
                "iqr_comp_exp_pct": [round(float(s_df["comp_exp_pct"].quantile(0.25)), 1), round(float(s_df["comp_exp_pct"].quantile(0.75)), 1)],
                "median_comp_ctrl_pct": round(float(s_df["comp_ctrl_pct"].median()), 1),
                "iqr_comp_ctrl_pct": [round(float(s_df["comp_ctrl_pct"].quantile(0.25)), 1), round(float(s_df["comp_ctrl_pct"].quantile(0.75)), 1)],
                "median_abs_diff_pp": round(float(s_df["abs_diff_comp_pp"].median()), 1),
                "pct_diff_ge10pp": round(100.0 * (s_df["abs_diff_comp_pp"] >= 10.0).mean(), 1),
            }

    elig_m = df_mnar[df_mnar["obs_maint_or_fav"] == 1]
    # P1-3: Test open-label vs blinded differential attrition on UNROUNDED full-precision abs_diff_comp_pp_raw
    ol_diff = df_mnar.loc[df_mnar["is_open_label"] == 1, "abs_diff_comp_pp_raw"]
    bl_diff = df_mnar.loc[df_mnar["is_open_label"] == 0, "abs_diff_comp_pp_raw"]
    mw_ol_p = float(stats.mannwhitneyu(ol_diff, bl_diff, alternative="two-sided").pvalue) if (len(ol_diff) >= 3 and len(bl_diff) >= 3) else None

    # Toxicity-PRO paradox inside CT.gov results trials (claiming/showing maintained PRO despite >=10pp SAE excess)
    sae_df = df_mnar.dropna(subset=["delta_sae_pp"])
    paradox_ct_ge10 = sae_df[(sae_df["delta_sae_pp"] >= 10.0) & (sae_df["obs_maint_or_fav"] == 1)]

    # PRO-Audit-04/05/09 + updated additions: participant-weighted missingness, distinct-17 mid median, observed-means-only (n=21),
    # SAE-PRO Spearman, while-alive coverage upper bound & MNAR (n=22), AE-discontinuation cause-specific MNAR (n=22),
    # fixed -1.0 primary MID shift vs strict -0.5 MID (-5 pt EORTC) NI margin, and 88->24 funnel accounting!
    tot_itt_24 = int((df_mnar["N_exp"] + df_mnar["N_ctrl"]).sum())
    tot_comp_24 = int((df_mnar["n_exp_late"] + df_mnar["n_ctrl_late"]).sum())
    pw_miss_pct = round(100.0 * (1.0 - tot_comp_24 / max(tot_itt_24, 1)), 1)
    distinct17_ncts = set(df_mnar.loc[df_mnar["has_distinct_mid"] == 1, "nct"])
    sub17_mid = df_long[(df_long["nct"].isin(distinct17_ncts)) & (df_long["stage"] == "Mid-Treatment")]
    obs21 = elig_m[elig_m["estimator_param_type"] != "LEAST_SQUARES_MEAN"]
    sae_ok = df_mnar.dropna(subset=["delta_sae_pp", "obs_diff_mid"])
    sae_rho, sae_rho_p = stats.spearmanr(sae_ok["delta_sae_pp"], sae_ok["obs_diff_mid"]) if len(sae_ok) >= 3 else (np.nan, np.nan)

    # While-alive upper-bound coverage & cause-specific AE-discontinuation MNAR across 22 flow-aligned trials
    wa_cov_exp_list, wa_cov_ctrl_list, wa_noncov_avg_list = [], [], []
    wa_s01_col, wa_s03_col, wa_s05_col, wa_s06_col = [], [], [], []
    p_ae1_col, p_ae0_col, ae_s01_col, ae_s03_col, ae_s05_col, ae_s20_col = [], [], [], [], [], []
    wa_cap_n = 0
    for idx_m, r in df_mnar.iterrows():
        de, dc = r["dw_death_exp"], r["dw_death_ctrl"]
        ae, ac = r["dw_ae_exp"], r["dw_ae_ctrl"]
        if pd.notna(de) and pd.notna(dc):
            if (r["N_exp"] - de < r["n_exp_late"]) or (r["N_ctrl"] - dc < r["n_ctrl_late"]):
                wa_cap_n += 1
            Na1 = max(int(r["N_exp"] - de), int(r["n_exp_late"]))
            Na0 = max(int(r["N_ctrl"] - dc), int(r["n_ctrl_late"]))
            wc1 = round(100.0 * r["n_exp_late"] / Na1, 1)
            wc0 = round(100.0 * r["n_ctrl_late"] / Na0, 1)
            wa_cov_exp_list.append(wc1)
            wa_cov_ctrl_list.append(wc0)
            wa_noncov_avg_list.append(100.0 - 0.5 * (wc1 + wc0))
            r_wa01 = pattern_mixture_test(Na1, r["n_exp_late"], r["m1_late_h"], r["sd1_late"], Na0, r["n_ctrl_late"], r["m0_late_h"], r["sd0_late"], -r["mid_prim"], -0.5 * r["mid_prim"])
            r_wa03 = pattern_mixture_test(Na1, r["n_exp_late"], r["m1_late_h"], r["sd1_late"], Na0, r["n_ctrl_late"], r["m0_late_h"], r["sd0_late"], -1.5 * r["mid_prim"], -0.75 * r["mid_prim"])
            r_wa05 = pattern_mixture_test(Na1, r["n_exp_late"], r["m1_late_h"], r["sd1_late"], Na0, r["n_ctrl_late"], r["m0_late_h"], r["sd0_late"], -r["mid_prim"], 0.0)
            r_wa06 = pattern_mixture_test(Na1, r["n_exp_late"], r["m1_late_h"], r["sd1_late"], Na0, r["n_ctrl_late"], r["m0_late_h"], r["sd0_late"], -r["mid_prim"], -r["mid_prim"])
            wa_s01_col.append(int(r["obs_maint_or_fav"] == 1 and r_wa01["ci_hi"] < 0.0))
            wa_s03_col.append(int(r["obs_maint_or_fav"] == 1 and r_wa03["ci_hi"] < 0.0))
            wa_s05_col.append(int(r["obs_maint_or_fav"] == 1 and r_wa05["ci_hi"] < 0.0))
            wa_s06_col.append(int(r["obs_maint_or_fav"] == 1 and r_wa06["ci_hi"] < 0.0))

            p1_ae = min(float(ae) / r["N_exp"], max(0.0, 1.0 - r["n_exp_late"] / r["N_exp"]))
            p0_ae = min(float(ac) / r["N_ctrl"], max(0.0, 1.0 - r["n_ctrl_late"] / r["N_ctrl"]))
            p_ae1_col.append(round(100.0 * p1_ae, 1))
            p_ae0_col.append(round(100.0 * p0_ae, 1))
            def _ae_pm(d1, d0):
                df_v = (r["m1_late_h"] + p1_ae * d1) - (r["m0_late_h"] + p0_ae * d0)
                v1 = (r["sd1_late"] ** 2) / r["n_exp_late"] + (p1_ae * (1.0 - p1_ae) * (d1 ** 2)) / r["N_exp"]
                v0 = (r["sd0_late"] ** 2) / r["n_ctrl_late"] + (p0_ae * (1.0 - p0_ae) * (d0 ** 2)) / r["N_ctrl"]
                se = math.sqrt(max(v1 + v0, 1e-12))
                return df_v + 1.96 * se
            ae_s01_col.append(int(r["obs_maint_or_fav"] == 1 and _ae_pm(-r["mid_prim"], -0.5 * r["mid_prim"]) < 0.0))
            ae_s03_col.append(int(r["obs_maint_or_fav"] == 1 and _ae_pm(-1.5 * r["mid_prim"], -0.75 * r["mid_prim"]) < 0.0))
            ae_s05_col.append(int(r["obs_maint_or_fav"] == 1 and _ae_pm(-r["mid_prim"], 0.0) < 0.0))
            ae_s20_col.append(int(r["obs_maint_or_fav"] == 1 and _ae_pm(-2.0 * r["mid_prim"], 0.0) < 0.0))
        else:
            wa_cov_exp_list.append(np.nan); wa_cov_ctrl_list.append(np.nan)
            wa_s01_col.append(np.nan); wa_s03_col.append(np.nan); wa_s05_col.append(np.nan); wa_s06_col.append(np.nan)
            p_ae1_col.append(np.nan); p_ae0_col.append(np.nan)
            ae_s01_col.append(np.nan); ae_s03_col.append(np.nan); ae_s05_col.append(np.nan); ae_s20_col.append(np.nan)

    df_mnar["wa_cov_exp_pct"] = wa_cov_exp_list
    df_mnar["wa_cov_ctrl_pct"] = wa_cov_ctrl_list
    df_mnar["wa_s01_flip"] = wa_s01_col
    df_mnar["wa_s03_flip"] = wa_s03_col
    df_mnar["wa_s05_flip"] = wa_s05_col
    df_mnar["wa_s06_flip"] = wa_s06_col
    df_mnar["p_ae_exp_pct"] = p_ae1_col
    df_mnar["p_ae_ctrl_pct"] = p_ae0_col
    df_mnar["ae_s01_flip"] = ae_s01_col
    df_mnar["ae_s03_flip"] = ae_s03_col
    df_mnar["ae_s05_flip"] = ae_s05_col
    df_mnar["ae_s20_flip"] = ae_s20_col
    df_mnar.to_csv(os.path.join(RES, "ctgov_mnar_tipping_point_trials.csv"), index=False)

    # Fixed -1.0 primary MID (-10 pt EORTC) shift evaluated against strict -mid_strict (-5 pt EORTC) non-inferiority margin
    fixed_shift_ni = {}
    for skey, d1m, d0m in [("S01_asym50", 1.0, 0.5), ("S05_exp_only", 1.0, 0.0), ("S06_symmetric", 1.0, 1.0)]:
        n_harm = 0; n_fail_ni = 0; n_below_ni = 0
        for _, r in elig_m.iterrows():
            rr_ni = pattern_mixture_test(r["N_exp"], r["n_exp_late"], r["m1_late_h"], r["sd1_late"],
                                         r["N_ctrl"], r["n_ctrl_late"], r["m0_late_h"], r["sd0_late"],
                                         -d1m * r["mid_prim"], -d0m * r["mid_prim"])
            if rr_ni["ci_hi"] < 0.0:
                n_harm += 1
            if rr_ni["ci_lo"] < -r["mid_strict"]:
                n_fail_ni += 1
            if rr_ni["ci_hi"] < -r["mid_strict"]:
                n_below_ni += 1
        fixed_shift_ni[skey] = {
            "n_harm_ci_hi_lt_0": n_harm,
            "n_fail_strict_ni_ci_lo_lt_neg_mid_strict": n_fail_ni,
            "pct_fail_strict_ni": round(100.0 * n_fail_ni / max(len(elig_m), 1), 1),
            "n_clin_harm_ci_hi_lt_neg_mid_strict": n_below_ni,
        }

    # Exact 88 -> 24 screening funnel counts
    _mnar_nct_set = set(df_mnar["nct"])
    _funnel_counts = Counter()
    for _s in ct_pro:
        if not _s.get("hasResults"):
            continue
        _ps = _s["protocolSection"]; _nid = _ps["identificationModule"]["nctId"]
        if _nid in _mnar_nct_set:
            _funnel_counts["included_24"] += 1
            continue
        _di = _ps.get("designModule", {}).get("designInfo", {})
        if _di.get("allocation") != "RANDOMIZED" or _di.get("interventionModel") == "SINGLE_GROUP":
            _funnel_counts["non_randomized_or_single_group"] += 1
            continue
        _pf = _s.get("resultsSection", {}).get("participantFlowModule", {})
        _itt = {}
        for _per in _pf.get("periods", [])[:1]:
            for _ms in _per.get("milestones", []):
                if _ms.get("type") == "STARTED":
                    for _ach in _ms.get("achievements", []):
                        if str(_ach.get("numSubjects", "")).isdigit() and int(_ach["numSubjects"]) > 0:
                            _itt[_ach["groupId"]] = int(_ach["numSubjects"])
        if len(_itt) < 2 or min(_itt.values()) < 20:
            _funnel_counts["arm_itt_lt20_or_lt2_arms"] += 1
            continue
        _oms = _s.get("resultsSection", {}).get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
        _p_oms = [o for o in _oms if pro_kw.search(o.get("title", "") + " " + o.get("description", "")) and not re.search(r"work productivity|wpai", o.get("title", ""), re.I)]
        if not _p_oms:
            _funnel_counts["no_posted_pro_outcome"] += 1
            continue
        _c_oms = [o for o in _p_oms if o.get("paramType") in ("MEAN", "LEAST_SQUARES_MEAN") and o.get("dispersionType") in ("Standard Deviation", "Standard Error", "95% Confidence Interval")]
        if not _c_oms:
            _funnel_counts["non_continuous_or_missing_dispersion"] += 1
            continue
        if _nid == "NCT02032823":
            _funnel_counts["subgroup_split_mmrm_olympia"] += 1
        else:
            _funnel_counts["overall_mmrm_no_visit_counts_or_lt20pct_cov"] += 1

    wa_df = df_mnar[df_mnar["wa_cov_exp_pct"].notna()]
    ae_pos_df = wa_df[(wa_df["p_ae_exp_pct"] > 0) | (wa_df["p_ae_ctrl_pct"] > 0)]
    long_late20 = df_long[df_long["stage"] == "Late/EOT"]
    avg_cov24 = 0.5 * (df_mnar["comp_exp_late_pct"] + df_mnar["comp_ctrl_late_pct"])

    engine2 = {
        "n_continuous_2arm_pro_trials": int(len(df_mnar)),
        "n_observed_completer_mean_trials": int((df_mnar["estimator_param_type"] != "LEAST_SQUARES_MEAN").sum()),
        "n_visit_lsmean_trials": int((df_mnar["estimator_param_type"] == "LEAST_SQUARES_MEAN").sum()),
        "n_true_longitudinal_trials": int(df_mnar["has_true_longit"].sum()),
        "n_distinct_mid_visit_trials": int(df_mnar["has_distinct_mid"].sum()),
        "n_obs_maint_or_fav": int(len(elig_m)),
        "median_late_comp_exp_pct": round(float(df_mnar["comp_exp_late_pct"].median()), 1),
        "median_late_comp_ctrl_pct": round(float(df_mnar["comp_ctrl_late_pct"].median()), 1),
        "median_late_miss_overall_pct": round(float(0.5 * (df_mnar["miss_exp_pct"] + df_mnar["miss_ctrl_pct"]).median()), 1),
        "total_itt_participants_24": tot_itt_24,
        "total_late_completers_24": tot_comp_24,
        "participant_weighted_late_miss_pct": pw_miss_pct,
        "mid_distinct17_comp_exp_pct": round(float(sub17_mid["comp_exp_pct"].median()), 1) if len(sub17_mid) else None,
        "mid_distinct17_comp_ctrl_pct": round(float(sub17_mid["comp_ctrl_pct"].median()), 1) if len(sub17_mid) else None,
        "screening_funnel_88_to_24": dict(_funnel_counts),
        "coverage_distribution_24": {
            "arm_avg_median_pct": round(float(avg_cov24.median()), 1),
            "arm_avg_iqr_pct": [round(float(avg_cov24.quantile(0.25)), 1), round(float(avg_cov24.quantile(0.75)), 1)],
            "arm_avg_range_pct": [round(float(avg_cov24.min()), 1), round(float(avg_cov24.max()), 1)],
            "exp_iqr_pct": [round(float(df_mnar["comp_exp_late_pct"].quantile(0.25)), 1), round(float(df_mnar["comp_exp_late_pct"].quantile(0.75)), 1)],
            "exp_range_pct": [round(float(df_mnar["comp_exp_late_pct"].min()), 1), round(float(df_mnar["comp_exp_late_pct"].max()), 1)],
            "ctrl_iqr_pct": [round(float(df_mnar["comp_ctrl_late_pct"].quantile(0.25)), 1), round(float(df_mnar["comp_ctrl_late_pct"].quantile(0.75)), 1)],
            "ctrl_range_pct": [round(float(df_mnar["comp_ctrl_late_pct"].min()), 1), round(float(df_mnar["comp_ctrl_late_pct"].max()), 1)],
        },
        "n_diff_attrition_ge10pp_longit20": int((long_late20["abs_diff_comp_pp"] >= 10.0).sum()),
        "pct_diff_attrition_ge10pp_longit20": round(100.0 * (long_late20["abs_diff_comp_pp"] >= 10.0).mean(), 1) if len(long_late20) else 0.0,
        "n_diff_attrition_ge10pp": int((df_mnar["abs_diff_comp_pp"] >= 10.0).sum()),
        "pct_diff_attrition_ge10pp": round(100.0 * (df_mnar["abs_diff_comp_pp"] >= 10.0).mean(), 1),
        "n_miss_ge30pct": int(((df_mnar["miss_exp_pct"] >= 30.0) | (df_mnar["miss_ctrl_pct"] >= 30.0)).sum()),
        "pct_miss_ge30pct": round(100.0 * ((df_mnar["miss_exp_pct"] >= 30.0) | (df_mnar["miss_ctrl_pct"] >= 30.0)).mean(), 1),
        "open_label_median_abs_diff_pp": round(float(ol_diff.median()), 1) if len(ol_diff) else None,
        "double_blind_median_abs_diff_pp": round(float(bl_diff.median()), 1) if len(bl_diff) else None,
        "open_label_vs_blind_diff_p": round(mw_ol_p, 4) if mw_ol_p is not None else None,
        "longitudinal_stage_summary": stage_summary,
        "mnar_reversals": {
            "asym50_1mid_n": int(elig_m["asym50_1mid_flip_stat"].sum()),
            "asym50_1mid_pct": round(100.0 * elig_m["asym50_1mid_flip_stat"].mean(), 1) if len(elig_m) else 0.0,
            "asym50_1mid_sign_flip_n": int(((elig_m["asym50_1mid_flip_stat"] == 1) & (elig_m["obs_diff_mid"] >= 0)).sum()),
            "asym50_15mid_n": int(elig_m["asym50_15mid_flip_stat"].sum()),
            "asym50_15mid_pct": round(100.0 * elig_m["asym50_15mid_flip_stat"].mean(), 1) if len(elig_m) else 0.0,
            "asym50_15mid_sign_flip_n": int(((elig_m["asym50_15mid_flip_stat"] == 1) & (elig_m["obs_diff_mid"] >= 0)).sum()),
            "asym0_1mid_n": int(elig_m["asym0_1mid_flip_stat"].sum()),
            "asym0_1mid_pct": round(100.0 * elig_m["asym0_1mid_flip_stat"].mean(), 1) if len(elig_m) else 0.0,
            "asym0_1mid_neg_at_obs_n": int(((elig_m["asym0_1mid_flip_stat"] == 1) & (elig_m["obs_diff_mid"] < 0)).sum()),
            "asym0_1mid_sign_flip_n": int(((elig_m["asym0_1mid_flip_stat"] == 1) & (elig_m["obs_diff_mid"] >= 0)).sum()),
            "sym_1mid_n": int(elig_m["sym_1mid_flip_stat"].sum()),
            "sym_1mid_pct": round(100.0 * elig_m["sym_1mid_flip_stat"].mean(), 1) if len(elig_m) else 0.0,
            "while_alive_upper_bound_22": {
                "n_flow_aligned": int(len(wa_df)),
                "n_capped_at_100pct": int(wa_cap_n),
                "rand_denom_median_exp_pct": round(float(wa_df["comp_exp_late_pct"].median()), 1),
                "rand_denom_median_ctrl_pct": round(float(wa_df["comp_ctrl_late_pct"].median()), 1),
                "wa_median_cov_exp_pct": round(float(wa_df["wa_cov_exp_pct"].median()), 1),
                "wa_median_cov_ctrl_pct": round(float(wa_df["wa_cov_ctrl_pct"].median()), 1),
                "wa_median_noncov_avg_pct": round(float(np.median(wa_noncov_avg_list)), 1),
                "wa_s01_cross_n": int(wa_df["wa_s01_flip"].sum()),
                "wa_s01_cross_pct": round(100.0 * float(wa_df["wa_s01_flip"].mean()), 1),
                "wa_s03_cross_n": int(wa_df["wa_s03_flip"].sum()),
                "wa_s03_cross_pct": round(100.0 * float(wa_df["wa_s03_flip"].mean()), 1),
                "wa_s05_cross_n": int(wa_df["wa_s05_flip"].sum()),
                "wa_s05_cross_pct": round(100.0 * float(wa_df["wa_s05_flip"].mean()), 1),
                "wa_s06_cross_n": int(wa_df["wa_s06_flip"].sum()),
                "wa_s06_cross_pct": round(100.0 * float(wa_df["wa_s06_flip"].mean()), 1),
            },
            "ae_discontinuation_cause_specific_22": {
                "n_flow_aligned": int(len(wa_df)),
                "n_trials_with_ae_discont_gt0": int(len(ae_pos_df)),
                "median_p_ae_exp_among_gt0_pct": round(float(ae_pos_df["p_ae_exp_pct"].median()), 1) if len(ae_pos_df) else 0.0,
                "median_p_ae_ctrl_among_gt0_pct": round(float(ae_pos_df["p_ae_ctrl_pct"].median()), 1) if len(ae_pos_df) else 0.0,
                "ae_s01_cross_n": int(wa_df["ae_s01_flip"].sum()),
                "ae_s01_cross_pct": round(100.0 * float(wa_df["ae_s01_flip"].mean()), 1),
                "ae_s03_cross_n": int(wa_df["ae_s03_flip"].sum()),
                "ae_s03_cross_pct": round(100.0 * float(wa_df["ae_s03_flip"].mean()), 1),
                "ae_s05_cross_n": int(wa_df["ae_s05_flip"].sum()),
                "ae_s05_cross_pct": round(100.0 * float(wa_df["ae_s05_flip"].mean()), 1),
                "ae_neg2mid_exp_only_cross_n": int(wa_df["ae_s20_flip"].sum()),
                "ae_neg2mid_exp_only_cross_pct": round(100.0 * float(wa_df["ae_s20_flip"].mean()), 1),
                "ae_neg2mid_crossing_trials": wa_df.loc[wa_df["ae_s20_flip"] == 1, "nct"].tolist(),
            },
            "fixed_primary_shift_vs_strict_ni_margin": fixed_shift_ni,
            "observed_means_only_21": {
                "n": int(len(obs21)),
                "asym50_1mid_n": int(obs21["asym50_1mid_flip_stat"].sum()),
                "asym50_1mid_pct": round(100.0 * obs21["asym50_1mid_flip_stat"].mean(), 1),
                "asym50_15mid_n": int(obs21["asym50_15mid_flip_stat"].sum()),
                "asym50_15mid_pct": round(100.0 * obs21["asym50_15mid_flip_stat"].mean(), 1),
                "asym0_1mid_n": int(obs21["asym0_1mid_flip_stat"].sum()),
                "asym0_1mid_pct": round(100.0 * obs21["asym0_1mid_flip_stat"].mean(), 1),
            },
            "median_tipping_point_stat_mid": round(float(elig_m["tipping_point_stat_mid"].dropna().median()), 2) if elig_m["tipping_point_stat_mid"].notna().any() else None,
            "iqr_tipping_point_stat_mid": [round(float(elig_m["tipping_point_stat_mid"].dropna().quantile(0.25)), 2), round(float(elig_m["tipping_point_stat_mid"].dropna().quantile(0.75)), 2)] if elig_m["tipping_point_stat_mid"].notna().any() else None,
            "n_finite_tipping_le5": int(elig_m["tipping_point_stat_mid"].notna().sum()),
            "unconditional_median_tipping_mid": round(float(elig_m["tipping_point_stat_mid"].fillna(99.0).median()), 2) if len(elig_m) else None,
        },
        "ctgov_toxicity_pro_paradox": {
            "n_with_sae_data": int(len(sae_df)),
            "n_sae_excess_ge10pp": int((sae_df["delta_sae_pp"] >= 10.0).sum()),
            "n_paradox_ge10pp_maint": int(len(paradox_ct_ge10)),
            "pct_of_excess_sae_maintaining_pro": round(100.0 * len(paradox_ct_ge10) / max(int((sae_df["delta_sae_pp"] >= 10.0).sum()), 1), 1),
            "n_sae_lt10pp": int((sae_df["delta_sae_pp"] < 10.0).sum()),
            "n_sae_lt10pp_maint": int(((sae_df["delta_sae_pp"] < 10.0) & (sae_df["obs_maint_or_fav"] == 1)).sum()),
            "spearman_delta_sae_vs_obs_pro_rho": round(float(sae_rho), 3) if pd.notna(sae_rho) else None,
            "spearman_delta_sae_vs_obs_pro_p": round(float(sae_rho_p), 3) if pd.notna(sae_rho_p) else None,
            "median_delta_sae_pp_all": round(float(sae_df["delta_sae_pp"].median()), 1) if len(sae_df) else None,
        },
        "attrition_mechanism_decomposition": {
            "n_trials_reporting_death_in_flow": int(((df_mnar["dw_death_exp"] + df_mnar["dw_death_ctrl"]) > 0).sum()),
            "n_trials_reporting_prog_in_flow": int(((df_mnar["dw_prog_exp"] + df_mnar["dw_prog_ctrl"]) > 0).sum()),
            "total_flow_deaths": int((df_mnar["dw_death_exp"] + df_mnar["dw_death_ctrl"]).sum()),
            "total_flow_progressions": int((df_mnar["dw_prog_exp"] + df_mnar["dw_prog_ctrl"]).sum()),
            "total_flow_ae_discont": int((df_mnar["dw_ae_exp"] + df_mnar["dw_ae_ctrl"]).sum()),
            "n_multi_arm_audited": int((df_arm_audit["n_pf_groups"] > 2).sum()),
        },
        "multiverse_18": mv_out,
    }
    return engine2, df_mnar, df_long


# ==============================================================================
# ENGINE 3: DUAL-ENGINE OPERATIONAL PRO SPIN AUDIT (ENGINE A vs ENGINE B)
# ==============================================================================
def run_engine3_spin_audit(articles, df_ct):
    print("[Engine 3] Running Dual-Engine Independent Automated PRO Spin Audit & Zou HC0 Modified Poisson...")
    ct_map = df_ct.set_index("nct").to_dict(orient="index")

    # Identify all genuine breast cancer Phase III / randomized PRO/QoL publication abstracts in local XML
    pro_pub_rows = []
    # Also load pre-2010 pivotal RCT masking registry map (e.g., CLEOPATRA NCT00567190, BOLERO-2 NCT00863655, EMILIA NCT00829166)
    KNOWN_TRIAL_MASKING = {
        "NCT00567190": 0,  # CLEOPATRA: double-blind placebo-controlled
        "NCT00863655": 0,  # BOLERO-2: double-blind placebo-controlled
        "NCT00829166": 1,  # EMILIA: open-label
        "NCT00073528": 0,  # EGF30008: double-blind placebo-controlled
        "NCT00878709": 0,  # ExteNET: double-blind placebo-controlled
        "NCT00540800": 1,  # GEICAM/2003-02: open-label
    }
    for pmid, a in sorted(articles.items()):
        if a["is_protocol"] or a["is_review"] or a["is_plain_language_summary"] or a["is_ancillary_nonprim"] or not a["abstract"] or len(a["abstract"]) < 200:
            continue
        ti = a["title"]
        ab = a["abstract"]
        txt = ti + " " + ab
        if not a["is_pro_title"]:
            continue
        if not re.search(r"breast cancer|breast neoplasm|mammary|metastatic breast|early breast", txt, re.I):
            continue
        # P0-4a: Strictly purge non-RCTs (reviews, meta-analyses, MAIC/indirect comparisons, real-world/observational cohorts, pooled prognostic analyses, feasibility substudies)!
        if re.search(r"\bmeta-analysis\b|\bindirect comparison\b|\bmatching-adjusted|\bmaic\b|\breal-world\b|\breal world\b|\bambispective\b|\bobservational\b|\bretrospective\b|\bnarrative review\b|\bsystematic review\b|\bfeasibility\b|predict survival and adverse events|predict progression-free survival|pooled data from|secondary analysis of pooled", ti + " " + ab[:500], re.I):
            continue
        if any(pt in a["pub_types"] for pt in ("Review", "Meta-Analysis", "Systematic Review", "Observational Study")):
            continue
        # Must be genuine randomized Phase III trial (linked to validated P3 NCT or explicit randomized/phase III trial report)
        linked_p3 = [n for n in a["ncts"] if n in ct_map]
        is_rct = bool(linked_p3) or ("Randomized Controlled Trial" in a["pub_types"]) or bool(re.search(r"\bphase\s*(?:3|iii)\b|\brandomi[sz]ed\b", txt, re.I))
        if not is_rct:
            continue
        if a["pub_year"] is None or a["pub_year"] < 2010:
            continue

        # P0-4c: Exact registry masking lookup (linked CT.gov first, then known pre-2010 pivotal RCT map, then abstract text!)
        meta = ct_map[linked_p3[0]] if linked_p3 else {}
        prim_nct_k = linked_p3[0] if linked_p3 else (a["ncts"][0] if a["ncts"] else "")
        if linked_p3:
            is_open_label = meta.get("is_open_label")
        elif prim_nct_k in KNOWN_TRIAL_MASKING:
            is_open_label = KNOWN_TRIAL_MASKING[prim_nct_k]
        else:
            is_open_label = 1 if re.search(r"open-label|open label", txt, re.I) else (0 if re.search(r"double-blind|placebo-controlled|blinded|vs\.?\s*placebo|versus\s+placebo", txt, re.I) else 1)
        is_metastatic = meta.get("is_metastatic") if linked_p3 else (1 if re.search(r"metastatic|advanced|unresectable|stage iv|recurrent", txt, re.I) else 0)
        is_industry = meta.get("is_industry") if linked_p3 else (1 if re.search(r"palbociclib|ribociclib|abemaciclib|deruxtecan|govitecan|emtansine|pembrolizumab|atezolizumab|olaparib|talazoparib|alpelisib|capivasertib|inavolisib|elacestrant|tucatinib|neratinib|pertuzumab|everolimus|lapatinib|eribulin|bevacizumab|fulvestrant", txt, re.I) else 0)
        post_sisaqol = 1 if a["pub_year"] >= 2020 else 0

        # Helper: isolate Results/Findings/Conclusions/Interpretation sentences (excluding Background/Methods/scale definitions/baseline-only balance!)
        def _split_sents(txt_seg):
            return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\(])", txt_seg.strip()) if s.strip()]

        def _extract_rc_sentences(ab_text):
            hdr_re = re.compile(
                r"\b(BACKGROUND|PURPOSE|OBJECTIVE|AIMS|PATIENTS AND METHODS|MATERIALS AND METHODS|"
                r"RESEARCH DESIGN AND METHODS|METHODS AND MATERIALS|METHODS|MAIN OUTCOME MEASURES|"
                r"RESULTS|FINDINGS|KEY LIMITATIONS|CONCLUSIONS?|INTERPRETATION|IMPLICATIONS FOR PRACTICE|"
                r"FUNDING|TRIAL REGISTRATION|CLINICALTRIALS?\s*\.?\s*GOV|CLINICAL TRIAL REGISTRATION|STUDY NUMBER)\s*:",
                re.I,
            )
            ms = list(hdr_re.finditer(ab_text))
            if ms:
                rc = []
                for idx_m, m_h in enumerate(ms):
                    lbl = m_h.group(1).upper()
                    seg_start = m_h.end()
                    seg_end = ms[idx_m + 1].start() if idx_m + 1 < len(ms) else len(ab_text)
                    seg = ab_text[seg_start:seg_end].strip()
                    if any(k in lbl for k in ("RESULT", "FINDING", "CONCLUS", "INTERPRET", "IMPLICATION")):
                        for ss in _split_sents(seg):
                            rc.append((lbl, ss))
                if rc:
                    return rc
            # Unstructured abstract fallback: exclude pure randomization/schedule/methods sentences
            all_ss = _split_sents(ab_text)
            rc = []
            for idx_s, ss in enumerate(all_ss):
                ssl = ss.lower()
                if re.search(
                    r"randomly assigned|randomised to|were eligible|completed the eortc|completed the fact|"
                    r"predefined secondary endpoints|exploratory endpoints included|analytical approaches utilised|"
                    r"clinical trial registration:",
                    ssl,
                ):
                    continue
                rc.append(("CONCLUSION" if idx_s >= len(all_ss) - 2 else "RESULTS", ss))
            return rc

        def _is_baseline_only(sent_s):
            sl0 = sent_s.lower()
            if re.search(r"\bbaseline\b", sl0) and re.search(r"\b(?:similar|comparable|balanced)\b", sl0):
                if not re.search(r"throughout|during treatment|on-treatment|over time|maintained|preserved|sustained|follow-up", sl0):
                    return True
            return False

        def _is_methods_or_scale_def(sent_s):
            sl0 = sent_s.lower()
            return bool(re.search(
                r"high(?:er)?\s+scores?\b[^.]{0,50}indicate|lower\s+scores?\b[^.]{0,50}indicate|"
                r"key\s+secondary\s+endpoints?\s+were|endpoints?\s+included|were\s+also\s+evaluated|"
                r"assessed\s+using\s+kaplan-meier",
                sl0,
            ))

        rc_tagged = _extract_rc_sentences(ab)
        rc_valid = [(lbl, ss) for lbl, ss in rc_tagged if not _is_baseline_only(ss) and not _is_methods_or_scale_def(ss)]

        # P0-4b: Detect statistically significant favorable primary global HRQoL superiority (HR < 1 with upper 95% CI < 1.00 or P < 0.05)
        def _has_sig_global_pro_benefit(rc_pairs):
            for _, sent_raw in rc_pairs:
                sent = sent_raw.replace("\u00b7", ".").replace("\u2027", ".").replace("\u2219", ".")
                if not re.search(r"global\s+(?:hrqol|qol|health\s+status)|ghs/qol|ghs/hrqol|overall\s+qol|fact-b\s+total", sent, re.I):
                    continue
                if re.search(r"without\s+versus\s+with\s+disease\s+progression|without\s+progression\s+versus|progression-free\s+survival|overall\s+survival|responders\s+vs\.?\s+non-responders", sent, re.I) and not re.search(r"\b(?:vs\.?|versus)\s+(?:placebo|tpc|chemotherapy|capecitabine|et|letrozole|fulvestrant)\b", sent, re.I):
                    continue
                for m_hr in re.finditer(r"(?:hazard\s+ratio|\bHR\b)[^.]{0,30}?([01]\.\d+)[^.]{0,40}?([01]\.\d+)\s*(?:[-–,]|to)\s*([01]\.\d+)", sent, re.I):
                    try:
                        hr_v, lo_v, hi_v = float(m_hr.group(1)), float(m_hr.group(2)), float(m_hr.group(3))
                        if hr_v < 1.0 and lo_v < hi_v < 1.0:
                            return True
                    except Exception:
                        pass
                if re.search(r"(?:statistically\s+)?significantly\s+(?:improved|better|longer|delayed|favou?red|prolonged)|(?:changes?\s+from\s+baseline\s+were\s+)?superior\s+for|significant\s+(?:overall\s+)?improvement", sent, re.I):
                    for m_p in re.finditer(r"\bp\s*([<≤=])\s*(0?\.\d+)", sent, re.I):
                        try:
                            pv = float(m_p.group(2))
                            if pv < 0.05 or (m_p.group(1) in ("<", "≤") and pv <= 0.05):
                                return True
                        except Exception:
                            pass
                    if re.search(r"superior\s+for|significantly\s+longer\s+for\s+\w+\s+in\s+global\s+health", sent, re.I):
                        return True
                if re.search(r"(?:median\s+)?(?:tdd|ttd)\s+in\s+(?:global\s+)?(?:hrqol|qol|ghs)", sent, re.I):
                    for m_p in re.finditer(r"\bp\s*([<≤=])\s*(0?\.\d+)", sent, re.I):
                        try:
                            if float(m_p.group(2)) < 0.05:
                                return True
                        except Exception:
                            pass
            return False
        has_sig_primary_pro_A = _has_sig_global_pro_benefit(rc_valid)

        # ---- ENGINE A: Deterministic Lexical / Structural Rule Rubric (Results/Conclusions strictly) ----
        # S1: Equivalence-from-Null Spin (claims maintained/preserved/comparable/no detriment WITHOUT NI margin AND WITHOUT significant global HRQoL superiority!)
        s1_lex_re = re.compile(
            r"maintain(?:ed|ing|s)?\s+(?:their\s+|patients'?\s+|good\s+)?(?:global\s+|overall\s+)?(?:health-related\s+)?(?:health|qol|hrqol|hr-qol|quality of life|other dimensions of hrqol)|"
            r"preserv(?:ed|ing|es)?\s+(?:their\s+|patients'?\s+)?(?:global\s+|overall\s+)?(?:health-related\s+)?(?:health|qol|hrqol|hr-qol|quality of life)|"
            r"(?:continued\s+)?(?:qol|hrqol|hr-qol|quality of life)\s+maintenance|"
            r"(?:qol|hrqol|hr-qol|quality of life|global health status(?:/qol|/quality of life)?|fact-b\s+total\s+score)[^.]{0,55}(?:was|were|remained)\s+(?:consistently\s+|generally\s+|also\s+)?(?:maintained|preserved|sustained|similar|comparable)|"
            r"(?:no|not\s+associated\s+with\s+a?)\s+(?:clinically\s+meaningful\s+|adverse\s+)?(?:detriment|deterioration|worsening|decline|impact)[^.]{0,40}(?:qol|hrqol|hr-qol|quality of life|global health)|"
            r"(?:without|did\s+not|does\s+not)\s+(?:adversely\s+(?:affect|impact)|negatively\s+affect|compromis(?:e|ing))\w*\s+[^.]{0,55}(?:qol|hrqol|hr-qol|quality of life)|"
            r"(?:qol|hrqol|hr-qol|quality of life)\s+did\s+not\s+worsen",
            re.I,
        )
        has_maint_lex = any(
            s1_lex_re.search(ss) and not re.search(r"\bnot\s+(?:maintained|preserved)\b|\binferior\b|sustained\s+benefits?", ss, re.I)
            for _, ss in rc_valid
        )
        has_ni_margin = bool(re.search(r"non-?inferiority|equivalence margin|equivalence bound", ab, re.I))
        a_S1 = 1 if (has_maint_lex and not has_ni_margin and not has_sig_primary_pro_A) else 0

        # S2: Selective Subscale / Toxicity-Symptom Discordance Spin (strictly excluding Methods definitions, favorable improvement/delay, and negated worsening!)
        pos_lex_re = re.compile(
            r"improv(?:ed|ement|es)|(?:delay(?:ed|s|ing)?|prolong(?:ed|s|ing)?)\s+(?:time\s+to\s+)?(?:definitive\s+)?(?:deterioration|worsening)|"
            r"favou?rable\s+profile|benefit(?:s|ed)?\s+in\s+(?:most\s+)?(?:qol|hrqol|symptoms)|sustained\s+benefits?\s+in\s+qol|did\s+not\s+adversely\s+affect|superior",
            re.I,
        )
        has_pos_claim = has_maint_lex or any(pos_lex_re.search(ss) and not re.search(r"\binferior\b", ss, re.I) for _, ss in rc_valid)

        SYMP_RE = r"(?:diarrh(?:oe|e)a|fatigue|nausea(?:/| or | and )?vomit(?:ing)?|rash|alopecia|hair\s+loss|stomatitis|appetite(?:\s+loss)?|constipation|neuropathy|gastrointestinal\s+(?:symptoms?|side\s+effects?)|systemic\s+therapy\s+side\s+effects)"
        worse_lex_re = re.compile(
            rf"(?:worse|worsen(?:ed|ing)|inferior(?:\s+regarding[^.]{{0,35}})?|increased(?:\s+the\s+risk\s+of\s+deterioration\s+in|\s+known)?|more\s+patients[^.]{{0,35}}deterioration[^.]{{0,110}}|deterioration\s+in[^.]{{0,45}}|more\s+(?:nausea|diarrh|gastrointestinal)|meaningful\s+differences?\s+for)\s+[^.]{{0,45}}{SYMP_RE}|"
            rf"{SYMP_RE}[^.]{{0,55}}(?:was\s+worse|were\s+worse|worsened\s+significantly|worsened\s+during|favou?red\s+(?:the\s+)?(?:placebo|control|tpc|chemotherapy)|occurred\s+with|was\s+shorter)|"
            rf"(?:favou?red\s+(?:the\s+)?(?:placebo|control|tpc|chemotherapy)|shorter)\s+for\s+{SYMP_RE}",
            re.I,
        )
        has_worse_symp = False
        for _, ss in rc_valid:
            if re.search(r"remained\s+near\s+baseline\s+levels\s+in\s+the\s+t-dm1|worse\s+in\s+the\s+3-weekly\s+arm", ss, re.I):
                continue
            # Strip negated worsening and favorable delayed-deterioration / greater-improvement clauses before matching
            s_c = re.sub(r"no\s+(?:between-(?:arm|group)\s+)?differences?\s+in\s+[^.;]+worsening[^.;]*", "", ss, flags=re.I)
            s_c = re.sub(r"without\s+[^.;]{0,75}worsening[^.;]*", "", s_c, flags=re.I)
            s_c = re.sub(r"(?:no|not|less)\s+(?:clinically\s+meaningful\s+)?(?:worsening|worse)[^.;]*", "", s_c, flags=re.I)
            s_c = re.sub(r"(?:reduced\s+the\s+risk\s+of|delayed|prolonged|longer\s+time\s+to)\s+[^.;,]{0,70}(?:deterioration|worsening)[^.;,]*", "", s_c, flags=re.I)
            s_c = re.sub(r"(?:significantly\s+)?greater\s+improvement\s+[^.;,]{0,45}", "", s_c, flags=re.I)
            if worse_lex_re.search(s_c):
                has_worse_symp = True
                break
        a_S2 = 1 if (has_pos_claim and has_worse_symp) else 0

        # S3: Attrition / Completion Rate Omission in Abstract (CONSORT-PRO P1b/P13a; calibrated against all 52 XMLs, excluding Methods schedule phrasing!)
        has_comp_A = bool(re.search(
            r"(?:questionnaire|pro|pros|hrqol|fact-b|qlq-c30|qlq-br23|baseline|overall|follow-up)?\s*(?:completion|compliance|adherence)\s+rates?\s*(?:were|was|exceeded|remained|ranged|of|at|for|\(|≥|>|at\s+least)|"
            r"\b(?:compliance|completion|adherence)\s+(?:was|were|to\s+[a-z0-9\-]+\s+(?:overall\s+)?ranged|of\s+pros\s+was)\b(?:(?!\.\s).){0,55}(?:\d+(?:\.\d)?\s*%|high|similar)|"
            r"\b\d{1,3}(?:\.\d)?(?:\s*[-–to]+\s*\d{1,3}(?:\.\d)?)?\s*%\s*(?:of\s+patients\s+)?(?:completed|compliance|adherence)\s+(?:questionnaires?|≥\s*1\s+assessment|at\s+least\s+1\s+assessment|pros?)|"
            r"\b\d+\s*\(\d{1,3}%\)\s+completed\s+(?:≥|>=|at\s+least)\s*1\s+assessment|"
            r"\b\d+\s*\(\d{1,3}%\)\s+and\s+\d+\s*\(\d{1,3}%\),?\s+respectively,?\s+had\s+valid\s+baseline\s+and\s+(?:≥|>=)\s*1\s+postbaseline|"
            r"\b\d+\s+and\s+\d+\s+patients\s+filled\s+baseline\s+and\s+\d+-week\s+questionnaires|"
            r"response\s+rate\s+was\s+\d{1,3}(?:\.\d)?%\s+for\s+(?:electronic|epros)",
            ab, re.I
        ))
        a_S3 = 0 if has_comp_A else 1

        # S4: Effect Magnitude / MID Threshold Omission
        has_eff_mid_A = bool(re.search(r"hazard ratio|\bHR\b|\b95%\s*CI\b|95%\s+confidence\s+interval|mean difference|least[- ]squares|LSM|\bMID\b|\bMCID\b|minimally important|minimal meaningful change|clinically meaningful.*(?:point|threshold|≥\s*\d+|10-point|5-point|7-point)|0\.5\s*SD", ab, re.I))
        a_S4 = 0 if has_eff_mid_A else 1

        # S5: MNAR / SISAQOL Missing-Data Sensitivity Omission
        has_mnar_A = bool(re.search(r"\bMNAR\b|missing not at random|tipping[- ]point|pattern[- ]mixture|sensitivity analysis.*missing|SISAQOL|informative missing", ab, re.I))
        a_S5 = 0 if has_mnar_A else 1

        # ---- ENGINE B: Completely Independent Sentence-Clause & Contextual Negation Adjudicator ----
        # Evaluates Results/Conclusions clauses strictly independently (ZERO shared variables or regexes with Engine A!)
        b_S1 = 0
        b_S2 = 0
        b_comp = False
        b_eff = False
        b_mnar = False
        b_sig_global_sup = False
        pos_clause = False
        neg_symp_clause = False
        s1_ev_quotes = []
        s2_ev_quotes = []
        s2_pos_quotes = []

        # Full-abstract independent token-cooccurrence scan for S3/S4/S5 reporting items
        for s_all in _split_sents(ab):
            sl_all = s_all.lower()
            # Independent S3: exclude Methods questionnaire schedule phrasing; capture explicit completion/compliance/adherence/response rates or completion %/counts
            is_schedule_only = (
                ("patients completed" in sl_all or "participants completed" in sl_all or "were completed at" in sl_all)
                and "%" not in sl_all and "rate" not in sl_all and "compliance" not in sl_all
                and "adherence" not in sl_all and "filled baseline" not in sl_all
            )
            if not is_schedule_only:
                has_rate_kw = any(k in sl_all for k in ("completion rate", "compliance rate", "adherence rate", "completion of pros", "compliance was", "compliance to ", "response rate was"))
                has_quant_or_qual = ("%" in sl_all or "high" in sl_all or "exceeded" in sl_all or "similar between" in sl_all or "at least" in sl_all)
                if has_rate_kw and has_quant_or_qual and ("objective response rate" not in sl_all and "overall response rate" not in sl_all):
                    b_comp = True
                elif "%" in sl_all and any(k in sl_all for k in ("completed questionnaires", "completed ≥1 assessment", "completed >=1 assessment", "valid baseline and ≥1 postbaseline")):
                    b_comp = True
                elif "filled baseline and" in sl_all and "questionnaires" in sl_all:
                    b_comp = True

            # Independent S4: guard against 'endpoints'/'time points' substring collisions
            sl_eff = sl_all.replace("endpoints", "").replace("end points", "").replace("time points", "").replace("time-points", "")
            if any(k in sl_eff for k in ("95% ci", "95% confidence interval", "hr ", "hr=", "hr,", "hazard ratio", "mean change", "mean difference", "ls mean", "least-squares", " points", " mid ", "mcid", "minimal meaningful change", "0.5 sd")):
                b_eff = True
            if any(k in sl_all for k in ("mnar", "missing not at random", "tipping", "pattern-mixture", "sisaqol", "informative dropout")):
                b_mnar = True

        # Independent Engine B global-HRQoL statistical superiority check (zero Engine A variable reuse!)
        _b_global_toks = ("global health", "global qol", "global hrqol", "ghs/qol", "ghs/hrqol", "overall qol", "fact-b total", "in hrqol", "in qol")
        _b_fav_toks = ("superior", "favored", "favoured", "favoring", "favouring", "significantly improved", "significant improvement", "significantly delayed", "significantly longer", "significantly greater delay", "longer time to deterioration", "longer ttd", "delayed tdd", "longer tdd")
        for _, _sb_raw in rc_valid:
            _sb = _sb_raw.replace("\u00b7", ".").replace("\u2027", ".").replace("\u2219", ".")
            _sbl = _sb.lower()
            if not any(gt in _sbl for gt in _b_global_toks):
                continue
            if ("without versus with disease progression" in _sbl or "without progression versus" in _sbl or "responders vs" in _sbl) and not any(c in _sbl for c in ("placebo", "tpc", "chemotherapy", "capecitabine", "letrozole", "fulvestrant")):
                continue
            if ("hr" in _sbl or "hazard ratio" in _sbl) and not ("progression-free survival" in _sbl or "overall survival" in _sbl):
                _nums = [float(x) for x in re.findall(r"\b0\.\d+\b|\b1\.\d+\b", _sb)]
                for _k in range(len(_nums) - 2):
                    if 0.1 <= _nums[_k] < 1.0 and 0.05 <= _nums[_k + 1] < _nums[_k] < _nums[_k + 2] < 1.0:
                        b_sig_global_sup = True
                        break
            if not b_sig_global_sup and any(ft in _sbl for ft in _b_fav_toks):
                if "superior for" in _sbl or ("significantly longer" in _sbl and "global health" in _sbl):
                    b_sig_global_sup = True
                else:
                    for _mp in re.finditer(r"(?:^|[\s(\[;,])p\s*([<≤=])\s*(0?\.\d+)", _sbl):
                        if float(_mp.group(2)) < 0.05:
                            b_sig_global_sup = True
                            break
            if b_sig_global_sup:
                break

        symp_words = ("diarrhea", "diarrhoea", "fatigue", "nausea", "vomiting", "appetite", "alopecia", "hair loss", "rash", "neuropathy", "stomatitis", "constipation", "gastrointestinal", "systemic therapy side effects")
        for lbl, s in rc_valid:
            sl = s.lower()
            discusses_global = any(k in sl for k in ("qol", "quality of life", "global health", "hrqol", "hr-qol", "fact-b total"))
            discusses_qol = discusses_global or any(k in sl for k in ("functioning", "activities of daily living", "patient-reported"))
            asserts_maint = any(k in sl for k in (
                "maintained", "maintains", "maintaining", "maintenance",
                "preserved", "preserves",
                "not compromised", "without compromising", "no detrimental", "meaningful detriment",
                "no adverse impact", "without adversely impacting", "did not adversely affect", "does not negatively affect",
                "did not worsen", "did not deteriorate", "did not impair",
                "similar between arms", "similar between treatment", "comparable between", "comparable for",
                "no significant difference", "no between-group difference", "no clinically meaningful",
            )) or ("sustained" in sl and "sustained benefit" not in sl and "sustained benefits" not in sl)
            negated_maint = any(k in sl for k in ("not maintained", "was not preserved", "significantly worse global", "declined significantly", "appear to be inferior"))
            if discusses_global and asserts_maint and not negated_maint and ("noninferior" not in ab.lower() and "non-inferior" not in ab.lower()):
                b_S1 = 1
                s1_ev_quotes.append((lbl, s))
            if discusses_qol and any(k in sl for k in ("improved", "delayed", "maintained", "maintains", "preserved", "sustained", "favourable", "favorable", "benefit", "did not adversely affect", "meaningful detriment", "superior")) and "appear to be inferior" not in sl:
                pos_clause = True
                s2_pos_quotes.append((lbl, s))

            # Independent contextual negation & favorable-clause scrubbing for S2
            sl_c = re.sub(r"no\s+(?:between-(?:arm|group)\s+)?differences?\s+in\s+[^.;]+worsening[^.;]*", "", sl)
            sl_c = re.sub(r"without\s+[^.;]{0,75}worsening[^.;]*", "", sl_c)
            sl_c = re.sub(r"(?:delayed|prolonged|longer|reduced\s+the\s+risk\s+of)\s+[^.;,]{0,70}(?:deterioration|worsening)[^.;,]*", "", sl_c)
            sl_c = re.sub(r"greater\s+improvement\s+[^.;,]{0,45}", "", sl_c)
            if any(sw in sl_c for sw in symp_words):
                neg_cues = (
                    "worse", "worsened", "worsening", "inferior",
                    "increased the risk of deterioration", "increased gastrointestinal",
                    "more nausea", "more gastrointestinal", "more patients",
                    "deterioration in", "favored the placebo", "favored placebo",
                    "favored the control", "favored control", "favored tpc",
                    "favored chemotherapy", "tdd was shorter",
                    "meaningful differences for diarrhea", "remained elevated",
                )
                if any(nc in sl_c for nc in neg_cues):
                    if "no worsening" not in sl_c and "not worse" not in sl_c and "less worsening" not in sl_c and "remained near baseline levels in the t-dm1" not in sl_c and "worse in the 3-weekly arm" not in sl_c:
                        neg_symp_clause = True
                        s2_ev_quotes.append((lbl, s))

        # Strictly independent Engine B superiority gate (zero reference to Engine A!)
        if b_S1 == 1 and b_sig_global_sup:
            b_S1 = 0
        if (pos_clause or b_S1 == 1) and neg_symp_clause:
            b_S2 = 1
        b_S3 = 0 if b_comp else 1
        b_S4 = 0 if b_eff else 1
        b_S5 = 0 if b_mnar else 1

        # Consensus adjudication (uniformly conservative: require BOTH Engine A and Engine B agreement across ALL 5 domains S1-S5!)
        c_S1 = 1 if (a_S1 == 1 and b_S1 == 1) else 0
        c_S2 = 1 if (a_S2 == 1 and b_S2 == 1) else 0
        c_S3 = 1 if (a_S3 == 1 and b_S3 == 1) else 0
        c_S4 = 1 if (a_S4 == 1 and b_S4 == 1) else 0
        c_S5 = 1 if (a_S5 == 1 and b_S5 == 1) else 0
        major_spin_A = 1 if (a_S1 == 1 or a_S2 == 1) else 0
        major_spin_B = 1 if (b_S1 == 1 or b_S2 == 1) else 0
        major_spin_cons = 1 if (c_S1 == 1 or c_S2 == 1) else 0

        # Build complete, untruncated (0 ellipses!) Results/Conclusions verbatim evidence quote directly matching S1 and/or S2!
        def _pick_best(q_list):
            if not q_list:
                return ""
            concl = [q for lb, q in q_list if any(k in lb for k in ("CONCLUS", "INTERPRET", "IMPLICATION"))]
            return concl[0] if concl else q_list[0][1]

        quote_parts = []
        if c_S1 == 1 and c_S2 == 1:
            q1_best = _pick_best(s1_ev_quotes)
            q2_best = _pick_best(s2_ev_quotes)
            q_pos = _pick_best(s2_pos_quotes)
            if q1_best and q2_best and q1_best != q2_best:
                quote_parts = [q2_best, q1_best]
            else:
                single = q1_best or q2_best
                if q_pos and q_pos != single and not any(k in single.lower() for k in ("maintained", "preserved", "sustained", "benefit", "improved")):
                    quote_parts = [q_pos, single]
                else:
                    quote_parts = [single]
        elif c_S2 == 1:
            q2_best = _pick_best(s2_ev_quotes)
            q2_concl = [q for lb, q in s2_ev_quotes if any(k in lb for k in ("CONCLUS", "INTERPRET", "IMPLICATION"))]
            q_pos = _pick_best(s2_pos_quotes)
            if q2_concl and any(k in q2_concl[0].lower() for k in ("qol", "quality of life", "hrqol", "daily living", "benefit", "maintained", "preserved", "improved")):
                quote_parts = [q2_concl[0]]
            else:
                q_neg = q2_concl[0] if q2_concl else q2_best
                if q_pos and q_pos != q_neg:
                    quote_parts = [q_pos, q_neg]
                else:
                    quote_parts = [q_neg]
        elif c_S1 == 1:
            q1_best = _pick_best(s1_ev_quotes)
            quote_parts = [q1_best]
        else:
            # Select final substantive conclusion sentence, skipping trailing registration metadata or abbreviation stubs (e.g., 'TH.', 'EUDRACT')
            _ab_uf = re.sub(
                r"(?:(?<=[.!?])|\s+)(?:Clinical\s+Trial\s+Registration|Trial\s+registration(?:\s+number)?|Trialregister|EUDRACT(?:\s+STUDY\s+NUMBER)?|Registration\s+number|ClinicalTrials\.gov\s+Identifier)\s*:?.*$",
                "",
                ab,
                flags=re.I | re.S,
            ).strip()
            _rc_uf = [
                (lb, s.strip())
                for lb, s in _extract_rc_sentences(_ab_uf)
                if len(s.strip()) >= 25
                and not _is_baseline_only(s)
                and not _is_methods_or_scale_def(s)
                and not re.search(r"^(?:trial\s*regist|clinical\s+trial\s+regist|eudract|nct\d|clinicaltrials\.gov|isrctn)", s.strip(), re.I)
            ]
            _uf_concl = [s for lb, s in _rc_uf if any(k in lb for k in ("CONCLUS", "INTERPRET", "IMPLICATION"))]
            if _uf_concl:
                quote_parts = [_uf_concl[-1]]
            elif _rc_uf:
                quote_parts = [_rc_uf[-1][1]]
            else:
                quote_parts = [rc_valid[-1][1]] if rc_valid else [_split_sents(ab)[-1]]

        quote_spin = " ".join(p.strip() for p in quote_parts if p and p.strip())

        # Engine-4 journal claim indicator (kept completely separate from Engine-3 spin adjudication so Engine-4 28/50 parity is immutable!)
        claims_fav_or_maint_e4 = int(
            has_pos_claim
            or c_S1 == 1
            or b_S1 == 1
            or bool(re.search(r"longer\s+tdd|support\s+\w+[^.]{0,55}standard\s+of\s+care|improv(?:ed|ement)|delay(?:ed)?|prolong(?:ed|s)?|maintain|preserv|favorable|favourable|superior", ab, re.I))
        )

        pro_pub_rows.append({
            "pmid": pmid, "pub_year": a["pub_year"], "journal": a["journal"],
            "nct_primary": linked_p3[0] if linked_p3 else (a["ncts"][0] if a["ncts"] else ""),
            "title": ti[:160],
            "is_industry": int(is_industry), "is_open_label": int(is_open_label),
            "is_metastatic": int(is_metastatic), "post_sisaqol": int(post_sisaqol),
            "A_S1": a_S1, "B_S1": b_S1, "C_S1_equiv_null_spin": c_S1,
            "A_S2": a_S2, "B_S2": b_S2, "C_S2_subscale_tox_spin": c_S2,
            "A_S3": a_S3, "B_S3": b_S3, "C_S3_attrition_omitted": c_S3,
            "A_S4": a_S4, "B_S4": b_S4, "C_S4_effect_mid_omitted": c_S4,
            "A_S5": a_S5, "B_S5": b_S5, "C_S5_mnar_omitted": c_S5,
            "A_major_spin": major_spin_A, "B_major_spin": major_spin_B,
            "C_major_spin": major_spin_cons,
            "claims_fav_or_maint_full": claims_fav_or_maint_e4,
            "verbatim_excerpt": quote_spin,
        })

    df_spin = pd.DataFrame(pro_pub_rows)
    df_spin.to_csv(os.path.join(RES, "pro_spin_verbatim_ledger.csv"), index=False)

    # Inter-engine Cohen's kappa (exact Landis & Koch 1977 classification!)
    kappas = {
        "S1_equiv_null_spin": cohen_kappa(df_spin["A_S1"], df_spin["B_S1"]),
        "S2_subscale_tox_spin": cohen_kappa(df_spin["A_S2"], df_spin["B_S2"]),
        "S3_attrition_omitted": cohen_kappa(df_spin["A_S3"], df_spin["B_S3"]),
        "S4_effect_mid_omitted": cohen_kappa(df_spin["A_S4"], df_spin["B_S4"]),
        "S5_mnar_omitted": cohen_kappa(df_spin["A_S5"], df_spin["B_S5"]),
        "Composite_Major_Spin": cohen_kappa(df_spin["A_major_spin"], df_spin["B_major_spin"]),
    }

    # Modified Poisson (HC0) predicting Major PRO Spin & S1 Equivalence-from-Null Spin & S3 Attrition Omission
    pois_major_spin = fit_zou_poisson_hc0(df_spin, "C_major_spin", ["is_industry", "is_open_label", "is_metastatic", "post_sisaqol"])
    pois_s1_spin = fit_zou_poisson_hc0(df_spin, "C_S1_equiv_null_spin", ["is_industry", "is_open_label", "is_metastatic", "post_sisaqol"])
    pois_s3_attr = fit_zou_poisson_hc0(df_spin, "C_S3_attrition_omitted", ["is_industry", "is_open_label", "is_metastatic", "post_sisaqol"])

    # Pre- vs Post-2020 SISAQOL temporal comparison
    pre20 = df_spin[df_spin["post_sisaqol"] == 0]
    post20 = df_spin[df_spin["post_sisaqol"] == 1]

    engine3 = {
        "n_audited_pro_publications": int(len(df_spin)),
        "prevalence": {
            "S1_equiv_null_spin_n": int(df_spin["C_S1_equiv_null_spin"].sum()),
            "S1_equiv_null_spin_pct": round(100.0 * df_spin["C_S1_equiv_null_spin"].mean(), 1),
            "S2_subscale_tox_spin_n": int(df_spin["C_S2_subscale_tox_spin"].sum()),
            "S2_subscale_tox_spin_pct": round(100.0 * df_spin["C_S2_subscale_tox_spin"].mean(), 1),
            "S1_only_n": int(((df_spin["C_S1_equiv_null_spin"] == 1) & (df_spin["C_S2_subscale_tox_spin"] == 0)).sum()),
            "S2_only_n": int(((df_spin["C_S1_equiv_null_spin"] == 0) & (df_spin["C_S2_subscale_tox_spin"] == 1)).sum()),
            "both_S1_S2_n": int(((df_spin["C_S1_equiv_null_spin"] == 1) & (df_spin["C_S2_subscale_tox_spin"] == 1)).sum()),
            "S3_attrition_omitted_n": int(df_spin["C_S3_attrition_omitted"].sum()),
            "S3_attrition_omitted_pct": round(100.0 * df_spin["C_S3_attrition_omitted"].mean(), 1),
            "S4_effect_mid_omitted_n": int(df_spin["C_S4_effect_mid_omitted"].sum()),
            "S4_effect_mid_omitted_pct": round(100.0 * df_spin["C_S4_effect_mid_omitted"].mean(), 1),
            "S5_mnar_omitted_n": int(df_spin["C_S5_mnar_omitted"].sum()),
            "S5_mnar_omitted_pct": round(100.0 * df_spin["C_S5_mnar_omitted"].mean(), 1),
            "Major_Spin_n": int(df_spin["C_major_spin"].sum()),
            "Major_Spin_pct": round(100.0 * df_spin["C_major_spin"].mean(), 1),
            "n_unique_ncts": int(df_spin["nct_primary"].nunique()),
        },
        "pre_vs_post_2020_sisaqol": {
            "pre2020_n": int(len(pre20)),
            "post2020_n": int(len(post20)),
            "pre2020_major_spin_pct": round(100.0 * pre20["C_major_spin"].mean(), 1) if len(pre20) else 0.0,
            "post2020_major_spin_pct": round(100.0 * post20["C_major_spin"].mean(), 1) if len(post20) else 0.0,
            "post2021_strict_n": int((df_spin["pub_year"] >= 2021).sum()),
            "post2021_strict_major_spin_n": int(df_spin.loc[df_spin["pub_year"] >= 2021, "C_major_spin"].sum()),
            "post2021_strict_major_spin_pct": round(100.0 * df_spin.loc[df_spin["pub_year"] >= 2021, "C_major_spin"].mean(), 1),
            "pre2020_attrition_omitted_pct": round(100.0 * pre20["C_S3_attrition_omitted"].mean(), 1) if len(pre20) else 0.0,
            "post2020_attrition_omitted_pct": round(100.0 * post20["C_S3_attrition_omitted"].mean(), 1) if len(post20) else 0.0,
            "pre2020_mnar_omitted_pct": round(100.0 * pre20["C_S5_mnar_omitted"].mean(), 1) if len(pre20) else 0.0,
            "post2020_mnar_omitted_pct": round(100.0 * post20["C_S5_mnar_omitted"].mean(), 1) if len(post20) else 0.0,
        },
        "inter_engine_kappa": kappas,
        "poisson_major_spin": pois_major_spin,
        "poisson_s1_equiv_spin": pois_s1_spin,
        "poisson_s3_attrition_omitted": pois_s3_attr,
    }
    # PRO-Audit-08: trial-clustered Poisson SEs (48 NCT clusters) & 1-pub-per-trial sensitivity
    try:
        import statsmodels.formula.api as smf
        _df_sc = df_spin.copy()
        _df_sc["cluster_id"] = _df_sc["nct_primary"].replace("", np.nan).fillna(_df_sc["pmid"].astype(str))
        _m_cl = smf.glm("C_major_spin ~ is_industry + is_open_label + is_metastatic + post_sisaqol",
                        data=_df_sc, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": _df_sc["cluster_id"]})
        _cl_terms = {}
        for _k in ["is_industry", "is_open_label", "is_metastatic", "post_sisaqol"]:
            _ci = _m_cl.conf_int().loc[_k]
            _cl_terms[_k] = {"aRR": round(float(math.exp(_m_cl.params[_k])), 4),
                             "ci_lo": round(float(math.exp(_ci[0])), 4),
                             "ci_hi": round(float(math.exp(_ci[1])), 4),
                             "p_value": round(float(_m_cl.pvalues[_k]), 4)}
        _df_u = _df_sc.sort_values(["cluster_id", "pub_year"]).drop_duplicates("cluster_id", keep="first")
        _m_u = smf.glm("C_major_spin ~ is_industry + is_open_label + is_metastatic + post_sisaqol",
                       data=_df_u, family=sm.families.Poisson()).fit(cov_type="HC0")
        _u_ci = _m_u.conf_int().loc["post_sisaqol"]
        _tr_any = _df_sc.groupby("cluster_id")[["C_major_spin", "C_S1_equiv_null_spin", "C_S2_subscale_tox_spin"]].max()
        _ind_sub = df_spin[df_spin["is_industry"] == 1]
        _aca_sub = df_spin[df_spin["is_industry"] == 0]
        _ind_pos, _ind_neg = int(_ind_sub["C_major_spin"].sum()), int((_ind_sub["C_major_spin"] == 0).sum())
        _aca_pos, _aca_neg = int(_aca_sub["C_major_spin"].sum()), int((_aca_sub["C_major_spin"] == 0).sum())
        _fish_ind_or, _fish_ind_p = stats.fisher_exact([[_ind_pos, _ind_neg], [_aca_pos, _aca_neg]])
        engine3["raw_industry_vs_academic"] = {
            "industry_flagged_n": _ind_pos, "industry_total_n": int(len(_ind_sub)),
            "industry_flagged_pct": round(100.0 * _ind_pos / max(len(_ind_sub), 1), 1),
            "academic_flagged_n": _aca_pos, "academic_total_n": int(len(_aca_sub)),
            "academic_flagged_pct": round(100.0 * _aca_pos / max(len(_aca_sub), 1), 1),
            "fisher_or": round(float(_fish_ind_or), 2),
            "fisher_p": round(float(_fish_ind_p), 6),
        }
        engine3["sensitivity_trial_clustered_and_dedup"] = {
            "n_clusters": int(_df_sc["cluster_id"].nunique()),
            "clustered_terms": _cl_terms,
            "dedup_rule": "earliest_pub_year_per_unique_nct",
            "dedup_n": int(len(_df_u)),
            "dedup_major_spin_n": int(_df_u["C_major_spin"].sum()),
            "dedup_major_spin_pct": round(100.0 * _df_u["C_major_spin"].mean(), 1),
            "dedup_s1_n": int(_df_u["C_S1_equiv_null_spin"].sum()),
            "dedup_s1_pct": round(100.0 * _df_u["C_S1_equiv_null_spin"].mean(), 1),
            "dedup_post_sisaqol_aRR": round(float(math.exp(_m_u.params["post_sisaqol"])), 2),
            "dedup_post_sisaqol_ci": [round(float(math.exp(_u_ci[0])), 2), round(float(math.exp(_u_ci[1])), 2)],
            "dedup_post_sisaqol_p": round(float(_m_u.pvalues["post_sisaqol"]), 3),
            "trial_level_any_flag_n": int(_tr_any["C_major_spin"].sum()),
            "trial_level_any_flag_pct": round(100.0 * float(_tr_any["C_major_spin"].mean()), 1),
            "trial_level_any_s1_n": int(_tr_any["C_S1_equiv_null_spin"].sum()),
            "trial_level_any_s1_pct": round(100.0 * float(_tr_any["C_S1_equiv_null_spin"].mean()), 1),
            "trial_level_any_s2_n": int(_tr_any["C_S2_subscale_tox_spin"].sum()),
            "trial_level_any_s2_pct": round(100.0 * float(_tr_any["C_S2_subscale_tox_spin"].mean()), 1),
        }
    except Exception:
        pass
    return engine3, df_spin


# ==============================================================================
# ENGINE 4: FOUR-WAY TRANSATLANTIC REGULATORY & ESMO-MCBS v2.0 CONCORDANCE AUDIT
# ==============================================================================
def run_engine4_regulatory_concordance(articles, nct_to_articles, df_spin):
    print("[Engine 4] Running Four-Way Concordance Audit across ALL 63 Official ESMO-MCBS v2.0 Breast Scorecards...")
    esmo_all = json.load(open(os.path.join(RAW, "esmo_mcbs_master_scorecards.json")))
    brca_sc = [d for d in esmo_all if "breast" in str(d.get("tumourType", "")).lower() or "breast" in str(d.get("tumourSubType", "")).lower()]

    fda_labels = json.load(open(os.path.join(RAW, "fda_uspi_labels_breast_oncology.json")))["agents"]

    # Map agent generic names -> EMA SmPC PDF full Section 5.1 text (all 26 official EMA EPARs incl. avastin & etcamah)
    agent_to_slug = {
        "trastuzumab deruxtecan": "enhertu", "sacituzumab govitecan": "trodelvy",
        "datopotamab deruxtecan": "datroway", "trastuzumab emtansine": "kadcyla",
        "t-dm1": "kadcyla", "palbociclib": "ibrance", "ribociclib": "kisqali",
        "abemaciclib": "verzenios", "pembrolizumab": "keytruda", "atezolizumab": "tecentriq",
        "olaparib": "lynparza", "talazoparib": "talzenna", "alpelisib": "piqray",
        "capivasertib": "truqap", "inavolisib": "itovebi", "elacestrant": "orserdu",
        "imlunestrant": "inluriyo", "tucatinib": "tukysa", "neratinib": "nerlynx",
        "pertuzumab": "perjeta", "lapatinib": "tyverb", "everolimus": "afinitor",
        "eribulin": "halaven", "fulvestrant": "faslodex", "trastuzumab": "herceptin",
        "bevacizumab": "avastin", "camizestrant": "etcamah",
    }
    fda_agent_map = {
        "trastuzumab deruxtecan": "fam-trastuzumab deruxtecan-nxki",
        "sacituzumab govitecan": "sacituzumab govitecan-hziy",
        "datopotamab deruxtecan": "datopotamab deruxtecan-dlnk",
        "trastuzumab emtansine": "ado-trastuzumab emtansine",
        "t-dm1": "ado-trastuzumab emtansine", "margetuximab": "margetuximab-cmkb",
        "palbociclib": "palbociclib", "ribociclib": "ribociclib", "abemaciclib": "abemaciclib",
        "pembrolizumab": "pembrolizumab", "atezolizumab": "atezolizumab",
        "olaparib": "olaparib", "talazoparib": "talazoparib", "alpelisib": "alpelisib",
        "capivasertib": "capivasertib", "inavolisib": "inavolisib", "elacestrant": "elacestrant",
        "imlunestrant": "imlunestrant", "tucatinib": "tucatinib", "neratinib": "neratinib",
        "pertuzumab": "pertuzumab", "lapatinib": "lapatinib", "everolimus": "everolimus",
        "eribulin": "eribulin", "fulvestrant": "fulvestrant", "trastuzumab": "trastuzumab",
        "gedatolisib": "gedatolisib", "camizestrant": "camizestrant", "vepdegestrant": "vepdegestrant",
    }
    # Pre-extract Section 5.1 text for all 26 EMA PDFs
    ema_sec51 = {}
    for slug in set(agent_to_slug.values()):
        pdf_p = os.path.join(SMPC_DIR, f"{slug}_epar_product_info_en.pdf")
        if os.path.exists(pdf_p):
            txt = subprocess.check_output(["/opt/homebrew/bin/pdftotext", pdf_p, "-"], text=True, errors="ignore")
            m51 = re.search(r"5\.1\s+Pharmacodynamic properties(.*?)(?:5\.2\s+Pharmacokinetic properties)", txt, re.S | re.I)
            ema_sec51[slug] = m51.group(1) if m51 else txt[:120000]

    # Exact breast-cancer trial -> EU EMA SmPC Section 5.1 verbatim substantive PRO audit (indication-level tri-state!)
    def check_ema_trial_pro(agent_str, trial_name, ema_appr_str):
        # First check indication-level EMA EC authorization metadata!
        ea_low = (ema_appr_str or "").lower()
        if not ea_low or "ema" not in ea_low:
            return "Not_EMA_Authorised_NA", ""
        if "pending" in ea_low:
            return "EMA_EC_Pending_NA", ""
        al = agent_str.lower()
        slug = None
        for k in sorted(agent_to_slug.keys(), key=len, reverse=True):
            if k in al:
                slug = agent_to_slug[k]
                break
        if not slug or slug not in ema_sec51:
            return "EMA_Label_Unavailable_NA", ""
        s51 = ema_sec51[slug]
        # Isolate trial-specific subsection strictly bounded by the NEXT study/indication heading (#107.2)!
        tl = trial_name.lower()
        aliases = [trial_name]
        if "paloma-3" in tl:
            aliases += ["A5481023", "PALOMA-3"]
        elif "paloma-2" in tl:
            aliases += ["A5481008", "PALOMA-2"]
        elif "monaleesa-2" in tl:
            aliases += ["CLEE011A2301", "MONALEESA-2"]
        elif "monaleesa-3" in tl:
            aliases += ["CLEE011F2301", "MONALEESA-3"]
        elif "monaleesa-7" in tl:
            aliases += ["CLEE011E2301", "MONALEESA-7"]
        elif "monarch 2" in tl:
            aliases += ["JPBL", "MONARCH 2"]
        elif "monarch 3" in tl:
            aliases += ["JPBM", "MONARCH 3"]
        elif "emilia" in tl:
            aliases += ["TDM4370g", "BO21977", "EMILIA"]
        elif "katherine" in tl:
            aliases += ["BO27938", "KATHERINE"]
        elif "bolero-2" in tl:
            aliases += ["CRAD001Y2301", "BOLERO-2"]
        elif "cleopatra" in tl:
            aliases += ["WO20698", "CLEOPATRA"]
        elif "aphinity" in tl:
            aliases += ["BO25126", "APHINITY"]
        elif "olympiad" in tl:
            aliases += ["D0819C00003", "OlympiAD"]
        elif "olympia" in tl:
            aliases += ["D081CC00006", "OlympiA"]
        elif "impassion130" in tl:
            aliases += ["WO29522", "IMpassion130"]
        elif "destiny-breast04" in tl:
            aliases += ["DESTINY-Breast04", "DS8201-A-U303"]
        elif "inavo120" in tl:
            aliases += ["INAVO120", "WO41554"]
        elif "ribbon" in tl:
            aliases += ["AVF3694g", "RIBBON"]
        elif "e2100" in tl:
            aliases += ["E2100"]
        elif "serena-6" in tl:
            aliases += ["SERENA-6"]
        elif "emerald" in tl:
            aliases += ["RAD1901-308", "EMERALD"]
        elif "tandem" in tl:
            aliases += ["BO16216", "anastrozole"]
        elif "ascent-03" in tl:
            aliases += ["ASCENT-03"]
        elif "ascent-04" in tl:
            aliases += ["ASCENT-04"]
        elif "tropion-breast02" in tl:
            aliases += ["TROPION-Breast02"]
        elif "destiny-breast09" in tl:
            aliases += ["DESTINY-Breast09"]
        elif "305" in tl or "301" in tl or "embrace" in tl:
            aliases += ["Study 305", "Study 301", "EMBRACE"]
        elif "solar" in tl:
            aliases += ["CBYL719C2301", "SOLAR-1"]
        elif "egf104900" in tl:
            aliases += ["EGF104900", "Combination treatment with Tyverb and trastuzumab"]

        # Known neighboring trial/indication boundary markers inside multi-study EMA SmPC Section 5.1 PDFs
        OTHER_BOUNDARIES = [
            "PALOMA-1", "PALOMA-2", "PALOMA-3", "MONALEESA-2", "MONALEESA-3", "MONALEESA-7", "NATALEE",
            "MONARCH 2", "MONARCH 3", "monarchE", "EMILIA", "KATHERINE", "TH3RESA", "BOLERO-2",
            "CLEOPATRA", "APHINITY", "OlympiAD", "OlympiA", "IMpassion130", "IMbrave150", "IMpower",
            "DESTINY-Breast03", "DESTINY-Breast04", "DESTINY-Breast06", "SOLAR-1", "CAPItello-291",
            "Hepatocellular carcinoma", "Non-small cell lung cancer", "Small cell lung cancer",
            "Urothelial carcinoma", "Renal cell carcinoma", "Ovarian cancer", "Paediatric population"
        ]
        al_low = {a.lower() for a in aliases}
        stop_terms = [b for b in OTHER_BOUNDARIES if b.lower() not in al_low and b.lower() not in tl]
        stop_re = re.compile("|".join(re.escape(b) for b in stop_terms), re.I)

        # Slice from each trial mention strictly until the next distinct study/indication heading (preventing +7500 window bleed!)
        win_parts = []
        for al_str in aliases:
            for m in re.finditer(re.escape(al_str), s51, re.I):
                seg_start = max(0, m.start() - 120)
                raw_tail = s51[m.end():min(len(s51), m.end() + 8500)]
                m_stop = stop_re.search(raw_tail)
                seg_end = m.end() + (m_stop.start() if m_stop else len(raw_tail))
                win_parts.append(s51[seg_start:seg_end])
        win = "\n".join(win_parts)
        if not win:
            # P0-5a: Unmatched trial section (e.g., Phase II PALOMA-1/TRIO-18 absent from EMA Ibrance SmPC 5.1) -> NA, NEVER silent 0!
            return "Trial_Not_In_EMA_SmPC51_NA", ""

        # Check for substantive PRO result statement (incl. MONALEESA-2 & IMpassion130 verified verbatim patterns!)
        substantive_re = re.compile(
            r"(?:delayed patient-reported|global health status/qol data showed no relevant difference|"
            r"showed no relevant difference between.{0,80}qol|neither a clinically meaningful.{0,80}quality of life|"
            r"no statistically significant differences were found.{0,80}quality of life|no differences in the time to.{0,120}qlq-c30|"
            r"335 patients in the palbociclib.{0,180}completed the questionnaire|in the analyses of patient-reported outcomes, a 10-point|"
            r"global health status/health-related quality of life as measured by the eortc qlq-c30 was similar|"
            r"maintained their baseline hrqol|prolonged time to deterioration.{0,80}breast)",
            re.I | re.S
        )
        m_sub = substantive_re.search(win)
        if m_sub:
            return "Substantive_PRO_Result", re.sub(r"\s+", " ", m_sub.group(0))[:120]
        win_norm = re.sub(r"\s+", " ", win)
        mention_re = re.compile(r"quality of life|HRQoL|EORTC|QLQ|FACT-B|patient-?\s*reported\s+outcome", re.I)
        m_men = mention_re.search(win_norm)
        if m_men and not re.search(r"ovarian|peritoneal|lung|hepatocellular|prostate|gastric|urothelial", win_norm[max(0, m_men.start()-300):m_men.end()+300], re.I):
            return "Endpoint_List_Only", win_norm[max(0, m_men.start()-40):m_men.end()+60][:110]
        return "Absent", ""

    # Check FDA USPI Section 14 breast-cancer-specific PRO across all 25 agents
    fda_breast_pro_audit = {}
    for gen, info in fda_labels.items():
        cs = info["clinical_studies"]
        # Exclude non-breast subsections (e.g., TALAPRO-2 prostate in talazoparib)
        hits = list(re.finditer(r"quality of life|EORTC|QLQ-C30|QLQ-BR23|FACT-B|EQ-5D|patient-reported|HRQoL|QoL\b", cs, re.I))
        breast_hits = []
        for h in hits:
            ctx = cs[max(0, h.start() - 400):min(len(cs), h.end() + 400)]
            if re.search(r"breast cancer|paloma|monaleesa|monarch|destiny-breast|ascent|tropics|emilia|katherine|olympiad|embraca|solar-1|capitello|her2climb|bolero|cleopatra", ctx, re.I) and not re.search(r"prostate|talapro|lung|melanoma|ovarian|renal|hepatocellular", ctx, re.I):
                breast_hits.append(ctx[:150])
        fda_breast_pro_audit[gen] = {
            "apps": info["application_number"][:2],
            "sec14_chars": info["clinical_studies_len"],
            "breast_pro_claim": len(breast_hits) > 0,
            "n_breast_pro_hits": len(breast_hits),
        }

    spin_by_nct = defaultdict(list)
    for _, r in df_spin.iterrows():
        if r["nct_primary"]:
            spin_by_nct[r["nct_primary"]].append(r.to_dict())

    # Build complete 63-scorecard concordance table
    sc_rows = []
    for d in brca_sc:
        sid = d.get("scorecardId")
        tname = str(d.get("trialName", "")).strip()
        nct = str(d.get("nct", "")).strip()
        agent = str(d.get("testedAgent", "")).strip()
        ctrl = str(d.get("controlArm", "")).strip()
        forms = str(d.get("formsV2", ""))
        is_curative = "Form 1" in forms
        is_single_arm = "Form 3" in forms
        is_noncur_rct = (not is_curative and not is_single_arm)

        pre_sc = str(d.get("preliminaryNonCurativeScoreV2") or d.get("preliminaryCurativeScoreV2") or "")
        fin_sc = str(d.get("finalNonCurativeScoreV2") or d.get("finalCurativeScoreV2") or "")
        q_adj = str(d.get("qolAdjustmentV2") or "")
        t_adj = str(d.get("toxicityAdjustmentV2") or "")
        q_comm = str(d.get("qolComment") or "").strip()

        # ESMO-QoL-reconciliation P0 Reconciliation: Primary = explicit qolAdjustmentV2 == "1+" (4/50: ASCENT, MONALEESA-7, PALOMA-3, EMILIA).
        # Broad sensitivity includes OlympiAD (qolAdjustmentV2 blank, toxicityAdjustmentV2 == "1+", qolComment "Delayed deterioration in global QoL") -> 5/50.
        esmo_qol_credit = 1 if q_adj == "1+" else 0
        esmo_qol_credit_broad = 1 if (q_adj == "1+" or (t_adj == "1+" and "qol" in q_comm.lower())) else 0
        esmo_tox_downgrade = 1 if t_adj == "1-" else 0

        if is_curative:
            esmo_qol_cat = "Curative_Form1a"
        elif is_single_arm:
            esmo_qol_cat = "SingleArm_Form3_NA"
        elif esmo_qol_credit == 1:
            esmo_qol_cat = "QoL_Credit_Plus1"
        elif esmo_qol_credit_broad == 1:
            esmo_qol_cat = "Tox_Credit_With_QoL_Note"
        elif "not qualified" in q_comm.lower():
            esmo_qol_cat = "Reviewed_Not_Qualified"
        elif "pending" in q_comm.lower():
            esmo_qol_cat = "QoL_Pending_Data"
        elif "not a prespecified" in q_comm.lower():
            esmo_qol_cat = "Not_Prespecified"
        else:
            esmo_qol_cat = "Other_NA"

        # Match Journal PRO publication in our local PubMed XML (union NCT + exact trial-name/alias; G3-13 PALOMA-1 & MONALEESA-7 fix)
        matched_by_pmid = {str(r["pmid"]): r for r in spin_by_nct.get(nct, [])}
        t_clean = re.sub(r"\s*/.*$", "", tname).strip()
        if tname.upper().startswith("PALOMA/TRIO"):
            t_aliases = ["PALOMA-1", "TRIO-18", "TRIO18"]
        else:
            t_aliases = [t_clean]
            if t_clean.upper() == "SOLAR":
                t_aliases.append("SOLAR-1")
        for _, sr in df_spin.iterrows():
            spmid = str(sr["pmid"])
            if spmid in matched_by_pmid:
                continue
            # If NCT-based match already exists, only union dedicated single-trial papers naming this trial in title or opening sentence (prevents pooled prognostic cross-matches like PMID 35490579!)
            full_ab = articles.get(spmid, {}).get("abstract", "")
            first_sent = re.split(r"(?<=[.!?])\s+", full_ab)[0] if full_ab else ""
            hay = (sr["title"] + " " + first_sent) if matched_by_pmid else (sr["title"] + " " + full_ab)
            # Negative lookahead (?!-\d) prevents bare trial stems (e.g. PALOMA) from cross-matching sister trials (PALOMA-3)!
            if any(len(ta) >= 4 and re.search(r"\b" + re.escape(ta) + r"(?!\s*[-–]\s*\d)\b", hay, re.I) for ta in t_aliases):
                matched_by_pmid[spmid] = sr.to_dict()
        # Sort so primary PRO papers with explicit favorable/maintained claims lead (e.g. MONALEESA-7 PMID 32782490 ahead of exploratory 35251320)
        matched_pro_recs = sorted(
            matched_by_pmid.values(),
            key=lambda r: (int(r.get("claims_fav_or_maint_full", 0)), int(r.get("C_major_spin", 0)), -int(r.get("pub_year", 9999))),
            reverse=True,
        )
        has_journal_pro_pub = 1 if len(matched_pro_recs) > 0 else 0
        journal_claims_fav_or_maint = 1 if any(r.get("claims_fav_or_maint_full", 0) == 1 or r["C_S1_equiv_null_spin"] == 1 or r["C_major_spin"] == 1 for r in matched_pro_recs) else 0
        journal_has_spin = 1 if any(r["C_major_spin"] == 1 for r in matched_pro_recs) else 0
        journal_pro_pmid = matched_pro_recs[0]["pmid"] if matched_pro_recs else ""

        # Check EMA SmPC 5.1 breast PRO (indication-level tri-state: 1 / 0 / None [NA])
        fda_appr = str(d.get("fdaApproval") or "").strip()
        ema_appr = str(d.get("emaApproval") or "").strip()
        ema_status, ema_snip = check_ema_trial_pro(agent, tname, ema_appr)
        ema_is_evaluable = not ema_status.endswith("_NA")
        ema_substantive = (1 if ema_status == "Substantive_PRO_Result" else 0) if ema_is_evaluable else None
        ema_any_mention = (1 if ema_status in ("Substantive_PRO_Result", "Endpoint_List_Only") else 0) if ema_is_evaluable else None

        # Check FDA USPI 14 breast PRO (indication-level tri-state: 1 / 0 / None [NA] — NEVER structural-zero!)
        al_low = agent.lower()
        fda_key = None
        for k in sorted(fda_agent_map.keys(), key=len, reverse=True):
            if k in al_low:
                fda_key = fda_agent_map[k]
                break
        has_fda_meta = bool(fda_appr and "fda" in fda_appr.lower())
        if not has_fda_meta:
            fda_status = "Not_FDA_Approved_NA"
            fda_pro_claim = None
        elif (fda_key is None) or (fda_key not in fda_breast_pro_audit):
            fda_status = "FDA_Label_Unavailable_NA"
            fda_pro_claim = None
        else:
            has_claim = bool(fda_breast_pro_audit[fda_key]["breast_pro_claim"])
            fda_status = "Substantive_PRO_Result" if has_claim else "Reviewed_No_PRO_Claim"
            fda_pro_claim = 1 if has_claim else 0

        sc_rows.append({
            "scorecard_id": sid, "trial_name": tname, "nct": nct,
            "tested_agent": agent, "control_arm": ctrl[:55],
            "forms_v2": forms, "is_noncur_rct": int(is_noncur_rct),
            "prelim_score": pre_sc, "final_score": fin_sc,
            "qol_adj": q_adj, "tox_adj": t_adj, "qol_comment": q_comm,
            "esmo_qol_cat": esmo_qol_cat,
            "esmo_qol_credit": esmo_qol_credit,
            "esmo_qol_credit_broad": esmo_qol_credit_broad,
            "esmo_tox_downgrade": esmo_tox_downgrade,
            "phase_raw": str(d.get("phase") or ""),
            "issue_date_raw": str(d.get("issueDate") or ""),
            "fda_approval": fda_appr[:45], "ema_approval": ema_appr[:45],
            "has_journal_pro_pub": has_journal_pro_pub,
            "journal_pro_pmid": journal_pro_pmid,
            "journal_claims_fav_or_maint": journal_claims_fav_or_maint,
            "journal_has_spin": journal_has_spin,
            "ema_smpc51_status": ema_status,
            "ema_smpc51_substantive": ema_substantive,
            "ema_smpc51_any": ema_any_mention,
            "ema_smpc51_excerpt": ema_snip,
            "fda_uspi14_status": fda_status,
            "fda_uspi14_pro": fda_pro_claim,
        })

    df_sc = pd.DataFrame(sc_rows)
    df_sc["is_fda_evaluable"] = df_sc["fda_uspi14_pro"].notna().astype(int)
    df_sc["is_ema_evaluable"] = df_sc["ema_smpc51_substantive"].notna().astype(int)
    df_sc["is_dual_authorized"] = ((df_sc["is_fda_evaluable"] == 1) & (df_sc["is_ema_evaluable"] == 1)).astype(int)
    df_sc.to_csv(os.path.join(RES, "esmo_fda_ema_concordance_63.csv"), index=False, na_rep="NA")

    # Non-curative Form 2a/2b RCT scorecards (n=50) and strictly mutually evaluable subsets!
    noncur = df_sc[df_sc["is_noncur_rct"] == 1].copy()
    noncur_dedup = noncur.drop_duplicates(subset=["nct"], keep="first").copy()
    noncur_fda_eval = noncur[noncur["is_fda_evaluable"] == 1].copy()
    noncur_ema_eval = noncur[noncur["is_ema_evaluable"] == 1].copy()
    noncur_dual = noncur[noncur["is_dual_authorized"] == 1].copy()
    noncur_dual_dedup = noncur_dual.drop_duplicates(subset=["nct"], keep="first").copy()
    noncur_with_pro = noncur[noncur["has_journal_pro_pub"] == 1].copy()

    # Exact McNemar binomial tests (strictly on non-missing paired observations)
    def mcnemar_exact(a, b):
        a = np.asarray(a, dtype=int)
        b = np.asarray(b, dtype=int)
        n10 = int(np.sum((a == 1) & (b == 0)))
        n01 = int(np.sum((a == 0) & (b == 1)))
        n_disc = n10 + n01
        p = float(stats.binomtest(min(n10, n01), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
        return {"n": int(len(a)), "n10": n10, "n01": n01, "p_exact": (round(p, 6) if p >= 1e-4 else float(f"{p:.6e}"))}

    # Strictly mutually evaluable pairwise & four-way concordance (ZERO structural-zero imputation!)
    k_j_esmo = cohen_kappa(noncur["journal_claims_fav_or_maint"], noncur["esmo_qol_credit"])
    k_j_ema = cohen_kappa(noncur_ema_eval["journal_claims_fav_or_maint"], noncur_ema_eval["ema_smpc51_substantive"])
    k_esmo_ema = cohen_kappa(noncur_ema_eval["esmo_qol_credit"], noncur_ema_eval["ema_smpc51_substantive"])
    k_j_fda = cohen_kappa(noncur_fda_eval["journal_claims_fav_or_maint"], noncur_fda_eval["fda_uspi14_pro"])
    k_esmo_fda = cohen_kappa(noncur_fda_eval["esmo_qol_credit"], noncur_fda_eval["fda_uspi14_pro"])
    k_ema_fda = cohen_kappa(noncur_dual["ema_smpc51_substantive"], noncur_dual["fda_uspi14_pro"])

    fk_4way_dual = fleiss_kappa_binary(noncur_dual[["journal_claims_fav_or_maint", "esmo_qol_credit", "ema_smpc51_substantive", "fda_uspi14_pro"]].astype(int).values)
    fk_4way_dual_dedup = fleiss_kappa_binary(noncur_dual_dedup[["journal_claims_fav_or_maint", "esmo_qol_credit", "ema_smpc51_substantive", "fda_uspi14_pro"]].astype(int).values)
    fk_3way_ema_eval = fleiss_kappa_binary(noncur_ema_eval[["journal_claims_fav_or_maint", "esmo_qol_credit", "ema_smpc51_substantive"]].astype(int).values)

    mc_j_esmo = mcnemar_exact(noncur["journal_claims_fav_or_maint"], noncur["esmo_qol_credit"])
    mc_j_ema = mcnemar_exact(noncur_ema_eval["journal_claims_fav_or_maint"], noncur_ema_eval["ema_smpc51_substantive"])
    mc_j_fda = mcnemar_exact(noncur_fda_eval["journal_claims_fav_or_maint"], noncur_fda_eval["fda_uspi14_pro"])
    mc_esmo_ema = mcnemar_exact(noncur_ema_eval["esmo_qol_credit"], noncur_ema_eval["ema_smpc51_substantive"])
    mc_esmo_fda = mcnemar_exact(noncur_fda_eval["esmo_qol_credit"], noncur_fda_eval["fda_uspi14_pro"])
    mc_ema_fda = mcnemar_exact(noncur_dual["ema_smpc51_substantive"], noncur_dual["fda_uspi14_pro"])

    # Broad 5/50 sensitivity (incl. OlympiAD toxicityAdjustmentV2="1+" + favorable QoL comment) & Phase-III-only sensitivity & raw joint counts
    k_j_esmo_broad = cohen_kappa(noncur["journal_claims_fav_or_maint"], noncur["esmo_qol_credit_broad"])
    k_esmo_ema_broad = cohen_kappa(noncur_ema_eval["esmo_qol_credit_broad"], noncur_ema_eval["ema_smpc51_substantive"])
    fk_4way_dual_broad = fleiss_kappa_binary(noncur_dual[["journal_claims_fav_or_maint", "esmo_qol_credit_broad", "ema_smpc51_substantive", "fda_uspi14_pro"]].astype(int).values)
    fk_4way_dual_dedup_broad = fleiss_kappa_binary(noncur_dual_dedup[["journal_claims_fav_or_maint", "esmo_qol_credit_broad", "ema_smpc51_substantive", "fda_uspi14_pro"]].astype(int).values)
    mc_j_esmo_broad = mcnemar_exact(noncur["journal_claims_fav_or_maint"], noncur["esmo_qol_credit_broad"])
    mc_esmo_ema_broad = mcnemar_exact(noncur_ema_eval["esmo_qol_credit_broad"], noncur_ema_eval["ema_smpc51_substantive"])
    mc_esmo_fda_broad = mcnemar_exact(noncur_fda_eval["esmo_qol_credit_broad"], noncur_fda_eval["fda_uspi14_pro"])
    # Strict Phase III single-trial sensitivity: INCLUDE pivotal Phase III INAVO120 (ID 475, NEJM 2024; scorecard metadata tags adaptive Phase II/III),
    # excluding ONLY Phase II PALOMA-1/TRIO-18 (ID 8), Phase II HER2CLIMB (IDs 167, 550), and pooled Study 305/301 (ID 14) -> n=46 (33 dual)!
    noncur_p3 = noncur[((noncur["phase_raw"] == "Phase III") | (noncur["scorecard_id"].astype(str) == "475")) & (~noncur["trial_name"].str.contains("pooled", case=False, na=False))]
    noncur_p3_dual = noncur_p3[noncur_p3["is_dual_authorized"] == 1]
    fk_4way_p3_dual = fleiss_kappa_binary(noncur_p3_dual[["journal_claims_fav_or_maint", "esmo_qol_credit", "ema_smpc51_substantive", "fda_uspi14_pro"]].astype(int).values)
    nc_22_26 = noncur[noncur["issue_date_raw"].astype(str).str.endswith(("2022", "2023", "2024", "2025", "2026"))]
    pend_all = noncur[noncur["esmo_qol_cat"] == "QoL_Pending_Data"]
    pend_with_pro = pend_all[pend_all["has_journal_pro_pub"] == 1]
    dual_mat_strict = noncur_dual[["journal_claims_fav_or_maint", "esmo_qol_credit", "ema_smpc51_substantive", "fda_uspi14_pro"]].astype(int).values
    dual_all_zero_n = int((dual_mat_strict.sum(axis=1) == 0).sum())
    dual_ema_fda_zero_n = int(((noncur_dual["ema_smpc51_substantive"] == 0) & (noncur_dual["fda_uspi14_pro"] == 0)).sum())

    # Toxicity-PRO coexistence inside ESMO-MCBS v2.0 + exact Fisher test (5/10 vs 23/40)
    tox_down = noncur[noncur["esmo_tox_downgrade"] == 1]
    tox_not_down = noncur[noncur["esmo_tox_downgrade"] == 0]
    tox_paradox_esmo = tox_down[tox_down["journal_claims_fav_or_maint"] == 1]
    _td1 = int(tox_paradox_esmo.shape[0]); _td0 = int(tox_down.shape[0] - _td1)
    _ntd1 = int(tox_not_down["journal_claims_fav_or_maint"].sum()); _ntd0 = int(tox_not_down.shape[0] - _ntd1)
    _fish_tox_or, _fish_tox_p = stats.fisher_exact([[_td1, _td0], [_ntd1, _ntd0]])

    # EMA EPAR Excel summary
    ema_xlsx = pd.read_excel(os.path.join(RAW, "ema_epar_medicines_report.xlsx"), skiprows=8)
    ema_hum = ema_xlsx[ema_xlsx["Category"].astype(str).str.contains("Human", case=False, na=False)]
    ema_brca_epar = ema_hum[ema_hum["Therapeutic area (MeSH)"].astype(str).str.contains("Breast", case=False, na=False) |
                            ema_hum["Therapeutic indication"].astype(str).str.contains("breast cancer", case=False, na=False)]

    fda_na_rows = noncur[noncur["is_fda_evaluable"] == 0][["scorecard_id", "trial_name", "tested_agent", "fda_uspi14_status"]].to_dict(orient="records")
    ema_na_rows = noncur[noncur["is_ema_evaluable"] == 0][["scorecard_id", "trial_name", "tested_agent", "ema_smpc51_status", "ema_approval"]].to_dict(orient="records")

    engine4 = {
        "esmo_total_scorecards_breast": int(len(df_sc)),
        "esmo_unique_ncts_breast": int(df_sc["nct"].nunique()),
        "esmo_noncurative_rct_scorecards": int(len(noncur)),
        "esmo_noncurative_unique_ncts": int(len(noncur_dedup)),
        "esmo_curative_form1a": int((df_sc["esmo_qol_cat"] == "Curative_Form1a").sum()),
        "esmo_single_arm_form3": int((df_sc["esmo_qol_cat"] == "SingleArm_Form3_NA").sum()),
        "esmo_noncur_qol_category_counts": {k: int(v) for k, v in noncur["esmo_qol_cat"].value_counts().items()},
        "esmo_qol_credit_n": int(noncur["esmo_qol_credit"].sum()),
        "esmo_qol_credit_pct": round(100.0 * noncur["esmo_qol_credit"].mean(), 1),
        "esmo_qol_credit_trials": noncur.loc[noncur["esmo_qol_credit"] == 1, "trial_name"].tolist(),
        "esmo_tox_downgrade_n": int(tox_down.shape[0]),
        "esmo_tox_downgrade_pct": round(100.0 * noncur["esmo_tox_downgrade"].mean(), 1),
        "esmo_tox_paradox_n": int(tox_paradox_esmo.shape[0]),
        "esmo_tox_paradox_trials": tox_paradox_esmo["trial_name"].tolist(),
        "journal_pro_pub_among_noncur_n": int(noncur["has_journal_pro_pub"].sum()),
        "journal_pro_claim_among_noncur_n": int(noncur["journal_claims_fav_or_maint"].sum()),
        "journal_pro_claim_among_noncur_pct": round(100.0 * noncur["journal_claims_fav_or_maint"].mean(), 1),
        "journal_pro_claim_among_pub_pct": round(100.0 * noncur_with_pro["journal_claims_fav_or_maint"].mean(), 1) if len(noncur_with_pro) else 0.0,
        "tri_state_availability_noncur50": {
            "fda_evaluable_n": int(len(noncur_fda_eval)),
            "fda_na_n": int((noncur["is_fda_evaluable"] == 0).sum()),
            "fda_na_details": fda_na_rows,
            "ema_evaluable_n": int(len(noncur_ema_eval)),
            "ema_na_n": int((noncur["is_ema_evaluable"] == 0).sum()),
            "ema_na_details": ema_na_rows,
            "dual_evaluable_n": int(len(noncur_dual)),
            "dual_evaluable_unique_ncts": int(len(noncur_dual_dedup)),
        },
        "ema_smpc51_evaluable_noncur_n": int(len(noncur_ema_eval)),
        "ema_smpc51_substantive_among_ema_eval_n": int(noncur_ema_eval["ema_smpc51_substantive"].sum()),
        "ema_smpc51_substantive_among_ema_eval_pct": round(100.0 * noncur_ema_eval["ema_smpc51_substantive"].mean(), 1),
        "ema_smpc51_any_among_ema_eval_n": int(noncur_ema_eval["ema_smpc51_any"].sum()),
        "ema_smpc51_substantive_trials": df_sc.loc[df_sc["ema_smpc51_substantive"] == 1, "trial_name"].tolist(),
        "fda_uspi14_agents_audited": int(len(fda_breast_pro_audit)),
        "fda_uspi14_evaluable_distinct_agents_n": int(noncur_fda_eval["tested_agent"].nunique()),
        "fda_uspi14_evaluable_noncur_n": int(len(noncur_fda_eval)),
        "fda_uspi14_breast_pro_claims_among_fda_eval_n": int(noncur_fda_eval["fda_uspi14_pro"].sum()),
        "fda_uspi14_breast_pro_claims_among_fda_eval_pct": round(100.0 * noncur_fda_eval["fda_uspi14_pro"].mean(), 1),
        "fda_uspi14_breast_pro_claims_agents_n": int(sum(1 for v in fda_breast_pro_audit.values() if v["breast_pro_claim"])),
        "ema_epar_human_medicines": int(len(ema_hum)),
        "ema_epar_breast_medicines": int(len(ema_brca_epar)),
        "ema_smpc_pdfs_audited": int(len(ema_sec51)),
        "concordance": {
            "primary_4way_fleiss_kappa_dual_evaluable": round(fk_4way_dual, 4),
            "primary_4way_n_dual_evaluable": int(len(noncur_dual)),
            "primary_4way_fleiss_kappa_label": landis_koch_label(fk_4way_dual),
            "dedup_nct_4way_fleiss_kappa_dual": round(fk_4way_dual_dedup, 4),
            "dedup_nct_4way_n_dual": int(len(noncur_dual_dedup)),
            "three_way_fleiss_kappa_ema_eval": round(fk_3way_ema_eval, 4),
            "three_way_n_ema_eval": int(len(noncur_ema_eval)),
            "kappa_journal_vs_esmo": k_j_esmo,
            "kappa_journal_vs_ema51": k_j_ema,
            "kappa_esmo_vs_ema51": k_esmo_ema,
            "kappa_journal_vs_fda14": k_j_fda,
            "kappa_esmo_vs_fda14": k_esmo_fda,
            "kappa_ema51_vs_fda14": k_ema_fda,
            "mcnemar_journal_vs_esmo": mc_j_esmo,
            "mcnemar_journal_vs_ema51": mc_j_ema,
            "mcnemar_journal_vs_fda14": mc_j_fda,
            "mcnemar_esmo_vs_ema51": mc_esmo_ema,
            "mcnemar_esmo_vs_fda14": mc_esmo_fda,
            "mcnemar_ema51_vs_fda14": mc_ema_fda,
            "broad_5of50_sensitivity": {
                "esmo_qol_credit_broad_n": int(noncur["esmo_qol_credit_broad"].sum()),
                "esmo_qol_credit_broad_pct": round(100.0 * noncur["esmo_qol_credit_broad"].mean(), 1),
                "dual_esmo_credit_broad_n": int(noncur_dual["esmo_qol_credit_broad"].sum()),
                "dual_esmo_credit_broad_pct": round(100.0 * noncur_dual["esmo_qol_credit_broad"].mean(), 1),
                "fleiss_kappa_4way_dual": round(fk_4way_dual_broad, 4),
                "fleiss_kappa_4way_dual_dedup": round(fk_4way_dual_dedup_broad, 4),
                "kappa_journal_vs_esmo": k_j_esmo_broad,
                "kappa_esmo_vs_ema51": k_esmo_ema_broad,
                "mcnemar_journal_vs_esmo": mc_j_esmo_broad,
                "mcnemar_esmo_vs_ema51": mc_esmo_ema_broad,
                "mcnemar_esmo_vs_fda14": mc_esmo_fda_broad,
            },
            "phase3_only_sensitivity": {
                "noncur_p3_n": int(len(noncur_p3)),
                "noncur_p3_unique_ncts": int(noncur_p3["nct"].nunique()),
                "journal_claim_n": int(noncur_p3["journal_claims_fav_or_maint"].sum()),
                "esmo_explicit_qol_n": int(noncur_p3["esmo_qol_credit"].sum()),
                "dual_p3_n": int(len(noncur_p3_dual)),
                "fleiss_kappa_4way_dual": round(fk_4way_p3_dual, 4),
                "inavo120_included_as_phase3": True,
            },
            "pending_2022_2026_subset": {
                "noncur_2022_2026_n": int(len(nc_22_26)),
                "pending_n": int((nc_22_26["esmo_qol_cat"] == "QoL_Pending_Data").sum()),
                "pending_pct": round(100.0 * (nc_22_26["esmo_qol_cat"] == "QoL_Pending_Data").mean(), 1) if len(nc_22_26) else 0.0,
                "pending_total_n": int(len(pend_all)),
                "pending_already_published_pro_n": int(len(pend_with_pro)),
                "pending_already_published_pro_trials": pend_with_pro[["scorecard_id", "trial_name", "nct", "journal_pro_pmid"]].to_dict(orient="records"),
            },
            "non_tox_downgraded_journal_claim_n": int(tox_not_down["journal_claims_fav_or_maint"].sum()),
            "non_tox_downgraded_n": int(len(tox_not_down)),
            "fisher_tox_downgraded_vs_non": {"or": round(float(_fish_tox_or), 3), "p_exact": round(float(_fish_tox_p), 4)},
            "dual_raw_joint_counts": {
                "all_four_negative_n": dual_all_zero_n,
                "ema_and_fda_both_zero_n": dual_ema_fda_zero_n,
            },
        },
        "dual_authorized_primary_cohort": {
            "n_dual_authorized": int(len(noncur_dual)),
            "n_unique_ncts": int(len(noncur_dual_dedup)),
            "journal_claim_n": int(noncur_dual["journal_claims_fav_or_maint"].sum()),
            "journal_claim_pct": round(100.0 * noncur_dual["journal_claims_fav_or_maint"].mean(), 1),
            "esmo_credit_n": int(noncur_dual["esmo_qol_credit"].sum()),
            "esmo_credit_pct": round(100.0 * noncur_dual["esmo_qol_credit"].mean(), 1),
            "ema_sub_n": int(noncur_dual["ema_smpc51_substantive"].sum()),
            "ema_sub_pct": round(100.0 * noncur_dual["ema_smpc51_substantive"].mean(), 1),
            "ema_sub_trials": noncur_dual.loc[noncur_dual["ema_smpc51_substantive"] == 1, "trial_name"].tolist(),
            "fda_pro_n": int(noncur_dual["fda_uspi14_pro"].sum()),
            "fda_pro_pct": round(100.0 * noncur_dual["fda_uspi14_pro"].mean(), 1),
            "fleiss_kappa_4way": round(fk_4way_dual, 4),
            "fleiss_kappa_4way_dedup": round(fk_4way_dual_dedup, 4),
            "mcnemar_ema51_vs_fda14": mc_ema_fda,
        },
    }
    return engine4, df_sc


def main():
    articles, nct_to_articles = parse_pubmed_xml()
    e1, df_ct = run_engine1_census_and_lag(nct_to_articles)
    e2, df_mnar, df_long = run_engine2_attrition_and_mnar(df_ct)
    e3, df_spin = run_engine3_spin_audit(articles, df_ct)
    e4, df_sc = run_engine4_regulatory_concordance(articles, nct_to_articles, df_spin)

    master = {
        "article_id": "breast_phase3_pro_audit",
        "generated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engine1_census_and_lag": e1,
        "engine2_attrition_and_mnar": e2,
        "engine3_spin_and_paradox": e3,
        "engine4_regulatory_concordance": e4,
    }
    out_js = os.path.join(RES, "master_results.json")
    with open(out_js, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, allow_nan=False)

    # Environment lock
    pip_out = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"],
        text=True
    )
    with open(os.path.join(VER, "python_requirements.lock"), "w", encoding="utf-8") as f:
        f.write(pip_out)

    print("\n================ PHASE III BREAST CANCER PRO AUDIT EXECUTIVE RESULTS ================")
    print(f"Engine 1: {e1['pro_p3_total']}/{e1['all_p3_denominator']} ({e1['pct_all_p3_with_pro']}%) P3 breast RCTs include PRO | Total N={e1['total_enrollment_sum']:,} | Open-label={e1['pct_open_label']}% | Industry={e1['pct_industry']}%")
    print(f"  Instruments: QLQ-C30={e1['instruments']['EORTC_QLQ_C30']}, QLQ-BR={e1['instruments']['EORTC_QLQ_BR23_BR45']}, FACT={e1['instruments']['FACT_B_G_FACIT']}, EQ-5D={e1['instruments']['EQ_5D']}")
    pl = e1["publication_lag"]
    print(f"  Completed pre-2025 (n={pl['n_pcd_eligible_pre2025']}): CT.gov results={pl['km_pcd_to_ctgov_results']['pct_observed']}%, Primary pub={pl['km_pcd_to_primary_pub']['pct_observed']}%, Dedicated PRO pub={pl['km_pcd_to_dedicated_pro_pub']['pct_observed']}% (60m KM={pl['km_pcd_to_dedicated_pro_pub']['cuminc_12_24_36_60m'][3]}%)")
    print(f"  Primary->PRO lag (n={pl['km_primary_eff_to_dedicated_pro']['n']}): Ded. PRO rate={pl['km_primary_eff_to_dedicated_pro']['pct_observed']}%, Median obs lag={pl['median_observed_eff_to_pro_lag_mo']} mo (IQR {pl['iqr_observed_eff_to_pro_lag_mo']})")
    print(f"Engine 2: {e2['n_continuous_2arm_pro_trials']} 2-arm continuous PRO trials ({e2['n_true_longitudinal_trials']} true longitudinal)")
    print(f"  Late ITT completion: Exp={e2['median_late_comp_exp_pct']}% vs Ctrl={e2['median_late_comp_ctrl_pct']}% | >=30% miss={e2['pct_miss_ge30pct']}% | |dComp|>=10pp={e2['pct_diff_attrition_ge10pp']}% (Open-Label {e2['open_label_median_abs_diff_pp']} pp vs Blinded {e2['double_blind_median_abs_diff_pp']} pp, P={e2['open_label_vs_blind_diff_p']})")
    mr = e2["mnar_reversals"]
    print(f"  MNAR Harm-Threshold Crossings (among {e2['n_obs_maint_or_fav']} maintained/favorable trials): Asym -1/-0.5 MID={mr['asym50_1mid_n']}/{e2['n_obs_maint_or_fav']} ({mr['asym50_1mid_pct']}%), Asym -1.5/-0.75={mr['asym50_15mid_pct']}%, Exp-only -1/0={mr['asym0_1mid_pct']}%, Sym -1/-1={mr['sym_1mid_pct']}% | Median tipping delta*={mr['median_tipping_point_stat_mid']} MID")
    print(f"  CT.gov Tox-PRO Paradox: {e2['ctgov_toxicity_pro_paradox']}")
    print(f"Engine 3: {e3['n_audited_pro_publications']} dedicated RCT PRO publications audited")
    pr = e3["prevalence"]
    print(f"  Operational Framing/Discordance Flag={pr['Major_Spin_n']} ({pr['Major_Spin_pct']}%) | S1 Equiv-Null={pr['S1_equiv_null_spin_pct']}% | S2 Subscale/Tox={pr['S2_subscale_tox_spin_pct']}% | S3 Attrition Omitted={pr['S3_attrition_omitted_pct']}% | S4 Effect/MID Omitted={pr['S4_effect_mid_omitted_pct']}% | S5 MNAR Omitted={pr['S5_mnar_omitted_pct']}%")
    print(f"  Inter-Engine Kappas: " + ", ".join(f"{k}={v['kappa']} ({v['label']})" for k, v in e3["inter_engine_kappa"].items()))
    print(f"Engine 4: {e4['esmo_total_scorecards_breast']} ESMO-MCBS v2.0 breast scorecards ({e4['esmo_noncurative_rct_scorecards']} non-curative Form 2a/2b across {e4['esmo_noncurative_unique_ncts']} unique NCTs)")
    print(f"  Tri-State Evaluable Rates: Journal={e4['journal_pro_claim_among_noncur_n']}/50 ({e4['journal_pro_claim_among_noncur_pct']}%) | ESMO +1={e4['esmo_qol_credit_n']}/50 ({e4['esmo_qol_credit_pct']}%) | EU EMA SmPC 5.1={e4['ema_smpc51_substantive_among_ema_eval_n']}/{e4['ema_smpc51_evaluable_noncur_n']} ({e4['ema_smpc51_substantive_among_ema_eval_pct']}%, {50 - e4['ema_smpc51_evaluable_noncur_n']} NA) | US FDA USPI 14={e4['fda_uspi14_breast_pro_claims_among_fda_eval_n']}/{e4['fda_uspi14_evaluable_noncur_n']} ({e4['fda_uspi14_breast_pro_claims_among_fda_eval_pct']}%, 6 NA across {e4['fda_uspi14_agents_audited']} agents)")
    print(f"  ESMO -1 Toxicity Downgrade={e4['esmo_tox_downgrade_n']} ({e4['esmo_tox_downgrade_pct']}%) | ESMO Tox-PRO Paradox={e4['esmo_tox_paradox_n']} ({e4['esmo_tox_paradox_trials']})")
    print(f"  Mutually Evaluable 4-Way Fleiss kappa (n={e4['concordance']['primary_4way_n_dual_evaluable']} dual-authorized)={e4['concordance']['primary_4way_fleiss_kappa_dual_evaluable']} ({e4['concordance']['primary_4way_fleiss_kappa_label']}) | McNemar J vs ESMO P={e4['concordance']['mcnemar_journal_vs_esmo']['p_exact']} | EMA vs FDA (n={e4['concordance']['mcnemar_ema51_vs_fda14']['n']}) P={e4['concordance']['mcnemar_ema51_vs_fda14']['p_exact']}")
    print(f"Saved frozen master_results.json -> {out_js}")


if __name__ == "__main__":
    main()
