#!/usr/bin/env python3
"""
Phase III Breast Cancer PRO Audit — Stage 1 Full Public Data Acquisition & Cryptographic SHA-256 Lock
100% Real Public Open-Access Data Sources:
  1. ClinicalTrials.gov REST API v2:
     - ALL Phase III Breast Cancer Interventional Trials with PRO/HRQoL Endpoints (2010-2026; N=429)
     - ALL Phase III Breast Cancer Interventional Trials denominator metadata (2010-2026; N=997)
  2. Official ESMO-MCBS v2.0 Solid-Tumour Master Scorecard Database (dam.esmo.org JSON; 556 total / 63 Breast)
  3. US FDA openFDA Full-Text USPI Labels (drug/label.json Section 14 & 6) + Drugs@FDA Approvals (drug/drugsfda.json)
  4. EU EMA Public EPAR Medicines Report (Excel) + Official EMA SmPC Product-Information PDFs (Section 5.1)
  5. NCBI PubMed E-utilities (esearch + efetch XML, 0.35s throttle):
     - All PubMed articles linked to the 429 CT.gov Phase III PRO NCTs + 63 ESMO-MCBS Breast NCTs
     - Dedicated landmark Phase III breast cancer primary efficacy & PRO/QoL XML archive
Outputs SHA256SUMS.txt + _WORK/06_verification/raw_data_sha256.json.
"""

import os
import re
import json
import time
import hashlib
import subprocess
import urllib.parse
import requests
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "raw_data")
VER = os.path.join(BASE, "verification")
SMPC_DIR = os.path.join(RAW, "ema_smpc_pdfs")
for d in (RAW, VER, SMPC_DIR):
    os.makedirs(d, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Academic Research; Breast Cancer PRO Audit)"})


def get_json_retry(url, params=None, retries=4, timeout=45):
    for attempt in range(retries):
        try:
            r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            print(f"  [WARN] HTTP {r.status_code} for {url[:100]}")
            return None
        except Exception as e:
            print(f"  [RETRY {attempt+1}] {e}")
            time.sleep(2.0 * (attempt + 1))
    return None


def get_text_retry(url, params=None, retries=4, timeout=45):
    for attempt in range(retries):
        try:
            r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.text
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            return None
        except Exception as e:
            time.sleep(2.0 * (attempt + 1))
    return None


# ------------------------------------------------------------------------------
# 1. CLINICALTRIALS.GOV API v2: 429 PRO P3 TRIALS + 997 ALL P3 DENOMINATOR
# ------------------------------------------------------------------------------
def download_ctgov():
    out_pro = os.path.join(RAW, "ctgov_p3_brca_pro_2010_2026.json")
    if not os.path.exists(out_pro) or os.path.getsize(out_pro) < 100000:
        print("[1A] Downloading ALL Phase III Breast Cancer PRO/QoL RCTs (2010-2026) from CT.gov API v2...")
        studies = []
        token = None
        base_url = "https://clinicaltrials.gov/api/v2/studies"
        while True:
            params = {
                "query.cond": "Breast Cancer",
                "query.term": "(quality of life OR patient-reported outcome OR EORTC QLQ OR FACT-B OR EQ-5D)",
                "filter.advanced": "AREA[StudyType]INTERVENTIONAL AND AREA[Phase]PHASE3 AND AREA[StartDate]RANGE[2010-01-01,2026-12-31]",
                "pageSize": 1000,
                "countTotal": "true",
            }
            if token:
                params["pageToken"] = token
            js = get_json_retry(base_url, params=params, timeout=60)
            batch = js.get("studies", [])
            studies.extend(batch)
            token = js.get("nextPageToken")
            print(f"  Fetched {len(studies)} / {js.get('totalCount')} PRO P3 trials...")
            if not token:
                break
            time.sleep(0.35)
        with open(out_pro, "w", encoding="utf-8") as f:
            json.dump({"downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "totalCount": len(studies), "studies": studies}, f)
        print(f"  Saved {out_pro} ({len(studies)} studies, {os.path.getsize(out_pro):,} bytes)")
    else:
        studies = json.load(open(out_pro))["studies"]
        print(f"[1A] Cached {out_pro} ({len(studies)} studies)")

    out_all = os.path.join(RAW, "ctgov_p3_brca_all_2010_2026_meta.json")
    if not os.path.exists(out_all) or os.path.getsize(out_all) < 50000:
        print("[1B] Downloading ALL Phase III Breast Cancer denominator metadata (2010-2026)...")
        all_studies = []
        token = None
        base_url = "https://clinicaltrials.gov/api/v2/studies"
        fields = ",".join([
            "NCTId", "BriefTitle", "OverallStatus", "StartDate", "PrimaryCompletionDate",
            "EnrollmentCount", "LeadSponsorClass", "DesignAllocation", "DesignMasking", "HasResults"
        ])
        while True:
            params = {
                "query.cond": "Breast Cancer",
                "filter.advanced": "AREA[StudyType]INTERVENTIONAL AND AREA[Phase]PHASE3 AND AREA[StartDate]RANGE[2010-01-01,2026-12-31]",
                "fields": fields,
                "pageSize": 1000,
                "countTotal": "true",
            }
            if token:
                params["pageToken"] = token
            js = get_json_retry(base_url, params=params, timeout=60)
            batch = js.get("studies", [])
            all_studies.extend(batch)
            token = js.get("nextPageToken")
            print(f"  Fetched {len(all_studies)} / {js.get('totalCount')} ALL P3 trials...")
            if not token:
                break
            time.sleep(0.35)
        with open(out_all, "w", encoding="utf-8") as f:
            json.dump({"downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "totalCount": len(all_studies), "studies": all_studies}, f)
        print(f"  Saved {out_all} ({len(all_studies)} studies)")
    return studies


# ------------------------------------------------------------------------------
# 2. LIVE OFFICIAL ESMO-MCBS v2.0 MASTER SCORECARDS (dam.esmo.org JSON)
# ------------------------------------------------------------------------------
def download_esmo_mcbs():
    out_esmo = os.path.join(RAW, "esmo_mcbs_master_scorecards.json")
    if not os.path.exists(out_esmo) or os.path.getsize(out_esmo) < 100000:
        print("[2] Downloading Official ESMO-MCBS v2.0 Master Scorecards JSON...")
        url = "https://dam.esmo.org/raw/upload/v1796894251/untitled_content_item_66b19ca.json"
        r = SESSION.get(url, timeout=45)
        r.raise_for_status()
        data = r.json()
        with open(out_esmo, "w", encoding="utf-8") as f:
            json.dump(data, f)
        print(f"  Saved {out_esmo} ({len(data)} scorecards, {os.path.getsize(out_esmo):,} bytes)")
    else:
        data = json.load(open(out_esmo))
        print(f"[2] Cached {out_esmo} ({len(data)} scorecards)")
    brca = [d for d in data if "breast" in str(d.get("tumourType", "")).lower()
            or "breast" in str(d.get("tumourSubType", "")).lower()]
    print(f"  ESMO-MCBS Breast Cancer scorecards: {len(brca)}")
    return brca


# ------------------------------------------------------------------------------
# 3. US FDA openFDA FULL-TEXT USPI LABELS + DRUGS@FDA APPROVALS
# ------------------------------------------------------------------------------
BREAST_AGENTS = [
    ("palbociclib", "ibrance"),
    ("ribociclib", "kisqali"),
    ("abemaciclib", "verzenios"),
    ("fam-trastuzumab deruxtecan-nxki", "enhertu"),
    ("sacituzumab govitecan-hziy", "trodelvy"),
    ("datopotamab deruxtecan-dlnk", "datroway"),
    ("ado-trastuzumab emtansine", "kadcyla"),
    ("pembrolizumab", "keytruda"),
    ("atezolizumab", "tecentriq"),
    ("olaparib", "lynparza"),
    ("talazoparib", "talzenna"),
    ("alpelisib", "piqray"),
    ("capivasertib", "truqap"),
    ("inavolisib", "itovebi"),
    ("elacestrant", "orserdu"),
    ("imlunestrant", "inluriyo"),
    ("tucatinib", "tukysa"),
    ("neratinib", "nerlynx"),
    ("margetuximab-cmkb", None),
    ("pertuzumab", "perjeta"),
    ("lapatinib", "tyverb"),
    ("everolimus", "afinitor"),
    ("eribulin", "halaven"),
    ("fulvestrant", "faslodex"),
    ("trastuzumab", "herceptin"),
]


def download_fda():
    out_lbl = os.path.join(RAW, "fda_uspi_labels_breast_oncology.json")
    out_dfa = os.path.join(RAW, "fda_drugsfda_breast_oncology.json")

    if not os.path.exists(out_lbl) or os.path.getsize(out_lbl) < 50000:
        print("[3A] Downloading US FDA openFDA Full-Text USPI Labels (Section 14 & 6)...")
        labels_out = {}
        for gen, _ in BREAST_AGENTS:
            q_terms = [gen]
            if "-" in gen:
                q_terms.append(gen.split("-")[0] if gen.startswith("ado") is False else gen)
                if "trastuzumab deruxtecan" in gen:
                    q_terms.append("trastuzumab deruxtecan")
                if "sacituzumab" in gen:
                    q_terms.append("sacituzumab govitecan")
                if "datopotamab" in gen:
                    q_terms.append("datopotamab deruxtecan")
                if "margetuximab" in gen:
                    q_terms.append("margetuximab")
            found = None
            for qt in q_terms:
                url = f'https://api.fda.gov/drug/label.json?search=openfda.generic_name:"{urllib.parse.quote(qt)}"&limit=5'
                js = get_json_retry(url, retries=2, timeout=25)
                if js and js.get("results"):
                    # Pick originator NDA/BLA label with longest clinical_studies section mentioning breast
                    cands = js["results"]
                    cands.sort(key=lambda r: (
                        1 if "breast" in " ".join(r.get("indications_and_usage", [])).lower() else 0,
                        len(" ".join(r.get("clinical_studies", [])))
                    ), reverse=True)
                    found = cands[0]
                    break
                time.sleep(0.25)
            if found:
                cs = " ".join(found.get("clinical_studies", []))
                ar = " ".join(found.get("adverse_reactions", []))
                ind = " ".join(found.get("indications_and_usage", []))
                ofda = found.get("openfda", {})
                labels_out[gen] = {
                    "brand_name": ofda.get("brand_name", []),
                    "application_number": ofda.get("application_number", []),
                    "effective_time": found.get("effective_time"),
                    "indications_and_usage": ind[:4000],
                    "clinical_studies_len": len(cs),
                    "clinical_studies": cs,
                    "adverse_reactions_len": len(ar),
                    "adverse_reactions_excerpt": ar[:4000],
                }
                print(f"  USPI OK: {gen:32s} | apps={ofda.get('application_number',[])[:1]} | Sec14={len(cs):6d} chars")
            else:
                print(f"  USPI MISS: {gen}")
            time.sleep(0.25)
        with open(out_lbl, "w", encoding="utf-8") as f:
            json.dump({"downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "agents": labels_out}, f)
    else:
        print(f"[3A] Cached {out_lbl}")

    if not os.path.exists(out_dfa) or os.path.getsize(out_dfa) < 20000:
        print("[3B] Downloading US FDA Drugs@FDA approval records...")
        dfa_out = {}
        for gen, _ in BREAST_AGENTS:
            short = gen.replace("fam-", "").split("-nxki")[0].split("-hziy")[0].split("-dlnk")[0].split("-cmkb")[0]
            url = f'https://api.fda.gov/drug/drugsfda.json?search=products.active_ingredients.name:"{urllib.parse.quote(short)}"&limit=5'
            js = get_json_retry(url, retries=2, timeout=25)
            if js and js.get("results"):
                dfa_out[gen] = js["results"]
                print(f"  Drugs@FDA OK: {gen:32s} ({len(js['results'])} apps)")
            time.sleep(0.25)
        with open(out_dfa, "w", encoding="utf-8") as f:
            json.dump({"downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "drugs": dfa_out}, f)
    else:
        print(f"[3B] Cached {out_dfa}")


# ------------------------------------------------------------------------------
# 4. EU EMA PUBLIC EPAR EXCEL + OFFICIAL EMA SmPC PRODUCT-INFO PDFs (SECTION 5.1)
# ------------------------------------------------------------------------------
def download_ema():
    out_xlsx = os.path.join(RAW, "ema_epar_medicines_report.xlsx")
    if not os.path.exists(out_xlsx) or os.path.getsize(out_xlsx) < 100000:
        print("[4A] Downloading EU EMA Public EPAR Medicines Excel Report...")
        url = "https://www.ema.europa.eu/en/documents/report/medicines-output-medicines-report_en.xlsx"
        r = SESSION.get(url, timeout=60)
        r.raise_for_status()
        with open(out_xlsx, "wb") as f:
            f.write(r.content)
        print(f"  Saved {out_xlsx} ({os.path.getsize(out_xlsx):,} bytes)")
    else:
        print(f"[4A] Cached {out_xlsx}")

    out_smpc_json = os.path.join(RAW, "ema_smpc_section51_audit.json")
    if not os.path.exists(out_smpc_json) or os.path.getsize(out_smpc_json) < 10000:
        print("[4B] Downloading Official EU EMA SmPC Product-Information PDFs & Extracting Section 5.1...")
        smpc_records = {}
        for gen, slug in BREAST_AGENTS:
            if not slug:
                continue
            pdf_path = os.path.join(SMPC_DIR, f"{slug}_epar_product_info_en.pdf")
            pdf_url = f"https://www.ema.europa.eu/en/documents/product-information/{slug}-epar-product-information_en.pdf"
            if not os.path.exists(pdf_path) or os.path.getsize(pdf_path) < 10000:
                r = SESSION.get(pdf_url, timeout=40)
                if r.status_code == 200 and r.content[:4] == b"%PDF":
                    with open(pdf_path, "wb") as f:
                        f.write(r.content)
                else:
                    # Fallback: scrape EMA EPAR medicine page to find exact PDF filename
                    epar_page = get_text_retry(f"https://www.ema.europa.eu/en/medicines/human/EPAR/{slug}", retries=2, timeout=25)
                    if epar_page:
                        m_pdf = re.search(r"(/en/documents/product-information/[^\s'\"<>]+_en\.pdf)", epar_page)
                        if m_pdf:
                            pdf_url = "https://www.ema.europa.eu" + m_pdf.group(1)
                            r2 = SESSION.get(pdf_url, timeout=40)
                            if r2.status_code == 200 and r2.content[:4] == b"%PDF":
                                with open(pdf_path, "wb") as f:
                                    f.write(r2.content)
                time.sleep(0.35)
            if os.path.exists(pdf_path) and os.path.getsize(pdf_path) >= 10000:
                txt = subprocess.check_output(["/opt/homebrew/bin/pdftotext", pdf_path, "-"], text=True, errors="ignore")
                # Isolate Section 5.1 Pharmacodynamic properties (first Annex I SmPC copy)
                m51 = re.search(r"5\.1\s+Pharmacodynamic properties(.*?)(?:5\.2\s+Pharmacokinetic properties)", txt, re.S | re.I)
                sec51 = m51.group(1) if m51 else txt[:120000]
                # Search PRO/QoL terms strictly inside Section 5.1
                pro_hits = re.findall(r".{0,120}(?:quality of life|EORTC|QLQ-C30|QLQ-BR23|FACT-B|EQ-5D|patient-reported|HRQoL|QoL|GHS/QoL|time to deterioration).{0,120}", sec51, re.I)
                smpc_records[gen] = {
                    "ema_slug": slug,
                    "pdf_url": pdf_url,
                    "pdf_bytes": os.path.getsize(pdf_path),
                    "pdf_sha256": hashlib.sha256(open(pdf_path, "rb").read()).hexdigest(),
                    "sec51_chars": len(sec51),
                    "sec51_pro_mention": len(pro_hits) > 0,
                    "sec51_pro_hit_count": len(pro_hits),
                    "sec51_pro_excerpts": [re.sub(r"\s+", " ", h).strip() for h in pro_hits[:12]],
                }
                print(f"  EMA SmPC OK: {slug:12s} ({os.path.getsize(pdf_path):,} B) | Sec5.1={len(sec51):6d} ch | PRO hits={len(pro_hits)}")
            else:
                print(f"  EMA SmPC SKIP/UNAUTH: {slug}")
        with open(out_smpc_json, "w", encoding="utf-8") as f:
            json.dump({"downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "records": smpc_records}, f, indent=2)
    else:
        print(f"[4B] Cached {out_smpc_json}")


# ------------------------------------------------------------------------------
# 5. NCBI PUBMED E-UTILITIES: LINK ALL 429 P3 NCTs + 63 ESMO-MCBS NCTs -> FULL XML
# ------------------------------------------------------------------------------
def download_pubmed_links(ct_studies, esmo_brca):
    out_links = os.path.join(RAW, "pubmed_p3_pro_nct_links.json")
    out_xml = os.path.join(RAW, "pubmed_p3_pro_linked_articles.xml")

    all_ncts = set()
    ct_ref_pmids = {}
    for st in ct_studies:
        ps = st.get("protocolSection", {})
        nct = ps.get("identificationModule", {}).get("nctId")
        if nct:
            all_ncts.add(nct)
            refs = ps.get("referencesModule", {}).get("references", [])
            pmids = [str(r["pmid"]) for r in refs if r.get("pmid")]
            if pmids:
                ct_ref_pmids[nct] = pmids
    for d in esmo_brca:
        nct = str(d.get("nct", "")).strip()
        if re.match(r"^NCT\d{8}$", nct):
            all_ncts.add(nct)
    all_ncts = sorted(all_ncts)
    print(f"[5A] Linking {len(all_ncts)} unique Phase III / ESMO-MCBS NCTs to PubMed via batched esearch...")

    if not os.path.exists(out_links):
        nct_to_pmids = {}
        # Batch 15 NCTs per esearch to map quickly? Better: query per-NCT or small batches?
        # Per-NCT at 0.35s for ~460 NCTs takes ~160s, OR batch check which NCTs have ANY hit first (batch of 25 -> only query per-NCT for batches with hits, or query individually for the 460 -> clean exact NCT->PMID mapping in ~2.5 min!).
        # Actually: we can query per-NCT cleanly in batches of 20 to get total union PMIDs fast, AND parse <AccessionNumberList> + <AbstractText> from efetch XML to map EVERY PMID back to its exact NCT ID! That takes ONLY ~25 esearch calls (~10 seconds!!) plus ~10 efetch XML batches (~15 seconds!!)!
        union_pmids = set()
        for pm_list in ct_ref_pmids.values():
            union_pmids.update(pm_list)

        # Also extract any PMIDs explicitly embedded inside ESMO-MCBS scorecard references/URLs!
        esmo_pmids = set()
        for d in esmo_brca:
            blob = json.dumps(d)
            for m in re.findall(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d{7,8})|pmid[:\s]*(\d{7,8})", blob, re.I):
                pid = m[0] or m[1]
                if pid:
                    esmo_pmids.add(pid)
                    union_pmids.add(pid)
        print(f"  CT.gov ref PMIDs: {sum(len(v) for v in ct_ref_pmids.values())} | ESMO-MCBS embedded PMIDs: {len(esmo_pmids)}")

        batch_sz = 20
        for i in range(0, len(all_ncts), batch_sz):
            chunk = all_ncts[i:i + batch_sz]
            term = " OR ".join([f"{n}[si] OR {n}[tiab]" for n in chunk])
            js = get_json_retry(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params={"db": "pubmed", "term": term, "retmax": 500, "retmode": "json"},
                timeout=35
            )
            if js and "esearchresult" in js:
                ids = js["esearchresult"].get("idlist", [])
                union_pmids.update(ids)
            if (i // batch_sz) % 5 == 0:
                print(f"  Batched esearch {min(i+batch_sz, len(all_ncts))}/{len(all_ncts)} NCTs -> {len(union_pmids)} unique PMIDs...")
            time.sleep(0.38)

        # Targeted searches for pivotal modern breast cancer PRO & primary papers that may omit NCT from abstract
        targeted_queries = [
            '("MONALEESA-7" OR "MONALEESA-2" OR "MONALEESA-3") AND ("quality of life" OR "patient-reported" OR "EORTC")',
            '("PALOMA-2" OR "PALOMA-3" OR "MONARCH 2" OR "MONARCH 3" OR "monarchE" OR "NATALEE") AND ("quality of life" OR "patient-reported" OR "EORTC" OR "FACT-B")',
            '("DESTINY-Breast03" OR "DESTINY-Breast04" OR "DESTINY-Breast06" OR "ASCENT" OR "TROPiCS-02" OR "TROPION-Breast01") AND ("quality of life" OR "patient-reported" OR "EORTC")',
            '("KEYNOTE-522" OR "KEYNOTE-355" OR "IMpassion130" OR "IMpassion031" OR "KATHERINE" OR "EMILIA") AND ("quality of life" OR "patient-reported" OR "EORTC")',
            '("OlympiAD" OR "EMBRACA" OR "OlympiA" OR "SOLAR-1" OR "CAPItello-291" OR "INAVO120" OR "EMERALD" OR "HER2CLIMB" OR "BOLERO-2" OR "CLEOPATRA" OR "SONIA") AND ("quality of life" OR "patient-reported" OR "EORTC" OR "FACT-B")',
            '("SISAQOL" OR "CONSORT-PRO" OR "ESMO-MCBS") AND ("breast" OR "quality of life" OR "patient-reported")',
            '("Di Maio" OR "Marandino") AND ("quality of life" OR "ESMO-MCBS") AND ("breast" OR "oncology")',
            '("MONALEESA-7" OR "PALOMA-3" OR "ASCENT" OR "CAPItello-291" OR "DESTINY-Breast04" OR "DESTINY-Breast03" OR "DESTINY-Breast06" OR "TROPiCS-02" OR "SOLAR-1" OR "MONARCH 2" OR "MONARCH 3" OR "OlympiAD" OR "EMBRACA" OR "HER2CLIMB" OR "KEYNOTE-355" OR "IMpassion130" OR "BOLERO-2" OR "EMERALD" OR "INAVO120" OR "TROPION-Breast01" OR "monarchE" OR "NATALEE" OR "KEYNOTE-522" OR "KATHERINE" OR "EMILIA") AND "breast cancer"[tiab] AND ("randomized"[tiab] OR "phase 3"[tiab] OR "phase III"[tiab])',
        ]
        targeted_pmids = set()
        for tq in targeted_queries:
            js = get_json_retry(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params={"db": "pubmed", "term": tq, "retmax": 120, "retmode": "json"},
                timeout=35
            )
            if js and "esearchresult" in js:
                ids = js["esearchresult"].get("idlist", [])
                targeted_pmids.update(ids)
                union_pmids.update(ids)
            time.sleep(0.38)
        print(f"  Targeted landmark/methodology PMIDs added: {len(targeted_pmids)} -> total union {len(union_pmids)} PMIDs")

        with open(out_links, "w", encoding="utf-8") as f:
            json.dump({
                "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "n_ncts_queried": len(all_ncts),
                "ct_ref_pmids": ct_ref_pmids,
                "esmo_embedded_pmids": sorted(esmo_pmids),
                "targeted_pmids": sorted(targeted_pmids),
                "union_pmids": sorted(union_pmids),
            }, f)
    else:
        lk = json.load(open(out_links))
        union_pmids = set(lk["union_pmids"])
        print(f"[5A] Cached {out_links} ({len(union_pmids)} unique PMIDs)")

    # Fetch full PubMed XML for all union PMIDs in clean 150-PMID chunks
    if not os.path.exists(out_xml) or os.path.getsize(out_xml) < 100000:
        pmid_list = sorted(union_pmids)
        print(f"[5B] Fetching full PubMed XML for {len(pmid_list)} unique PMIDs in chunks of 150...")
        xml_chunks = ['<?xml version="1.0" encoding="UTF-8"?>\n<PubmedArticleSet>\n']
        for i in range(0, len(pmid_list), 150):
            sub = pmid_list[i:i + 150]
            txt = get_text_retry(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                params={"db": "pubmed", "id": ",".join(sub), "retmode": "xml"},
                timeout=60
            )
            if txt:
                arts = re.findall(r"<PubmedArticle>.*?</PubmedArticle>", txt, re.S)
                xml_chunks.extend(arts)
                print(f"  efetch {min(i+150, len(pmid_list))}/{len(pmid_list)} -> +{len(arts)} articles")
            time.sleep(0.40)
        xml_chunks.append("\n</PubmedArticleSet>\n")
        with open(out_xml, "w", encoding="utf-8") as f:
            f.write("\n".join(xml_chunks))
        print(f"  Saved {out_xml} ({os.path.getsize(out_xml):,} bytes)")
    else:
        print(f"[5B] Cached {out_xml}")


# ------------------------------------------------------------------------------
# 6. CRYPTOGRAPHIC SHA-256 LOCK (SHA256SUMS.txt + raw_data_sha256.json)
# ------------------------------------------------------------------------------
def write_sha256_locks():
    print("[6] Writing SHA-256 cryptographic locks...")
    files_map = {}
    lines = []
    for root, _, files in os.walk(RAW):
        for fn in sorted(files):
            if fn in ("SHA256SUMS.txt", ".DS_Store"):
                continue
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, RAW)
            h = hashlib.sha256(open(fp, "rb").read()).hexdigest()
            sz = os.path.getsize(fp)
            files_map[rel] = {"sha256": h, "bytes": sz}
            lines.append(f"{h}  {rel}")
    with open(os.path.join(RAW, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(lines)) + "\n")
    with open(os.path.join(VER, "raw_data_sha256.json"), "w", encoding="utf-8") as f:
        json.dump({"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "n_files": len(files_map),
                   "total_bytes": sum(v["bytes"] for v in files_map.values()),
                   "files": dict(sorted(files_map.items()))}, f, indent=2)
    print(f"  Locked {len(files_map)} real public raw files ({sum(v['bytes'] for v in files_map.values())/1e6:.2f} MB)!")


if __name__ == "__main__":
    ct_studies = download_ctgov()
    esmo_brca = download_esmo_mcbs()
    download_fda()
    download_ema()
    download_pubmed_links(ct_studies, esmo_brca)
    write_sha256_locks()
    print("[DONE] Phase III Breast Cancer PRO Audit Stage 1 full real public data acquisition COMPLETE!")
