"""
Narrative Stability pipeline (Appendix code)
- Redacted credentials: set via environment variables before running.
- Requirements:
    pip install boto3 requests pymupdf spacy rapidfuzz openai python-pptx matplotlib tqdm
    python -m spacy download en_core_web_sm
"""

import os
import json
import re
import boto3
import requests
import pandas as pd
import fitz                 # PyMuPDF
import spacy
from rapidfuzz import process, fuzz
from tqdm import tqdm
import matplotlib.pyplot as plt

# -------------------------
# Configuration / Secrets
# -------------------------
# **SECURE**: set these in your environment instead of hardcoding.
AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID", "REDACTED_AWS_ACCESS_KEY")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "REDACTED_AWS_SECRET_KEY")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
BUCKET_NAME = "orbit-data-provider"

# Gemini / OpenAI-compatible key (do not hardcode in final submission)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "REDACTED_GEMINI_KEY")

# Local data directory (where PDFs & TRAIN_DATA.csv live)
DATA_DIR = "mnt/data"

# -------------------------
# S3 helpers (metadata only)
# -------------------------
S3_CLIENT = boto3.client(
    "s3",
    aws_access_key_id=AWS_ACCESS_KEY if AWS_ACCESS_KEY != "REDACTED_AWS_ACCESS_KEY" else None,
    aws_secret_access_key=AWS_SECRET_KEY if AWS_SECRET_KEY != "REDACTED_AWS_SECRET_KEY" else None,
    region_name=AWS_REGION
)

def s3_split_path(s3_path: str):
    if not s3_path.startswith("s3://"):
        raise Exception("Invalid s3 path format.")
    m = re.match(r"(s3://[a-zA-Z0-9\-_]+)/(.+)", s3_path)
    if not m:
        raise Exception("Invalid s3 path format.")
    return {"bucket": m.group(1).replace("s3://", ""), "store_path": m.group(2)}

def gen_n_files_presign_url(s3_path: str, expires_in: int = 604800):
    s3_obj = s3_split_path(s3_path)
    return S3_CLIENT.generate_presigned_url(
        "get_object",
        Params={"Bucket": s3_obj["bucket"], "Key": s3_obj["store_path"]},
        ExpiresIn=expires_in
    )

def get_object(key: str) -> dict:
    """
    Fetches JSON metadata object from S3 (small metadata JSONs).
    key should be the S3 key path (e.g. 'clients/.../xxx.json')
    """
    resp = S3_CLIENT.get_object(Bucket=BUCKET_NAME, Key=key)
    content = resp["Body"].read().decode("utf-8")
    return json.loads(content)

def code_for_getting_all_objects(prefix: str = "clients/eagle-alpha/reports_annual_quarterly/"):
    """
    Returns list of JSON object keys under prefix (not the PDF files).
    """
    paginator = S3_CLIENT.get_paginator("list_objects_v2")
    pages = paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix)
    keys = []
    for page in pages:
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".json"):
                keys.append(obj["Key"])
    return keys

# -------------------------
# Optional: download PDF helper
# -------------------------
def download_pdf(url: str, filename: str) -> None:
    """
    Downloads a PDF to local filename. Useful to fetch missing PDFs selectively.
    """
    try:
        r = requests.get(url, stream=True, timeout=60)
        r.raise_for_status()
        with open(filename, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        print(f"Downloaded {filename}")
    except Exception as e:
        print("Download error:", e)

# -------------------------
# Build report_id -> ISIN map (metadata only, fast)
# -------------------------
def generate_isin_report_id_map_fast():
    """
    Build a DataFrame mapping report_id -> isin -> reported_at -> pdf_path
    WITHOUT downloading PDFs.
    """
    keys = code_for_getting_all_objects()
    records = []
    for k in tqdm(keys, desc="Fetching metadata keys"):
        obj = get_object(k)
        isins = obj.get("company_info", [{}])[0].get("isin", [])
        for i in isins:
            records.append({
                "report_id": obj.get("report_id"),
                "isin": i,
                "reported_at": obj.get("reported_at"),
                "pdf_path": f"{obj.get('report_id')}.pdf",
                "s3_path_file": obj.get("report_files", [{}])[0].get("s3_path_file")
            })
    return pd.DataFrame(records)

# -------------------------
# PDF -> text helpers
# -------------------------
def pdf_to_text(path: str) -> str:
    """Extract plain text from a pdf with PyMuPDF."""
    doc = fitz.open(path)
    pages = [p.get_text() for p in doc]
    # Join and normalize whitespace
    txt = " ".join(pages)
    return txt.replace("\n\n", " ").replace("\n", " ").strip()

# -------------------------
# spaCy baseline extraction
# -------------------------
nlp = spacy.load("en_core_web_sm")

def extract_targets_spacy_better(text: str):
    """
    spaCy-based candidate KPI extraction:
    - PRODUCT entities
    - For numeric entities, find surrounding noun chunk or nearby noun tokens
    """
    doc = nlp(text)
    targets = set()
    # Direct PRODUCT entities
    for ent in doc.ents:
        if ent.label_ == "PRODUCT":
            targets.add(ent.text.strip().lower())
    # Numeric entities -> locate nearby noun/proper noun
    for ent in doc.ents:
        if ent.label_ in ("MONEY", "PERCENT", "QUANTITY", "CARDINAL"):
            # try noun chunk
            found = False
            for chunk in doc.noun_chunks:
                if ent.start >= chunk.start and ent.end <= chunk.end:
                    targets.add(chunk.root.lemma_.lower())
                    found = True
                    break
            if found:
                continue
            # window search +/- 6 tokens
            start = max(0, ent.start - 6)
            end = min(len(doc), ent.end + 6)
            for token in doc[start:end]:
                if token.pos_ in ("NOUN", "PROPN"):
                    targets.add(token.lemma_.lower())
                    break
    return sorted(targets)

# -------------------------
# Canonicalization (RapidFuzz)
# -------------------------
def canonicalize_targets(target_list, known=None, threshold=85):
    """
    If 'known' canonical list is provided, match extracted tokens to known canonical names.
    Otherwise returns deduped lowercase tokens.
    """
    canonical = []
    for t in target_list:
        t = t.lower().strip()
        if known:
            match = process.extractOne(t, known, scorer=fuzz.token_sort_ratio)
            if match and match[1] >= threshold:
                canonical.append(match[0])
            else:
                canonical.append(t)
        else:
            canonical.append(t)
    return sorted(set(canonical))

# -------------------------
# Gemini LLM integration (OpenAI-compatible client)
# -------------------------
# Note: We use the OpenAI python client that can point to Gemini compatibility endpoint.
# You must set GEMINI_API_KEY in env variables (or swap this code to another client).
try:
    from openai import OpenAI
    client = OpenAI(api_key=GEMINI_API_KEY, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
except Exception:
    client = None
    print("Warning: OpenAI-compatible client not available. Set up OpenAI package and GEMINI_API_KEY to enable LLM calls.")

LLM_PROMPT_TEMPLATE = """
You are given the text of a company's earnings call transcript or MD&A section.

Task:
1. Extract a JSON list of the main KPIs explicitly mentioned in the provided text.
   For each KPI, include:
     - canonical_name
     - raw_mentions: list of exact phrases
     - type: "financial" or "non-financial"
     - prominence_score: float between 0 and 1 (based only on this text)
     - section: "presentation", "question", "answer", or "MD&A" if you can infer

Rules:
- Base your assessment only on the documents provided and not your training knowledge of the company, industry or market.
- Use only evidence found in the text; when in doubt, give lower prominence scores.
- IMPORTANT: Return ONLY valid JSON.
- Do not add explanations, comments, markdown, or code fences.
- The response must start with '[' and end with ']'.
"""

def extract_kpis_gemini(text, model="gemini-2.5-flash"):
    """
    Calls Gemini via OpenAI-compatible client to extract KPIs in strict JSON.
    Returns a Python list (parsed JSON) or [] on parse failure.
    """
    if client is None:
        print("LLM client not configured; returning empty list for LLM extraction.")
        return []

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a financial NLP assistant."},
                {"role": "user", "content": LLM_PROMPT_TEMPLATE + "\n\nText:\n" + text}
            ],
            temperature=0.2,
            max_tokens=1600
        )
        raw = resp.choices[0].message.content.strip()

        # Remove code fences if present
        if raw.startswith("```"):
            raw = raw.strip("`")
            raw = raw.replace("json", "", 1).strip()

        try:
            return json.loads(raw)
        except Exception:
            # print preview for debugging
            print("⚠️ LLM returned non-JSON. Preview:")
            print(raw[:500])
            return []
    except Exception as e:
        print("LLM call error:", e)
        return []

# -------------------------
# Pipeline: select PDFs to process (filtered by isin_filtered)
# -------------------------
def process_filtered_pdfs(isin_filtered_df, data_dir=DATA_DIR):
    """
    isin_filtered_df: dataframe with columns ['report_id', 'isin', 'reported_at', 'pdf_path', 's3_path_file']
    - Only pdf_path rows that exist locally will be processed.
    Returns: targets_by_report DataFrame with columns: report_id, pdf, ISIN, date, targets (set), kpis_raw (list)
    """
    all_kpi_records = []
    local_pdfs = set(os.listdir(data_dir))

    for pdf in tqdm(isin_filtered_df["pdf_path"].unique(), desc="Processing filtered PDFs"):
        if pdf not in local_pdfs:
            print(f"Skipping missing local pdf: {pdf}")
            continue

        path = os.path.join(data_dir, pdf)
        text = pdf_to_text(path)

        # spaCy baseline (optional) - not used directly if we run LLM
        baseline_targets = extract_targets_spacy_better(text)

        # LLM extraction on chunks
        kpis_combined = []
        for chunk in chunk_text(text, max_words=1500):
            kpis_chunk = extract_kpis_gemini(chunk)
            if isinstance(kpis_chunk, list):
                kpis_combined.extend(kpis_chunk)

        # Lookup metadata
        rid = pdf.replace(".pdf", "")
        row = isin_filtered_df[isin_filtered_df["report_id"] == rid]
        if row.empty:
            print(f"Warning: no mapping for {pdf}")
            continue

        isin = row["isin"].values[0]
        date = row["reported_at"].values[0]

        all_kpi_records.append({
            "report_id": rid,
            "pdf": pdf,
            "ISIN": isin,
            "date": pd.to_datetime(date).strftime("%Y-%m-%d"),
            "targets": {k.get("canonical_name") for k in kpis_combined if "canonical_name" in k},
            "kpis_raw": kpis_combined
        })

    return pd.DataFrame(all_kpi_records)

# -------------------------
# Text chunking helper
# -------------------------
def chunk_text(text, max_words=1500):
    words = text.split()
    for i in range(0, len(words), max_words):
        yield " ".join(words[i:i+max_words])

# -------------------------
# Scoring functions
# -------------------------
def score_A(prev_targets, curr_targets):
    if not prev_targets:
        return None
    missing = prev_targets - curr_targets
    return len(missing) / max(1, len(prev_targets))

def score_B(prev_targets, curr_targets):
    if not prev_targets and not curr_targets:
        return None
    return 1 - len(prev_targets & curr_targets) / len(prev_targets | curr_targets)

def compute_moving_scores(targets_by_report_df):
    """
    Given dataframe with columns ['ISIN','date','targets'], compute score_A/score_B per ISIN over time.
    Returns scores_df
    """
    scores = []
    for isin, grp in targets_by_report_df.groupby("ISIN"):
        grp = grp.sort_values("date")
        prev_targets = None
        for _, row in grp.iterrows():
            if prev_targets is None:
                scores.append({
                    "ISIN": isin,
                    "date": row["date"],
                    "score_A": None,
                    "score_B": None,
                    "n_targets": len(row["targets"])
                })
            else:
                sA = score_A(prev_targets, row["targets"])
                sB = score_B(prev_targets, row["targets"])
                scores.append({
                    "ISIN": isin,
                    "date": row["date"],
                    "score_A": sA,
                    "score_B": sB,
                    "n_targets": len(row["targets"])
                })
            prev_targets = row["targets"]
    return pd.DataFrame(scores)

# -------------------------
# Toy ranking / visualization
# -------------------------
def compute_quantile_labels(scores_df, focus_isins=None):
    """
    Given scores_df with score_B, compute a simple High/Low label by median.
    focus_isins: if provided, filters to these ISINs first.
    """
    df = scores_df.copy()
    if focus_isins is not None:
        df = df[df["ISIN"].isin(focus_isins)].copy()

    # Drop baseline rows (no score)
    df = df.dropna(subset=["score_B"])
    if df.empty:
        return df

    median = df["score_B"].median()
    df["stability_label"] = df["score_B"].apply(lambda x: "High Stability" if x >= median else "Low Stability")
    return df

def plot_stability_bars(scores_focus_df, outpath=None):
    df = scores_focus_df.sort_values("score_B", ascending=False)
    plt.figure(figsize=(8,5))
    bars = plt.bar(df["ISIN"], df["score_B"], color=df["stability_label"].map({"High Stability":"green","Low Stability":"red"}))
    for bar, label in zip(bars, df["stability_label"]):
        h = bar.get_height()
        plt.text(bar.get_x()+bar.get_width()/2, h+0.01, label, ha="center", fontsize=9)
    plt.ylim(0,1)
    plt.title("Narrative Stability (score_B) by Company")
    plt.ylabel("score_B")
    if outpath:
        plt.savefig(outpath, bbox_inches="tight")
    plt.show()

def plot_time_series(scores_df, fill_baseline_zero=True, outpath=None):
    df = scores_df.copy()
    if fill_baseline_zero:
        df["score_B_plot"] = df["score_B"].fillna(0.0)
    else:
        df["score_B_plot"] = df["score_B"]
    df = df.sort_values(["ISIN","date"])
    plt.figure(figsize=(9,5))
    for isin, grp in df.groupby("ISIN"):
        plt.plot(grp["date"], grp["score_B_plot"], marker="o", label=isin)
    plt.ylim(0,1)
    plt.title("KPI Narrative Stability Over Time")
    plt.xlabel("Report Date")
    plt.ylabel("score_B")
    plt.legend()
    if outpath:
        plt.savefig(outpath, bbox_inches="tight")
    plt.show()

# -------------------------
# Example usage sequence (wrap in __main__)
# -------------------------
if __name__ == "__main__":
    # 1) Build the metadata map (fast)
    print("Building report_id -> ISIN metadata map...")
    report_id_isin_map = generate_isin_report_id_map_fast()
    print(f"Metadata rows: {len(report_id_isin_map)}")

    # 2) Load TRAIN_DATA if available (optional)
    train_path = os.path.join(DATA_DIR, "TRAIN_DATA.csv")
    if os.path.exists(train_path):
        train = pd.read_csv(train_path, sep="|")
        print("TRAIN_DATA loaded. Rows:", len(train))
    else:
        train = None
        print("TRAIN_DATA not found locally; skipping factor merge step.")

    # 3) Choose a small sample of ISINs to process (for demo)
    #    Here we pick intersection with train if train exists, else first few ISINs.
    if train is not None:
        isin_scores = set(report_id_isin_map["isin"].unique())
        isin_train = set(train["ISIN"].unique())
        isin_common = sorted(list(isin_scores & isin_train))
        print("Common ISINs (count):", len(isin_common))
        # choose up to 20 common ISINs for demonstration (or fewer)
        chosen_isins = isin_common[:20]
    else:
        chosen_isins = list(report_id_isin_map["isin"].unique()[:20])

    # 4) Filter metadata to only chosen ISINs and local PDF paths
    isin_filtered = report_id_isin_map[report_id_isin_map["isin"].isin(chosen_isins)].copy()
    local_pdfs = set(os.listdir(DATA_DIR))
    isin_filtered = isin_filtered[isin_filtered["pdf_path"].isin(local_pdfs)]
    print("Filtered local PDF rows:", len(isin_filtered))

    # For demonstrative scoring, choose two reports per ISIN (latest + one earlier)
    # This block groups by ISIN, sorts by date desc and picks the most recent and one older (if available)
    isin_filtered = isin_filtered.sort_values(by=["isin","reported_at"], ascending=[True, False])
    # Keep nth entries if present (0 = most recent, 4 = roughly 1 year prior if present)
    isin_filtered = isin_filtered.groupby("isin", group_keys=False).nth([0, 4], dropna=False).reset_index(drop=True)
    print("Selected PDF rows for processing (2 per ISIN when available):", len(isin_filtered))

    # 5) Process the PDFs (this will call LLM, can be costly)
    targets_by_report = process_filtered_pdfs(isin_filtered, data_dir=DATA_DIR)
    print("Extracted targets for PDF count:", len(targets_by_report))

    # 6) Compute moving-targets scores
    scores_df = compute_moving_scores(targets_by_report)
    print("Computed moving-targets scores:")
    print(scores_df.head(10))

    # 7) (Optional) focus on two ISINs for charts / toy backtest presentation
    focus_isins = list(scores_df["ISIN"].unique()[:2])
    scores_focus = scores_df[scores_df["ISIN"].isin(focus_isins)].copy()

    # 8) Create labels and visualize
    scores_labeled = compute_quantile_labels(scores_focus)
    print("Focus scores (labeled):")
    print(scores_labeled)
    if not scores_labeled.empty:
        plot_stability_bars(scores_labeled)
        plot_time_series(scores_labeled, fill_baseline_zero=True)
    else:
        print("No scored (non-NaN) rows available to plot. Add more report history to compute scores.")
