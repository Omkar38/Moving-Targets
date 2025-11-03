# Moving-Targets
Moving Targets* Measuring Narrative Stability in Company Reports with LLMs
1. Summary
This project introduces a novel “narrative stability” score that quantifies how consistently
companies report their financial and non-financial Key Performance Indicators (KPIs) over time.
Our approach combines NLP (spaCy) for entity recognition with LLM-based extraction
(Gemini) for canonicalization, classification, and prominence scoring. By comparing KPIs
across sequential earnings reports (quarter-on-quarter and year-on-year), we compute two
stability metrics (Score A and Score B) that capture both exact overlap and semantic similarity.
In a pilot test on two companies with multiple reports, we observed stability scores in the range
of 0.55–0.75, suggesting that the methodology is able to distinguish between companies with
consistent versus shifting narratives. This work demonstrates a scalable pipeline to analyze
thousands of earnings reports, with potential applications in portfolio construction, risk
monitoring, and ESG analysis.
2. Relevance
Most traditional investment strategies rely on numeric signals : momentum, value, beta, and size.
However, these fail to capture management’s qualitative communication — what is
emphasized, de-emphasized, or omitted in a given reporting cycle.
Our method adds value by:
Measuring narrative consistency: Detects whether management consistently focuses on
the same KPIs over time.
Identifying hidden shifts: A sudden disappearance of KPIs (e.g., “net income” replaced
by “adjusted EBITDA”) can signal a change in strategy or risk posture.
Orthogonality to factors: Narrative stability is not explained by momentum or value —
making it a potentially new source of alpha.
Scalability: LLMs + spaCy enable large-scale processing of thousands of PDFs with
minimal manual intervention.
3. Methodology
This approach consists of several stages:
Step 1 – Data Collection
Downloaded annual and quarterly earnings reports (PDFs) mapped to ISINs from
cloud storage.
Merged with TRAIN
_
DATA (returns, momentum, value, beta) to enable factor
comparisons.
Step 2 – Preprocessing
Converted PDF → raw text using PyMuPDF (fitz) .
Applied cleaning (removing headers, page numbers, redundant whitespace).
Step 3 – Candidate Target Extraction (spaCy)
Used NER to extract PRODUCT, MONEY, PERCENT, QUANTITY entities.
Extracted noun chunks around numeric values.
Produced a raw list of KPI candidates (e.g.,“total revenues”, “CET1 ratio”).
Step 4 – LLM KPI Extraction (Gemini)
Prompted Gemini with structured JSON request:
section (MD&A, presentation, Q&A, etc.)
Ensured clean JSON parsing with strict instructions.
Output → structured KPI datasets per report.
Step 5 – Canonicalization & Normalization
Applied fuzzy string matching (RapidFuzz) to align extracted KPIs with a canonical
dictionary.
Reduced noise from synonyms (“EPS” vs “earnings per share”).
Step 6 – KPI Comparison (Stability Scores)
Score A: Exact overlap of KPI sets between consecutive reports.
Score B: Fuzzy overlap weighted by prominence scores.
Compared last year vs current year, and last quarter vs current quarter.
Step 7 – Benchmarking
Baseline: spaCy-only keyword/entity approach (simpler, noisier).
LLM approach: Improved recall, canonicalization, and interpretability.
Benchmarked stability scores against known factors (momentum, value, beta).
4. Data Insights
Coverage: 1,400+ ISINs available; ~466 overlap with factor dataset.
KPI diversity: Reports ranged from a few dozen to 2,000+ unique KPI mentions.
Prompt sensitivity:
Simple prompts produced hallucinations.
Structured JSON prompt produced consistent, parseable KPIs.
Company differences:
Some emphasize financial KPIs (revenues, pretax income).
Others emphasize non-financials (ESG disclosures, customer metrics).
Observations:
Larger KPI sets tended to dilute stability.
High stability correlated with repeated emphasis on core metrics (e.g., net income, CET1
ratio).
5. Findings
Case study – ISIN US34354P1057 ( FLOWSERVE CORPORATION ):
2023 Q4 report = baseline.
2024 Q4 report → score_A = 0.55, score_B = 0.72.
Indicates moderate stability, strong semantic overlap.
Case study – ISIN US7835491082 ( RYDER SYSTEM, INC. ):
2023 Q4 report = baseline.
2024 Q4 report → score_A = 0.63, score_B = 0.75.
Indicates higher KPI consistency.

Backtest insight:
Constructed toy portfolios: “High Stability” vs “Low Stability”.
High stability firms cluster into distinct quantiles, suggesting potential as a predictive
signal.
6. Conclusion
Key takeaways:
Hybrid spaCy + LLM pipeline is effective for structured KPI extraction.
Stability scores quantify management narrative consistency over time.
Adds information beyond traditional factors (momentum, value, beta).

Perform full quantile backtest on returns.
Extend analysis to ESG narrative stability .
Explore risk monitoring applications (flag sudden KPI shifts).
