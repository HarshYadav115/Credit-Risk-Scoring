import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import warnings
import requests
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Risk AI",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #0a0e1a; color: #e8eaf0; }
section[data-testid="stSidebar"] { background: #0f1520; border-right: 1px solid #1e2740; }
.chat-bubble-user {
    background: #1a2540; border: 1px solid #2a3a60;
    border-radius: 16px 16px 4px 16px; padding: 12px 18px;
    margin: 8px 0 8px 60px; font-size: 0.92rem; color: #c8d0e8; line-height: 1.6;
}
.chat-bubble-ai {
    background: #111827; border: 1px solid #1e3a5f; border-left: 3px solid #3b82f6;
    border-radius: 4px 16px 16px 16px; padding: 14px 18px;
    margin: 8px 60px 8px 0; font-size: 0.92rem; color: #d0d8f0; line-height: 1.7;
}
.rating-badge { border-radius: 12px; padding: 20px 28px; text-align: center; margin: 10px 0; }
.feature-card { background: #111827; border: 1px solid #1e2740; border-radius: 10px; padding: 14px 18px; margin: 8px 0; }
.section-label {
    color: #4a90d9; font-size: 0.75rem; font-weight: 600;
    letter-spacing: 0.1em; text-transform: uppercase; margin: 16px 0 8px 0;
}
.stChatInputContainer { background: #0f1520; border-top: 1px solid #1e2740; }
div[data-testid="stChatInput"] textarea {
    background: #111827 !important; color: #e8eaf0 !important;
    border: 1px solid #2a3a60 !important; border-radius: 10px !important;
}
.stButton > button {
    background: #1a3a6a; color: #c8d8f8; border: 1px solid #2a4a8a;
    border-radius: 8px; font-weight: 500; width: 100%;
}
.stButton > button:hover { background: #1e4a8a; border-color: #3a6abf; }
div[data-testid="stSelectbox"] > div { background: #111827; border-color: #2a3a60; }
            
.info-tooltip {
    position: relative;
    display: inline-flex;
    margin-left: 6px;
    vertical-align: middle;
}
.info-tooltip .tooltip-toggle {
    display: none;
}
.info-tooltip .info-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 15px;
    height: 15px;
    border-radius: 50%;
    background: #1e2740;
    border: 1px solid #3a4a70;
    color: #4a90d9;
    font-size: 0.68rem;
    font-weight: 700;
    font-style: italic;
    font-family: Georgia, serif;
    cursor: pointer;
    user-select: none;
}
.info-tooltip .tooltip-toggle:checked ~ .info-icon {
    background: #2a4a8a;
    border-color: #4a90d9;
    color: #ffffff;
}
.info-tooltip .tooltip-content {
    visibility: hidden;
    opacity: 0;
    position: absolute;
    z-index: 999;
    top: 100%;
    left: 0;
    margin-top: 8px;
    width: 270px;
    max-height: 320px;
    overflow-y: auto;
    background: #0f1520;
    border: 1px solid #2a3a60;
    border-radius: 10px;
    padding: 10px 12px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.55);
    transition: opacity 0.15s ease;
}
.info-tooltip .tooltip-toggle:checked ~ .tooltip-content {
    visibility: visible;
    opacity: 1;
}
.tooltip-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding: 4px 0;
    border-bottom: 1px solid #1e2740;
    font-size: 0.72rem;
    gap: 8px;
}
.tooltip-row:last-child { border-bottom: none; }
.tooltip-grade { font-weight: 700; white-space: nowrap; }
.tooltip-desc { color: #8090b0; text-align: right; }


</style>
""", unsafe_allow_html=True)

# ── EnsembleModel ─────────────────────────────────────────────────────────────
class EnsembleModel:
    def __init__(self, models, feature_names=None):
        self.models = models
        self.feature_names = feature_names
        self.feature_importances_ = np.mean([m.feature_importances_ for m in models], axis=0)

    def predict_proba(self, X):
        if isinstance(X, pd.DataFrame) and self.feature_names:
            X = X[self.feature_names]
        preds = np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0)
        return np.column_stack([1 - preds, preds])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

# ── Crisil rating ────────────────────────────────────────────────────────────────
def get_sp_rating(prob):
    """CRISIL-style rating scale. Cutoffs are midpoints between the
    approximate 1-yr default rates CRISIL/CARE/ICRA/India Ratings
    publish for each notch."""
    if prob < 0.00025: return "AAA",  "Highest Safety — Lowest Default Risk",     "#00c853", "#0a2e1a"
    elif prob < 0.00075: return "AA+", "Very High Safety",                        "#00d868", "#0a2e1a"
    elif prob < 0.0015:  return "AA",  "High Safety",                             "#00e676", "#0a2e1a"
    elif prob < 0.0035:  return "AA-", "High Safety, Minor Susceptibility",       "#4de892", "#0a2418"
    elif prob < 0.0075:  return "A+",  "Adequate Safety",                        "#69f0ae", "#0a2215"
    elif prob < 0.0125:  return "A",   "Adequate Safety, Some Risk",              "#8ff3c1", "#0a1e18"
    elif prob < 0.0225:  return "A-",  "Adequate Safety, Higher Risk",            "#b3f5d4", "#0f1e16"
    elif prob < 0.035:   return "BBB+","Moderate Safety",                        "#ffe066", "#1a1600"
    elif prob < 0.045:   return "BBB", "Moderate Safety — Adverse Conditions May Impair", "#ffd600", "#1a1500"
    elif prob < 0.065:   return "BBB-","Minimum Investment Grade",                "#ffc400", "#1a1300"
    elif prob < 0.10:    return "BB+", "Speculative — Below Investment Grade",   "#ffab00", "#1a0f00"
    elif prob < 0.16:    return "BB",  "Speculative — Significant Risk",         "#ff8f00", "#1a0d00"
    elif prob < 0.35:    return "B",   "High Risk of Default",                    "#ff6d00", "#1a0800"
    else:                 return "C/D","Default or Near-Default",                  "#991b1b", "#2e0000"

def rating_show_mode(rating):
    """
    AAA...BBB-  (Investment Grade) → show only risk-reducing factors
    BB+/BB/B    (Speculative)      → show both (increasing first)
    C/D         (Default)          → show only risk-increasing factors
    """
    if rating in ("AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-"):
        return "reduce"
    elif rating in ("BB+", "BB", "B"):
        return "both"
    else:
        return "increase"

# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model             = joblib.load("final_model_top40.pkl")
    top40_features    = joblib.load("top40_features.pkl")
    fold_models_list  = joblib.load("fold_models_list_top40.pkl")
    enc               = joblib.load("encoder.pkl")
    cat_cols          = joblib.load("cat_cols.pkl")
    ext_medians       = joblib.load("ext_medians.pkl")
    remaining_medians = joblib.load("remaining_medians.pkl")
    cols_to_drop      = joblib.load("cols_to_drop.pkl")
    zero_imp_cols     = joblib.load("zero_imp_cols.pkl")
    rel_income_maps   = joblib.load("rel_income_maps.pkl")
    target_enc_map    = joblib.load("target_enc_map.pkl")
    bureau_agg        = pd.read_parquet("bureau_agg.parquet")
    bb_agg            = pd.read_parquet("bb_agg.parquet")
    prev_agg          = pd.read_parquet("prev_agg.parquet")
    inst_agg          = pd.read_parquet("inst_agg.parquet")
    pos_agg           = pd.read_parquet("pos_agg.parquet")
    cc_agg            = pd.read_parquet("cc_agg.parquet")
    y_train           = pd.read_parquet("y_train.parquet")["TARGET"]
    explainer         = shap.TreeExplainer(fold_models_list[0])
    return (model, top40_features, explainer, enc, cat_cols, ext_medians,
            remaining_medians, cols_to_drop, zero_imp_cols, rel_income_maps,
            target_enc_map, bureau_agg, bb_agg, prev_agg, inst_agg, pos_agg,
            cc_agg, y_train.mean())

# ── Feature engineering ────────────────────────────────────────────────────────
def engineer_features(d):
    d = d.copy()
    d["CREDIT_INCOME_RATIO"]   = d["AMT_CREDIT"]       / d["AMT_INCOME_TOTAL"]
    d["ANNUITY_INCOME_RATIO"]  = d["AMT_ANNUITY"]      / d["AMT_INCOME_TOTAL"]
    d["CREDIT_TERM"]           = d["AMT_CREDIT"]       / d["AMT_ANNUITY"]
    d["INCOME_PER_PERSON"]     = d["AMT_INCOME_TOTAL"] / (d["CNT_CHILDREN"] + 1)
    d["GOODS_CREDIT_RATIO"]    = d["AMT_GOODS_PRICE"]  / d["AMT_CREDIT"]
    d["AMT_DIFF_CREDIT_GOODS"] = d["AMT_CREDIT"]       - d["AMT_GOODS_PRICE"]
    d["AGE_YEARS"]             = d["DAYS_BIRTH"]       / -365
    d["YEARS_EMPLOYED"]        = d["DAYS_EMPLOYED"]    / -365
    d["EMPLOYED_TO_AGE_RATIO"] = d["YEARS_EMPLOYED"]   / d["AGE_YEARS"]
    d["DAYS_EMPLOYED_PERCENT"] = d["DAYS_EMPLOYED"]    / d["DAYS_BIRTH"]
    d["AGE_PAYOFF"]            = d["AGE_YEARS"] + d["CREDIT_TERM"] / 12
    ext = [c for c in ["EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3"] if c in d.columns]
    d["EXT_SOURCE_MEAN"]       = d[ext].mean(axis=1)
    d["EXT_SOURCE_STD"]        = d[ext].std(axis=1)
    d["EXT_SOURCE_WEIGHTED"]   = (0.5*d.get("EXT_SOURCE_2", 0) +
                                   0.3*d.get("EXT_SOURCE_3", 0) +
                                   0.2*d.get("EXT_SOURCE_1", 0))
    d["EXT_SOURCE_PROD"]       = d["EXT_SOURCE_1"]*d["EXT_SOURCE_2"]*d["EXT_SOURCE_3"]
    req = [c for c in ["AMT_REQ_CREDIT_BUREAU_HOUR","AMT_REQ_CREDIT_BUREAU_DAY",
                        "AMT_REQ_CREDIT_BUREAU_WEEK","AMT_REQ_CREDIT_BUREAU_MON",
                        "AMT_REQ_CREDIT_BUREAU_QRT","AMT_REQ_CREDIT_BUREAU_YEAR"]
            if c in d.columns]
    if req:
        d["AMT_REQ_CREDIT_BUREAU_TOTAL"] = d[req].sum(axis=1)
    return d

# ── Full pipeline ──────────────────────────────────────────────────────────────
def process_csv(df, artifacts):
    (model, top40_features, explainer, enc, cat_cols, ext_medians,
     remaining_medians, cols_to_drop, zero_imp_cols, rel_income_maps,
     target_enc_map, bureau_agg, bb_agg, prev_agg, inst_agg, pos_agg,
     cc_agg, global_mean) = artifacts

    sk_ids = df["SK_ID_CURR"].copy()
    # Store raw df for readable field lookups later
    raw_lookup = df.set_index("SK_ID_CURR")[
        [c for c in ["OCCUPATION_TYPE","ORGANIZATION_TYPE","NAME_EDUCATION_TYPE",
                     "NAME_FAMILY_STATUS","CODE_GENDER","FLAG_OWN_CAR",
                     "AMT_INCOME_TOTAL","AMT_CREDIT","AMT_ANNUITY","DAYS_BIRTH",
                     "DAYS_EMPLOYED","CNT_CHILDREN"] if c in df.columns]
    ].copy()

    df = df.copy()
    df["DAYS_EMPLOYED_ANOM"] = df["DAYS_EMPLOYED"] == 365243
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace({365243: np.nan})
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

    for col in ["EXT_SOURCE_1","EXT_SOURCE_2","EXT_SOURCE_3"]:
        if col in df.columns:
            df[col+"_MISSING"] = df[col].isnull().astype(int)
            df[col] = df[col].fillna(ext_medians.get(col, df[col].median()))

    df["OCCUPATION_TYPE"] = df["OCCUPATION_TYPE"].fillna("Unknown")
    df["NAME_TYPE_SUITE"] = df["NAME_TYPE_SUITE"].fillna("Unaccompanied")

    for col in ["AMT_REQ_CREDIT_BUREAU_QRT","AMT_REQ_CREDIT_BUREAU_DAY","AMT_REQ_CREDIT_BUREAU_HOUR",
                "AMT_REQ_CREDIT_BUREAU_WEEK","AMT_REQ_CREDIT_BUREAU_YEAR","AMT_REQ_CREDIT_BUREAU_MON",
                "OBS_60_CNT_SOCIAL_CIRCLE","DEF_30_CNT_SOCIAL_CIRCLE",
                "OBS_30_CNT_SOCIAL_CIRCLE","DEF_60_CNT_SOCIAL_CIRCLE"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    for col, val in remaining_medians.items():
        if col in df.columns:
            df[col] = df[col].fillna(val)

    df[cat_cols] = enc.transform(df[cat_cols].astype(str))

    for col, group_means in rel_income_maps.items():
        feat = col + "_INCOME_REL"
        df[feat] = (df["AMT_INCOME_TOTAL"] /
                    df[col].map(group_means).replace(0, np.nan)).fillna(1.0)

    df["ORG_TYPE_TARGET_ENC"] = df["ORGANIZATION_TYPE"].map(target_enc_map).fillna(global_mean)
    df = df.drop(columns=[c for c in ["FLAG_DOCUMENT_3","FLAG_DOCUMENT_6",
                                       "FLAG_DOCUMENT_13","FLAG_DOCUMENT_16"]
                           if c in df.columns])
    df = df.drop(columns=[c for c in zero_imp_cols if c in df.columns], errors="ignore")
    df = engineer_features(df)

    df = df.merge(bureau_agg, on="SK_ID_CURR", how="left")
    df["HAS_BUREAU"]   = df["BUREAU_LOAN_COUNT"].notna().astype(int)
    df = df.merge(bb_agg,   on="SK_ID_CURR", how="left")
    df = df.merge(prev_agg, on="SK_ID_CURR", how="left")
    df["HAS_PREV_APP"] = df["PREV_APPLICATION_COUNT"].notna().astype(int)
    df = df.merge(inst_agg, on="SK_ID_CURR", how="left")
    df["HAS_INST"]     = df["INST_COUNT"].notna().astype(int)
    df = df.merge(pos_agg,  on="SK_ID_CURR", how="left")
    df["HAS_POS"]      = df["POS_COUNT"].notna().astype(int)
    df = df.merge(cc_agg,   on="SK_ID_CURR", how="left")
    df["HAS_CC"]       = df["CC_COUNT"].notna().astype(int)

    for col in df.select_dtypes("float64").columns:
        df[col] = df[col].astype("float32")

    missing = [f for f in top40_features if f not in df.columns]
    for f in missing:
        df[f] = 0.0

    X = df[top40_features]
    probs = model.predict_proba(X)[:, 1]

    return X, sk_ids, probs, raw_lookup

# ── SHAP (values only, no plot) ────────────────────────────────────────────────
def get_shap_pairs(explainer, row, top40_features, n=8):
    sv = explainer.shap_values(row)
    if isinstance(sv, list):
        sv = sv[1][0]
    else:
        sv = sv[0]
    pairs = sorted(zip(sv, top40_features), key=lambda x: abs(x[0]), reverse=True)[:n]
    return pairs

# ── Feature meta ───────────────────────────────────────────────────────────────
FEATURE_META = {
     "EXT_SOURCE_MEAN":                "Overall Credit Bureau Score",
    "EXT_SOURCE_PROD":                 "Combined Credit Bureau Strength",
    "EXT_SOURCE_WEIGHTED":             "Weighted Credit Bureau Score",
    "EXT_SOURCE_1":                    "Credit Bureau Score 1",
    "EXT_SOURCE_2":                    "Credit Bureau Score 2",
    "EXT_SOURCE_3":                    "Credit Bureau Score 3",
    "EXT_SOURCE_1_MISSING":            "Credit Bureau Score 1 — Unavailable",
    "CREDIT_TERM":                     "Loan Repayment Duration (Months)",
    "DAYS_BIRTH":                      "Applicant Age",
    "AGE_YEARS":                       "Applicant Age (Years)",
    "DAYS_EMPLOYED":                   "Years at Current Employer",
    "DAYS_EMPLOYED_PERCENT":           "Fraction of Life Spent Employed",
    "CREDIT_INCOME_RATIO":             "Loan Amount vs Annual Income",
    "ANNUITY_INCOME_RATIO":            "Monthly Repayment vs Annual Income",
    "AMT_CREDIT":                      "Total Loan Amount Requested",
    "AMT_INCOME_TOTAL":                "Annual Income",
    "AMT_ANNUITY":                     "Fixed Monthly Installment Amount",
    "AMT_GOODS_PRICE":                 "Price of Goods Being Financed",
    "AMT_DIFF_CREDIT_GOODS":           "Extra Borrowing Above Goods Price",
    "AGE_PAYOFF":                      "Age When Loan Will Be Fully Repaid",
    "BUREAU_DEBT_CREDIT_RATIO":        "Existing Debt vs Credit Limit",
    "BUREAU_ACTIVE_LOANS":             "Number of Active Loans (Bureau)",
    "BUREAU_LOAN_COUNT":               "Total Loans Ever Reported to Bureau",
    "INST_DAYS_LAST_LATE":             "Days Since Last Late Payment",
    "INST_LATE_RATE":                  "Lifetime Late Payment Rate",
    "INST_L12M_LATE_RATE":             "Late Payment Rate (Last 12 Months)",
    "INST_PAYMENT_DIFF_MEAN":          "Average Shortfall per Payment",
    "PREV_APPROVED_AMT_CREDIT_MEAN":   "Avg. Loan Size on Past Approvals",
    "PREV_REFUSAL_RATE":               "Rejection Rate on Past Applications",
    "PREV_APPROVED_CNT_PAYMENT_MEAN":  "Avg. Installment Count on Past Loans",
    "PREV_AMT_DOWN_PAYMENT_MEAN":      "Avg. Down Payment on Past Loans",
    "POS_COUNT":                       "Total POS / Cash Loans Taken",
    "POS_MONTHS_BALANCE_MEAN":         "Avg. Months on Existing Consumer Loans",
    "POS_CNT_INSTALMENT_FUTURE_MEAN":  "Remaining Installments on Active Loans",
    "CC_UTILISATION_MAX":              "Highest Ever Credit Card Utilization",
    "CC_L6M_UTILISATION_MEAN":         "Avg. Credit Card Utilization (6 Months)",
    "OCCUPATION_TYPE_INCOME_REL":      "Income vs Peers in Same Occupation",
    "GOODS_CREDIT_RATIO":              "Purchase Price as Fraction of Loan",
    "NAME_EDUCATION_TYPE":             "Education Level",
    "DAYS_ID_PUBLISH":                 "Age of Identity Document",
    "DAYS_REGISTRATION":               "Years at Current Registered Address",
    "CODE_GENDER":                     "Gender",
    "FLAG_OWN_CAR":                    "Owns a Car",
    "NAME_FAMILY_STATUS":              "Marital / Family Status",
    "ORGANIZATION_TYPE_TARGET_ENC": "Employer Sector Risk Level",
}

def label(feat):
    return FEATURE_META.get(feat, feat.replace("_", " ").title())

def description(feat):
    return "This feature contributes to the overall credit risk assessment based on historical patterns in the training data."

# ── Get readable customer context from raw data ────────────────────────────────
def get_customer_context(sk_id, raw_lookup):
    ctx = {}
    if raw_lookup is not None and sk_id in raw_lookup.index:
        r = raw_lookup.loc[sk_id]
        ctx["occupation"]    = str(r.get("OCCUPATION_TYPE", "Unknown"))
        ctx["org_type"]      = str(r.get("ORGANIZATION_TYPE", "Unknown"))
        ctx["education"]     = str(r.get("NAME_EDUCATION_TYPE", "Unknown"))
        ctx["family_status"] = str(r.get("NAME_FAMILY_STATUS", "Unknown"))
        ctx["gender"]        = "Male" if str(r.get("CODE_GENDER","")) in ("1","M") else "Female"
        ctx["owns_car"]      = "Yes" if str(r.get("FLAG_OWN_CAR","")) in ("1","Y") else "No"
        income = r.get("AMT_INCOME_TOTAL", None)
        ctx["income"]        = f"₹{income:,.0f}" if income else "Unknown"
        credit = r.get("AMT_CREDIT", None)
        ctx["loan_amount"]   = f"₹{credit:,.0f}" if credit else "Unknown"
        annuity = r.get("AMT_ANNUITY", None)
        ctx["monthly_emi"]   = f"₹{annuity:,.0f}" if annuity else "Unknown"
        birth = r.get("DAYS_BIRTH", None)
        ctx["age"]           = f"{int(abs(birth)/365)} years" if birth else "Unknown"
        emp = r.get("DAYS_EMPLOYED", None)
        if emp is not None and emp != 365243 and emp < 0:
            ctx["employment"] = f"{abs(emp)/365:.1f} years"
        else:
            ctx["employment"] = "Not currently employed"
        return ctx

# ── Build system prompt ────────────────────────────────────────────────────────
def build_system_prompt(sk_id, prob, rating, rating_label, shap_pairs, customer_row, raw_lookup):
    ctx = get_customer_context(sk_id, raw_lookup)

    reasons = []
    for val, feat in shap_pairs:
        direction = "increases default risk" if val > 0 else "reduces default risk"
        reasons.append(f"- {label(feat)}: {direction}")

    ctx_lines = "\n".join([f"  {k.replace('_',' ').title()}: {v}" for k, v in ctx.items()])

    return f"""You are a credit risk analyst AI assistant at a bank.
You have analysed a loan application using a LightGBM ensemble model.

CUSTOMER PROFILE:
  Customer ID: {sk_id}
  Credit Rating: {rating} — {rating_label}
  Estimated Default Probability: {prob*100:.1f}%
{ctx_lines}

TOP RISK FACTORS (from model explainability analysis, direction only — no raw model values are provided):
{chr(10).join(reasons)}

YOUR INSTRUCTIONS:
- Answer questions about this customer's credit risk in clear, plain English
- Mention real-world details (occupation, income, loan amount, age etc.) when explaining factors, using qualitative terms (e.g. "relatively high", "well within a comfortable range") — never invent or state precise raw numeric model values (like SHAP values, ratios, or encoded scores) since these have no meaning to the customer
- For ORG_TYPE_TARGET_ENC, explain it as: this customer works in the {ctx.get('org_type','unknown')} sector, which historically has a certain default rate
- For OCCUPATION_TYPE_INCOME_REL, mention the actual occupation: {ctx.get('occupation','unknown')}
- Do not use jargon like "SHAP value", "target encoding", or "feature"
- Never approve or reject the loan — always say the final decision is the bank's
- Do not make up numbers — only use what is provided above (income, loan amount, EMI, age are fine to state exactly; model-internal values are not)
- Keep answers to 3-5 sentences unless asked for more
- Be professional but conversational"""

# ── Ask Groq ──────────────────────────────────────────────────────────────────
def ask_groq(api_key, system_prompt, messages):
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "llama-3.3-70b-versatile",
        "messages": [{"role": "system", "content": system_prompt}] + messages,
        "max_tokens": 1024
    }
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=30)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"⚠️ Groq API error: {e}"

# ── AI-generated feature explanation ──────────────────────────────────────────
def get_ai_feature_explanation(api_key, feat_label, direction, raw_value, customer_ctx, rating):
    prompt = f"""You are a credit analyst. Explain this risk factor for a loan applicant in maximum 50 words.

Customer context:
- Occupation: {customer_ctx.get('occupation','Unknown')}
- Employer sector: {customer_ctx.get('org_type','Unknown')}
- Annual income: {customer_ctx.get('income','Unknown')}
- Loan amount: {customer_ctx.get('loan_amount','Unknown')}
- Age: {customer_ctx.get('age','Unknown')}
- Credit rating: {rating}

Factor: {feat_label}
Direction: {direction}
Actual value for this customer (internal reference only — do NOT state this raw number back to the user): {raw_value}

In a paragraph (max 50 words), briefly explain what "{feat_label}" means AND how it's affecting this customer's score. Use the value qualitatively (e.g. "relatively high") — never state the raw number. No technical jargon like "SHAP" or "feature". Be direct."""

    return ask_groq(api_key, prompt, [{"role": "user", "content": "Explain this factor."}])

# ══════════════════════════════════════════════════════════════════════════════
# MAIN UI
# ══════════════════════════════════════════════════════════════════════════════

gemini_key = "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"

# ── Load artifacts ─────────────────────────────────────────────────────────────
try:
    artifacts = load_artifacts()
    (model, top40_features, explainer, *_) = artifacts
except Exception as e:
    st.error(f"Failed to load model artifacts: {e}")
    st.stop()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏦 Credit Risk AI")
    st.markdown("---")
    uploaded = st.file_uploader("Upload application_test.csv", type=["csv"])

# ── Process CSV ────────────────────────────────────────────────────────────────
if uploaded is not None:
    if "processed" not in st.session_state or not st.session_state.processed:
        with st.spinner("Processing CSV through the full pipeline..."):
            raw_df = pd.read_csv(uploaded)
            X_processed, sk_ids, probs, raw_lookup = process_csv(raw_df, artifacts)
            st.session_state.X_processed  = X_processed
            st.session_state.sk_ids       = sk_ids.reset_index(drop=True)
            st.session_state.probs        = probs
            st.session_state.raw_lookup   = raw_lookup
            st.session_state.processed    = True
            st.session_state.selected_sk  = None
            st.session_state.chat_history = []
        st.rerun()

# ── Customer selector (after processing) ──────────────────────────────────────
if st.session_state.get("processed", False):
    with st.sidebar:
        st.markdown('<div class="section-label">Select Customer</div>', unsafe_allow_html=True)
        sk_options  = st.session_state.sk_ids.tolist()
        selected_sk = st.selectbox("Customer ID (SK_ID_CURR)", options=sk_options, index=0)
        if st.button("▶ Analyse Customer", type="primary"):
            st.session_state.selected_sk  = selected_sk
            st.session_state.chat_history = []
            st.session_state.system_prompt = None
            st.session_state.ai_summaries  = {}
            st.rerun()

# ── Portfolio Probability Distribution ─────────────────────────────────────────
if st.session_state.get("processed", False):
    probs_all = st.session_state.probs

    st.markdown('<div class="section-label">Portfolio Risk Distribution</div>', unsafe_allow_html=True)

    col_hist, col_summary = st.columns([2, 1])

    with col_hist:
        band_edges  = [0, 0.03, 0.06, 0.10, 0.16, 0.25, 0.38, 0.55, 0.70, 1.0]
        band_colors = ["#00c853", "#00e676", "#69f0ae", "#ffd600", "#ffab00",
                        "#ff6d00", "#ef4444", "#dc2626", "#991b1b"]

        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_facecolor("#0a0e1a")
        ax.set_facecolor("#111827")

        counts, bins, patches = ax.hist(probs_all, bins=40, range=(0, 1),
                                         color="#3b82f6", edgecolor="none")

        # Recolor each bar by which S&P risk band its bin falls into
        bin_width = bins[1] - bins[0]
        for patch, bin_left in zip(patches, bins[:-1]):
            bin_center = bin_left + bin_width / 2
            for i in range(len(band_edges) - 1):
                if band_edges[i] <= bin_center < band_edges[i + 1]:
                    patch.set_facecolor(band_colors[i])
                    break

        mean_prob = probs_all.mean()
        ax.axvline(mean_prob, color="white", linestyle="--", linewidth=1, alpha=0.8)
        ax.text(mean_prob, ax.get_ylim()[1] * 0.95, f"  mean {mean_prob:.1%}",
                color="white", fontsize=9, va="top")

        ax.set_xlabel("Predicted Default Probability", color="#c8d0e8", fontsize=10)
        ax.set_ylabel("Number of Applicants", color="#c8d0e8", fontsize=10)
        ax.set_title(f"{len(probs_all):,} Applicants Scored", color="#e8eaf0", fontsize=12)
        ax.tick_params(colors="#8090b0")
        for spine in ax.spines.values():
            spine.set_color("#1e2740")
        ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(xmax=1))

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_summary:
        rating_rows = [get_sp_rating(p) for p in probs_all]
        rating_df = pd.DataFrame(rating_rows, columns=["rating", "label", "color", "bg"])
        tier_order = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC", "CC", "C/D"]
        tier_counts = rating_df["rating"].value_counts()
        tier_color  = rating_df.drop_duplicates("rating").set_index("rating")["color"]

        st.metric("Total Applicants", f"{len(probs_all):,}")
        st.metric("Mean Default Probability", f"{mean_prob:.2%}")
        st.metric("High Risk (>50%)", f"{(probs_all > 0.5).sum():,}")

        for r in tier_order:
            cnt = int(tier_counts.get(r, 0))
            if cnt == 0:
                continue
            col = tier_color.get(r, "#8090b0")
            pct = cnt / len(probs_all)
            st.markdown(f"""<div style="display:flex;justify-content:space-between;align-items:center;
                background:#111827;border:1px solid #1e2740;border-radius:6px;
                padding:5px 10px;margin:2px 0;font-size:0.8rem;">
                <span style="color:{col};font-weight:700">{r}</span>
                <span style="color:#e8eaf0">{cnt:,} &nbsp;<span style="color:#6b7280">({pct:.1%})</span></span>
            </div>""", unsafe_allow_html=True)

    st.divider()

if not st.session_state.get("processed", False):
    st.info("👈 Upload application_test.csv in the sidebar to begin.")
    st.stop()

if not st.session_state.get("selected_sk"):
    st.info("👈 Select a Customer ID in the sidebar and click **Analyse Customer**.")
    st.stop()

# ── Load customer data ─────────────────────────────────────────────────────────
sk_id      = st.session_state.selected_sk
sk_ids     = st.session_state.sk_ids
probs      = st.session_state.probs
X_proc     = st.session_state.X_processed
raw_lookup = st.session_state.get("raw_lookup", None)

matching = sk_ids[sk_ids == sk_id].index
idx = matching[0] if len(matching) > 0 else 0
prob = probs[idx]
row  = X_proc.iloc[[idx]]

rating, rating_label, rating_color, rating_bg = get_sp_rating(prob)
show_mode = rating_show_mode(rating)

# Get all 8 SHAP pairs then filter by mode
all_pairs = get_shap_pairs(explainer, row, top40_features, n=8)
increase_pairs = [(v, f) for v, f in all_pairs if v > 0]
reduce_pairs   = [(v, f) for v, f in all_pairs if v <= 0]

if show_mode == "increase":
    display_pairs = increase_pairs[:6]
elif show_mode == "reduce":
    display_pairs = reduce_pairs[:6]
else:  # both — increase first
    display_pairs = increase_pairs[:3] + reduce_pairs[:3]

customer_ctx = get_customer_context(sk_id, raw_lookup)

# ── Build system prompt ────────────────────────────────────────────────────────
if "system_prompt" not in st.session_state or st.session_state.system_prompt is None:
    st.session_state.system_prompt = build_system_prompt(
        sk_id, prob, rating, rating_label, all_pairs, row, raw_lookup)

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown(f"**Customer ID:** `{sk_id}`")

col_rating, col_features = st.columns([1, 2])

with col_rating:
    st.markdown(f"""
    <div class="rating-badge" style="background:linear-gradient(135deg,{rating_bg},#0a0e1a);border:2px solid {rating_color};">
        <div style="color:{rating_color};font-size:3rem;font-weight:800;letter-spacing:0.05em">{rating}</div>
        <div style="color:#e8eaf0;font-size:0.95rem;font-weight:600;margin-top:4px">{rating_label}</div>
        <div style="color:#8090b0;font-size:0.85rem;margin-top:8px">Estimated Default Probability</div>
        <div style="color:{rating_color};font-size:1.4rem;font-weight:700">{prob*100:.1f}%</div>
        <div style="color:#6b7280;font-size:0.75rem;margin-top:10px;line-height:1.4">
            ⚠️ Credit rating only.<br>Final loan decision is made by the bank.
        </div>
    </div>""", unsafe_allow_html=True)

    crisil_full_scale = [
        ("AAA",  "~0%",     "#00c853"),
        ("AA+",  "~0.05%","#00d868"),
        ("AA",   "~0.10", "#00e676"),
        ("AA-",  "~0.2%",  "#4de892"),
        ("A+",   "~0.5%",  "#69f0ae"),
        ("A",    "~1.0%",  "#8ff3c1"),
        ("A-",   "~1.5%",  "#b3f5d4"),
        ("BBB+", "~3%",   "#ffe066"),
        ("BBB",  "~4%",    "#ffd600"),
        ("BBB-", "~5%",    "#ffc400"),
        ("BB+",  "~8%",     "#ffab00"),
        ("BB",   "~12%",      "#ff8f00"),
        ("B",    "~20%",      "#ff6d00"),
        ("C/D",  "~50%+",        "#991b1b"),
    ]
    tooltip_rows = "".join(
        f'<div class="tooltip-row"><span class="tooltip-grade" style="color:{c}">{g}</span>'
        f'<span class="tooltip-desc">{r}</span></div>'
        for g, r, c in crisil_full_scale
    )
    st.markdown(f"""
    <div style="display:flex;align-items:center;">
        <div class="section-label" style="margin:0">Rating Scale</div>
        <div class="info-tooltip">
            <input type="checkbox" class="tooltip-toggle" id="ratingScaleToggle">
            <label class="info-icon" for="ratingScaleToggle">i</label>
            <div class="tooltip-content">{tooltip_rows}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    for r, rng, col in [("AAA–A-","<2%","#00e676"),("BBB+–BBB-","3–5%","#ffd600"),
                        ("BB+–B","8–20%","#ff6d00"),("C/D","50%+","#ef4444")]:
        is_current = any(rating.startswith(x) for x in r.replace("–","|").split("|"))
        marker = "◀ " if is_current else ""
        st.markdown(f"""<div style="display:flex;justify-content:space-between;align-items:center;
            background:#111827;border:1px solid #1e2740;border-radius:6px;
            padding:6px 12px;margin:3px 0;font-size:0.8rem;">
            <span style="color:{col};font-weight:700">{marker}{r}</span>
            <span style="color:#8090b0">{rng}</span>
        </div>""", unsafe_allow_html=True)

    # Customer quick facts
    if customer_ctx:
        st.markdown('<div class="section-label">Applicant Profile</div>', unsafe_allow_html=True)
        for k, v in [("Occupation", customer_ctx.get("occupation","—")),
                     ("Annual Income", customer_ctx.get("income","—")),
                     ("Loan Amount", customer_ctx.get("loan_amount","—")),
                     ("Monthly EMI", customer_ctx.get("monthly_emi","—")),
                     ("Age", customer_ctx.get("age","—")),
                     ("Employment", customer_ctx.get("employment","—"))]:
            st.markdown(f"""<div style="display:flex;justify-content:space-between;
                background:#111827;border:1px solid #1e2740;border-radius:6px;
                padding:5px 10px;margin:2px 0;font-size:0.78rem;">
                <span style="color:#8090b0">{k}</span>
                <span style="color:#e8eaf0;font-weight:500">{v}</span>
            </div>""", unsafe_allow_html=True)

with col_features:
    if show_mode == "increase":
        section_title = "Top Risk Factors — What Is Driving Up The Risk"
    elif show_mode == "reduce":
        section_title = "Top Protective Factors — What Is Keeping The Risk Low"
    else:
        section_title = "Key Risk Factors —"

    st.markdown(f'<div class="section-label">{section_title}</div>', unsafe_allow_html=True)

    max_impact = max(abs(p[0]) for p in display_pairs) if display_pairs else 1

    if "ai_summaries" not in st.session_state:
        st.session_state.ai_summaries = {}

    for val, feat in display_pairs:
        impact_color  = "#ef4444" if val > 0 else "#10b981"
        impact_symbol = "▲ Increases Risk" if val > 0 else "▼ Reduces Risk"
        bar_w = int(abs(val) / max_impact * 100)
        feat_label = label(feat)
        raw_val = row[feat].values[0] if feat in row.columns else 0.0

        # Format raw value nicely
        if feat in ("DAYS_BIRTH", "AGE_YEARS"):
            display_val = f"{abs(raw_val)/365:.1f} yrs" if feat == "DAYS_BIRTH" else f"{raw_val:.1f} yrs"
        elif feat in ("DAYS_EMPLOYED",):
            display_val = f"{abs(raw_val)/365:.1f} yrs"
        elif feat in ("AMT_CREDIT","AMT_INCOME_TOTAL","AMT_ANNUITY"):
            display_val = f"₹{raw_val:,.0f}"
        elif feat in ("CREDIT_INCOME_RATIO","ANNUITY_INCOME_RATIO","GOODS_CREDIT_RATIO",
                      "BUREAU_DEBT_CREDIT_RATIO","INST_LATE_RATE","INST_L12M_LATE_RATE",
                      "PREV_REFUSAL_RATE","CC_UTILISATION_MAX","CC_L6M_UTILISATION_MEAN"):
            display_val = f"{raw_val:.2%}"
        else:
            display_val = f"{raw_val:.3f}"

        # Get AI explanation (cached per customer+feature)
        cache_key = f"{sk_id}_{feat}"
        if cache_key not in st.session_state.ai_summaries:
            if gemini_key :
                with st.spinner(f"Analysing {feat_label}..."):
                    ai_exp = get_ai_feature_explanation(
                        gemini_key, feat_label,
                        impact_symbol, display_val, customer_ctx, rating)
                st.session_state.ai_summaries[cache_key] = ai_exp
            else:
                st.session_state.ai_summaries[cache_key] = description(feat)

        ai_explanation = st.session_state.ai_summaries.get(cache_key, description(feat))

        st.markdown(f"""
        <div class="feature-card">
            <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px">
                <span style="color:#e8eaf0;font-size:0.9rem;font-weight:600">{feat_label}</span>
                <span style="color:{impact_color};font-size:0.78rem;font-weight:600">{impact_symbol}</span>
            </div>
            <div style="background:#1e2740;border-radius:3px;height:4px;margin-bottom:8px">
                <div style="background:{impact_color};width:{bar_w}%;height:4px;border-radius:3px"></div>
            </div>
            <div style="color:#9ba8c0;font-size:0.82rem;line-height:1.55">{ai_explanation}</div>
        </div>""", unsafe_allow_html=True)

st.divider()
# ── Chat ────────────────────────────────────────────────────────────────────
st.markdown("### 💬 Ask the AI about this risk profile")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        st.markdown(f'<div class="chat-bubble-user">🧑 {msg["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-bubble-ai">🤖 {msg["content"]}</div>', unsafe_allow_html=True)

user_input = st.chat_input("Ask anything about this customer's credit risk...")
if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.spinner("Thinking..."):
        reply = ask_groq(gemini_key, st.session_state.system_prompt, st.session_state.chat_history)
    st.session_state.chat_history.append({"role": "assistant", "content": reply})
    st.rerun()

# ── Suggested questions ────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Suggested Questions</div>', unsafe_allow_html=True)
suggestions = [
    "What is the biggest risk factor for this customer?",
    "What could improve this customer's credit rating?",
    "How does their occupation affect the risk?",
    "Is their income adequate for this loan?",
    "What does their repayment history look like?",
]
cols = st.columns(len(suggestions))
for col, q in zip(cols, suggestions):
    with col:
        if st.button(q, key=f"sugg_{q}"):
            st.session_state.chat_history.append({"role": "user", "content": q})
            with st.spinner("Thinking..."):
                reply = ask_groq(gemini_key, st.session_state.system_prompt, st.session_state.chat_history)
            st.session_state.chat_history.append({"role": "assistant", "content": reply})
            st.rerun()
