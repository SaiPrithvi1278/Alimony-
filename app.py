# ── app.py ────────────────────────────────────────────────
# Run with:  streamlit run app.py

import streamlit as st
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from maintenance_ml.inference import (
    build_feature_row,
    load_structured_models,
    predict_structured_amount,
)

# ════════════════════════════════════════════════════════
# PAGE CONFIG
# ════════════════════════════════════════════════════════
st.set_page_config(
    page_title   = "Legal AI — Alimony Predictor",
    page_icon    = "⚖️",
    layout       = "wide",
    initial_sidebar_state = "expanded"
)

# ════════════════════════════════════════════════════════
# CUSTOM CSS
# ════════════════════════════════════════════════════════
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1B2A4A 0%, #0D9488 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-granted {
        background: linear-gradient(135deg, #065F46, #059669);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        font-size: 1.4rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .result-denied {
        background: linear-gradient(135deg, #991B1B, #DC2626);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        font-size: 1.4rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .amount-card {
        background: linear-gradient(135deg, #1B2A4A, #1e3a5f);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin: 1rem 0;
    }
    .reason-card {
        background: #F0FDF4;
        border-left: 4px solid #0D9488;
        padding: 1rem 1.5rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }
    .factor-positive {
        color: #059669;
        font-weight: bold;
    }
    .factor-negative {
        color: #DC2626;
        font-weight: bold;
    }
    .stMetric label { font-size: 0.8rem; }
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════
# LOAD MODEL — only once
# ════════════════════════════════════════════════════════
@st.cache_resource
def load_model():
    MODEL_DIR = "alimony_bert_model"
    tokenizer = AutoTokenizer.from_pretrained(
        "distilbert-base-uncased"
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR
    )
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = model.to(device)
    model.eval()
    return model, tokenizer, device

with st.spinner("⚖️ Loading Legal AI model..."):
    model, tokenizer, device = load_model()


@st.cache_resource
def load_amount_models():
    return load_structured_models()


amount_models = load_amount_models()


def predict_trained_amount(
    husband_income,
    wife_income,
    children,
    reason,
    debt,
    husband_assets,
    wife_assets,
    marriage_years,
    custody="not_applicable",
):
    if not amount_models:
        return None

    feature_row = build_feature_row(
        husband_income=husband_income,
        wife_income=wife_income,
        children=children,
        debt=debt,
        marriage_years=marriage_years,
        reason=reason,
        husband_assets=husband_assets,
        wife_assets=wife_assets,
        custody=custody,
    )
    prediction = predict_structured_amount(amount_models, feature_row)
    reasoning = (
        f"Trained structured amount model estimate: Rs {prediction['predicted_amount']:,.0f} per month. "
        f"Structured grant confidence: {prediction['grant_confidence']:.2f}%. "
        f"Key inputs used were husband income Rs {husband_income:,}, wife income Rs {wife_income:,}, "
        f"{children} children, debt Rs {debt:,}, marriage duration {marriage_years} years, and reason '{reason}'."
    )
    return {
        "amount": int(round(prediction["predicted_amount"])),
        "grant_prediction": prediction["grant_prediction"],
        "grant_confidence": prediction["grant_confidence"],
        "reasoning": reasoning,
    }

# ════════════════════════════════════════════════════════
# ALIMONY AMOUNT CALCULATOR
# Based on Section 125 CrPC & Rajnesh v Neha (SC 2020)
# ════════════════════════════════════════════════════════
def calculate_alimony(
    husband_income,
    wife_income,
    children,
    reason,
    debt,
    husband_assets,
    wife_assets,
    marriage_years,
    tone
):
    """
    Calculate alimony amount and generate full reasoning.
    Returns: amount (int), breakdown (list), reasoning (str)
    """
    breakdown = []
    reasoning_points = []

    # ── Net income after basic living expenses ────────────
    # Court deducts ~30% for basic living of husband
    husband_net = husband_income * 0.70

    # ── Step 1: Base amount (25% of husband net income) ───
    # Source: Rajnesh v Neha, Supreme Court 2020
    base = husband_net * 0.25
    breakdown.append({
        "factor"  : "Base Amount (25% of husband net income)",
        "amount"  : base,
        "type"    : "base",
        "reason"  : f"Supreme Court guideline: 25% of husband's net monthly income (Rs {husband_net:,.0f})"
    })
    reasoning_points.append(
        f"The base maintenance is calculated at 25% of the husband's net income "
        f"(Rs {husband_income:,} × 70% living deduction = Rs {husband_net:,.0f}), "
        f"yielding a base of Rs {base:,.0f} as per the Supreme Court's ruling in Rajnesh v Neha (2020)."
    )

    # ── Step 2: Wife income deduction ────────────────────
    wife_adjustment = 0
    if wife_income > 0:
        # Court reduces maintenance proportional to wife's earning
        wife_ratio      = wife_income / husband_income
        wife_adjustment = -(base * min(wife_ratio * 0.5, 0.40))
        breakdown.append({
            "factor" : f"Wife's Income Deduction (earns Rs {wife_income:,}/month)",
            "amount" : wife_adjustment,
            "type"   : "deduction",
            "reason" : "Wife's independent income reduces dependency. Deduction proportional to earning ratio."
        })
        reasoning_points.append(
            f"Since the wife earns Rs {wife_income:,} per month, "
            f"a proportional deduction of Rs {abs(wife_adjustment):,.0f} is applied "
            f"reflecting reduced financial dependency."
        )
    else:
        breakdown.append({
            "factor" : "Wife has NO independent income",
            "amount" : base * 0.05,
            "type"   : "addition",
            "reason" : "Zero earning capacity increases maintenance obligation."
        })
        reasoning_points.append(
            "The wife has no independent source of income, increasing the husband's "
            "maintenance obligation. An additional 5% is added to reflect complete dependency."
        )
        wife_adjustment = base * 0.05

    # ── Step 3: Children ─────────────────────────────────
    child_amount = 0
    if children > 0:
        # 5% per child of base, capped at 20%
        child_pct    = min(children * 0.05, 0.20)
        child_amount = base * child_pct
        breakdown.append({
            "factor" : f"Child Support ({children} child{'ren' if children > 1 else ''})",
            "amount" : child_amount,
            "type"   : "addition",
            "reason" : f"Rs {child_amount/children:,.0f} per child for education, nutrition and welfare."
        })
        reasoning_points.append(
            f"Child welfare is a paramount consideration. "
            f"An additional Rs {child_amount:,.0f} is added for the support of "
            f"{children} minor child{'ren' if children > 1 else ''}, "
            f"covering education, healthcare, and basic needs."
        )

    # ── Step 4: Domestic violence enhancement ────────────
    violence_amount = 0
    if reason == "domestic violence":
        violence_amount = base * 0.15
        breakdown.append({
            "factor" : "Domestic Violence Enhancement",
            "amount" : violence_amount,
            "type"   : "addition",
            "reason" : "Courts consistently award enhanced maintenance where domestic violence is proven."
        })
        reasoning_points.append(
            f"The presence of domestic violence is a serious aggravating factor. "
            f"An enhancement of Rs {violence_amount:,.0f} (15% of base) is applied "
            f"as courts consistently award higher maintenance in such cases to deter future violence "
            f"and compensate for physical and mental trauma sustained."
        )
    elif reason == "financial neglect":
        violence_amount = base * 0.08
        breakdown.append({
            "factor" : "Financial Neglect Enhancement",
            "amount" : violence_amount,
            "type"   : "addition",
            "reason" : "Financial neglect demonstrates deliberate non-support, warranting higher maintenance."
        })

    # ── Step 5: Long marriage ─────────────────────────────
    marriage_bonus = 0
    if marriage_years > 10:
        marriage_bonus = base * 0.10
        breakdown.append({
            "factor" : f"Long Marriage Bonus ({marriage_years} years)",
            "amount" : marriage_bonus,
            "type"   : "addition",
            "reason" : "Long-term marriages create greater economic interdependence and career sacrifice."
        })
        reasoning_points.append(
            f"The marriage lasted {marriage_years} years, creating significant economic "
            f"interdependence. The wife may have sacrificed career advancement for household "
            f"and child-rearing responsibilities. A long-marriage adjustment of "
            f"Rs {marriage_bonus:,.0f} is applied."
        )
    elif marriage_years > 7:
        marriage_bonus = base * 0.05
        breakdown.append({
            "factor" : f"Marriage Duration Adjustment ({marriage_years} years)",
            "amount" : marriage_bonus,
            "type"   : "addition",
            "reason" : "Marriage over 7 years indicates established economic partnership."
        })

    # ── Step 6: Husband assets ────────────────────────────
    asset_addition = 0
    if husband_assets == "multiple_properties":
        asset_addition = base * 0.12
        breakdown.append({
            "factor" : "Husband's Multiple Properties",
            "amount" : asset_addition,
            "type"   : "addition",
            "reason" : "Ownership of multiple properties indicates concealed income and higher standard of living."
        })
        reasoning_points.append(
            f"The husband owns multiple properties, indicating a higher actual standard of living "
            f"beyond declared income. Courts consider asset base when determining maintenance. "
            f"An asset-based addition of Rs {asset_addition:,.0f} is applied."
        )
    elif husband_assets == "business_owner":
        asset_addition = base * 0.18
        breakdown.append({
            "factor" : "Husband Owns Business",
            "amount" : asset_addition,
            "type"   : "addition",
            "reason" : "Business owners often under-declare income. Courts apply liberal interpretation."
        })
        reasoning_points.append(
            "The husband is a business owner. Courts apply a liberal interpretation "
            "of income in such cases as business income is often under-declared. "
            f"A business-owner premium of Rs {asset_addition:,.0f} is applied."
        )
    elif husband_assets == "no_assets":
        breakdown.append({
            "factor" : "Husband Has No Significant Assets",
            "amount" : 0,
            "type"   : "neutral",
            "reason" : "No asset-based adjustment applied."
        })

    # ── Step 7: Wife assets deduction ────────────────────
    wife_asset_ded = 0
    if wife_assets == "property_owner":
        wife_asset_ded = -(base * 0.08)
        breakdown.append({
            "factor" : "Wife Owns Property",
            "amount" : wife_asset_ded,
            "type"   : "deduction",
            "reason" : "Wife's property ownership indicates financial security, reducing dependency."
        })
    elif wife_assets == "business_owner":
        wife_asset_ded = -(base * 0.15)
        breakdown.append({
            "factor" : "Wife Owns Business",
            "amount" : wife_asset_ded,
            "type"   : "deduction",
            "reason" : "Wife's business ownership substantially reduces maintenance need."
        })

    # ── Step 8: Husband debt ──────────────────────────────
    debt_deduction = 0
    if debt > 50000:
        debt_units  = (debt - 50000) / 50000
        debt_pct    = min(debt_units * 0.04, 0.15)
        debt_deduction = -(base * debt_pct)
        breakdown.append({
            "factor" : f"Husband's Debt Burden (Rs {debt:,})",
            "amount" : debt_deduction,
            "type"   : "deduction",
            "reason" : f"Outstanding debt of Rs {debt:,} reduces actual disposable income available for maintenance."
        })
        reasoning_points.append(
            f"The husband has outstanding debts of Rs {debt:,}, which reduce his "
            f"actual disposable income. A proportional deduction of "
            f"Rs {abs(debt_deduction):,.0f} is applied to reflect this reduced capacity."
        )

    # ── Step 9: Calculate total ───────────────────────────
    total = (
        base
        + wife_adjustment
        + child_amount
        + violence_amount
        + marriage_bonus
        + asset_addition
        + wife_asset_ded
        + debt_deduction
    )

    # ── Step 10: Apply cap (cannot exceed 1/3 net income) ─
    cap          = husband_net / 3
    cap_applied  = False
    if total > cap:
        total      = cap
        cap_applied = True
        reasoning_points.append(
            f"The calculated amount exceeded the legal cap of 1/3rd of the husband's "
            f"net income (Rs {cap:,.0f}). The amount has been capped at Rs {cap:,.0f} "
            f"as per established precedent."
        )

    # ── Step 11: Apply minimum ────────────────────────────
    minimum = 3000 if husband_income > 15000 else 1500
    if total < minimum and total > 0:
        total = minimum
        reasoning_points.append(
            f"The calculated amount was below the minimum maintenance threshold of "
            f"Rs {minimum:,}/month. The amount has been set at the minimum."
        )

    # ── Final reasoning summary ───────────────────────────
    final_reasoning = (
        f"Based on a comprehensive analysis of the case under Section 125 CrPC "
        f"and the guidelines established in Rajnesh v Neha (2020), the recommended "
        f"monthly maintenance is Rs {total:,.0f}. " +
        " ".join(reasoning_points)
    )
    if cap_applied:
        final_reasoning += (
            f" Note: The 1/3rd income cap has been applied as per Kulbhushan Kumar v "
            f"Raj Kumari (SC)."
        )

    return int(total), breakdown, final_reasoning


# ════════════════════════════════════════════════════════
# PREDICTION FUNCTION
# ════════════════════════════════════════════════════════
def predict(text):
    inputs = tokenizer(
        text,
        return_tensors = "pt",
        truncation     = True,
        max_length     = 256,
        padding        = True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)[0]
    pred  = torch.argmax(outputs.logits, dim=1).item()
    conf  = probs[pred].item()

    return {
        "prediction"   : pred,
        "confidence"   : round(conf * 100, 2),
        "prob_no"      : round(probs[0].item() * 100, 2),
        "prob_granted" : round(probs[1].item() * 100, 2),
    }


# ════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚖️ Legal AI")
    st.caption("Alimony & Maintenance Predictor")
    st.divider()

    st.markdown("### 📊 Model Performance")
    c1, c2 = st.columns(2)
    c1.metric("F1 Score", "0.831")
    c2.metric("Accuracy", "83.7%")
    c1.metric("Precision", "81.9%")
    c2.metric("Recall", "84.4%")

    st.divider()
    st.markdown("### ⚖️ Legal Basis")
    st.info(
        "Amount calculation based on:\n\n"
        "• **Rajnesh v Neha** (SC 2020)\n"
        "• **Section 125 CrPC**\n"
        "• **Hindu Marriage Act**\n"
        "• **Kulbhushan v Raj Kumari** (1/3 cap)"
    )
    st.divider()
    st.markdown("### 🧠 Amount Model")
    if amount_models:
        st.success("Trained amount model loaded from artifacts/models/structured")
    else:
        st.warning("Trained amount model not found. Using legacy rule-based fallback.")
    st.divider()
    st.markdown("### ⚠️ Disclaimer")
    st.warning(
        "This is an AI decision-support tool "
        "for educational purposes only. "
        "Not a substitute for legal advice. "
        "Always consult a qualified advocate."
    )

# ════════════════════════════════════════════════════════
# MAIN HEADER
# ════════════════════════════════════════════════════════
st.markdown("""
<div class="main-header">
    <h1>⚖️ Legal AI: Alimony & Maintenance Predictor</h1>
    <p>Section 125 CrPC · Powered by DistilBERT · Based on Supreme Court Guidelines</p>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Full Case Analysis",
    "📝 Sample Cases",
    "📊 Amount Calculator Only",
    "ℹ️ How It Works"
])


# ════════════════════════════════════════════════════════
# TAB 1: FULL CASE ANALYSIS
# ════════════════════════════════════════════════════════
with tab1:

    st.subheader("Enter Complete Case Details")

    # ── ROW 1: Financial Details ──────────────────────────
    st.markdown("#### 💰 Financial Information")
    f1, f2, f3, f4 = st.columns(4)

    with f1:
        husband_income = st.number_input(
            "Husband Income (₹/month)",
            min_value    = 0,
            max_value    = 500000,
            value        = 50000,
            step         = 1000,
            help         = "Gross monthly income of husband"
        )
    with f2:
        wife_income = st.number_input(
            "Wife Income (₹/month)",
            min_value    = 0,
            max_value    = 200000,
            value        = 0,
            step         = 1000,
            help         = "0 if wife is not employed"
        )
    with f3:
        expenses = st.number_input(
            "Monthly Expenses (₹)",
            min_value    = 0,
            max_value    = 200000,
            value        = 20000,
            step         = 1000,
            help         = "Household monthly expenses"
        )
    with f4:
        debt = st.number_input(
            "Husband's Outstanding Debt (₹)",
            min_value    = 0,
            max_value    = 1000000,
            value        = 0,
            step         = 5000,
            help         = "Total outstanding loans/debts"
        )

    # ── ROW 2: Personal Details ───────────────────────────
    st.markdown("#### 👨‍👩‍👧 Personal Details")
    p1, p2, p3, p4 = st.columns(4)

    with p1:
        marriage_years = st.slider(
            "Marriage Duration (years)",
            min_value = 1,
            max_value = 30,
            value     = 5
        )
    with p2:
        children = st.slider(
            "Number of Children",
            min_value = 0,
            max_value = 6,
            value     = 0
        )
    with p3:
        reason = st.selectbox(
            "Divorce Reason",
            options = [
                "domestic violence",
                "financial neglect",
                "mutual incompatibility",
                "husband addiction issues",
                "abandonment after marriage",
                "frequent family disputes",
                "mental health concerns",
                "long term separation"
            ]
        )
    with p4:
        tone = st.selectbox(
            "Petitioner Tone",
            options = [
                "emotionally distressed",
                "legally assertive",
                "financially vulnerable",
                "seeking peaceful settlement",
                "neutral and cooperative",
                "uncertain about future"
            ]
        )

    # ── ROW 3: Assets ─────────────────────────────────────
    st.markdown("#### 🏠 Assets & Property")
    a1, a2, a3 = st.columns(3)

    with a1:
        husband_assets = st.selectbox(
            "Husband's Assets",
            options = [
                "no_assets",
                "one_property",
                "multiple_properties",
                "business_owner",
                "investments_savings",
                "vehicle_only"
            ],
            format_func = lambda x: {
                "no_assets"           : "No significant assets",
                "one_property"        : "Owns one property",
                "multiple_properties" : "Owns multiple properties",
                "business_owner"      : "Business owner",
                "investments_savings" : "Has investments/savings",
                "vehicle_only"        : "Vehicle only"
            }[x]
        )
    with a2:
        wife_assets = st.selectbox(
            "Wife's Assets",
            options = [
                "no_assets",
                "property_owner",
                "business_owner",
                "jewellery_savings",
                "inherited_property"
            ],
            format_func = lambda x: {
                "no_assets"          : "No significant assets",
                "property_owner"     : "Owns property",
                "business_owner"     : "Owns business",
                "jewellery_savings"  : "Jewellery / savings",
                "inherited_property" : "Inherited property"
            }[x]
        )
    with a3:
        joint_property = st.selectbox(
            "Joint Property",
            options = [
                "no_joint_property",
                "joint_home",
                "joint_dispute",
                "wife_contributed"
            ],
            format_func = lambda x: {
                "no_joint_property" : "No joint property",
                "joint_home"        : "Joint matrimonial home",
                "joint_dispute"     : "Property under dispute",
                "wife_contributed"  : "Wife contributed to purchase"
            }[x]
        )

    # ── ROW 4: Additional Context ─────────────────────────
    st.markdown("#### 📋 Additional Case Context")
    ctx1, ctx2 = st.columns(2)

    with ctx1:
        custody = st.selectbox(
            "Child Custody",
            ["not_applicable", "wife_custody",
             "husband_custody", "shared_custody",
             "disputed_custody"]
        )
        separation_years = st.slider(
            "Years Separated (before filing)",
            0, 10, 0
        )
    with ctx2:
        mediation = st.checkbox(
            "Family mediation was attempted", value=False
        )
        violence_reported = st.checkbox(
            "Violence reported to police / FIR filed",
            value=False
        )

    # ── EXTRA CONTEXT TEXT ────────────────────────────────
    extra_context = st.text_area(
        "Any additional case details (optional)",
        placeholder=(
            "E.g. Medical expenses, employment history, "
            "specific circumstances..."
        ),
        height=80
    )

    st.divider()

    # ── PREDICT BUTTON ────────────────────────────────────
    predict_btn = st.button(
        "⚖️ Analyse Case & Calculate Maintenance",
        type             = "primary",
        use_container_width = True
    )

    if predict_btn:

        # Build case text for NLP model
        property_text = {
            "no_assets"           : "no major assets",
            "one_property"        : "husband owns one property",
            "multiple_properties" : "husband owns multiple properties",
            "business_owner"      : "husband is a business owner",
            "investments_savings" : "husband has investments and savings",
            "vehicle_only"        : "husband owns a vehicle"
        }[husband_assets]

        joint_text = {
            "no_joint_property" : "",
            "joint_home"        : "The couple owns a joint matrimonial home.",
            "joint_dispute"     : "There is ongoing property litigation.",
            "wife_contributed"  : "Wife contributed to house purchase."
        }[joint_property]

        violence_text = "The dispute involves domestic violence." \
            if reason == "domestic violence" else \
            f"The dispute involves {reason}."

        fir_text = "An FIR has been filed for domestic violence." \
            if violence_reported else ""

        mediation_text = "Family mediation attempts were unsuccessful." \
            if mediation else ""

        custody_text = {
            "not_applicable"  : "",
            "wife_custody"    : "Wife has custody of the children.",
            "husband_custody" : "Husband has custody of the children.",
            "shared_custody"  : "Parents share custody of the children.",
            "disputed_custody": "Custody of minor child is under dispute."
        }[custody]

        case_text = (
            f"The petitioner is {tone}. "
            f"The marriage lasted {marriage_years} years. "
            f"Wife earns approximately Rs {wife_income:,} per month "
            f"while husband earns around Rs {husband_income:,}. "
            f"They have {children} children. "
            f"Monthly household expenses are estimated at Rs {expenses:,}. "
            f"{violence_text} "
            f"It is noted that {property_text}. "
            f"Outstanding debts of Rs {debt:,} are reported by the respondent. "
            f"{joint_text} {fir_text} {mediation_text} {custody_text} "
            f"{extra_context}"
        ).strip()

        # Run NLP prediction
        with st.spinner("Analysing case with Legal AI..."):
            nlp_result = predict(case_text)

        # Calculate alimony amount
        legacy_amount, breakdown, legacy_reasoning = calculate_alimony(
            husband_income = husband_income,
            wife_income    = wife_income,
            children       = children,
            reason         = reason,
            debt           = debt,
            husband_assets = husband_assets,
            wife_assets    = wife_assets,
            marriage_years = marriage_years,
            tone           = tone
        )
        trained_amount_result = predict_trained_amount(
            husband_income = husband_income,
            wife_income    = wife_income,
            children       = children,
            reason         = reason,
            debt           = debt,
            husband_assets = husband_assets,
            wife_assets    = wife_assets,
            marriage_years = marriage_years,
            custody        = custody,
        )
        use_trained_amount = (
            trained_amount_result is not None and
            nlp_result["prediction"] == 1
        )
        alimony_amount = (
            trained_amount_result["amount"]
            if use_trained_amount else legacy_amount
        )
        reasoning = (
            trained_amount_result["reasoning"]
            if use_trained_amount else legacy_reasoning
        )

        # ── DISPLAY RESULTS ───────────────────────────────
        st.markdown("---")
        st.markdown("## 📋 Case Analysis Results")

        res_col, amt_col = st.columns(2)

        # Left: Prediction result
        with res_col:
            if nlp_result["prediction"] == 1:
                st.markdown(
                    '<div class="result-granted">'
                    '✅ Maintenance SHOULD BE GRANTED'
                    '</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div class="result-denied">'
                    '❌ Maintenance NOT Recommended'
                    '</div>',
                    unsafe_allow_html=True
                )

            # Confidence
            st.markdown(
                f"**Model Confidence: {nlp_result['confidence']}%**"
            )
            st.progress(nlp_result["confidence"] / 100)

            c1, c2 = st.columns(2)
            c1.metric("Prob: No Maintenance",
                      f"{nlp_result['prob_no']}%")
            c2.metric("Prob: Granted",
                      f"{nlp_result['prob_granted']}%")

        # Right: Amount result
        with amt_col:
            if nlp_result["prediction"] == 1:
                st.markdown(
                    f'<div class="amount-card">'
                    f'<p style="font-size:0.9rem;margin:0">Recommended Monthly Maintenance</p>'
                    f'<h1 style="font-size:3rem;margin:0.5rem 0">₹{alimony_amount:,}</h1>'
                    f'<p style="font-size:0.8rem;margin:0">per month</p>'
                    f'<p style="font-size:0.75rem;margin-top:0.5rem;opacity:0.8">'
                    f'Annual: ₹{alimony_amount*12:,}</p>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                if use_trained_amount:
                    st.caption(
                        f"Using trained amount model • structured grant confidence "
                        f"{trained_amount_result['grant_confidence']}%"
                    )
                else:
                    st.caption("Using legacy rule-based amount calculator")
            else:
                st.info(
                    "No maintenance amount calculated as "
                    "the model predicts maintenance is not warranted."
                )

        # ── AMOUNT BREAKDOWN TABLE ─────────────────────────
        if nlp_result["prediction"] == 1:
            st.markdown("### 📊 Maintenance Amount Breakdown")
            if use_trained_amount:
                col1, col2, col3 = st.columns(3)
                col1.metric("Model Estimate", f"₹{alimony_amount:,}")
                col2.metric("Grant Confidence", f"{trained_amount_result['grant_confidence']}%")
                col3.metric("Annual Estimate", f"₹{alimony_amount*12:,}")
                st.caption(
                    "This amount comes from the trained structured maintenance model "
                    "saved in artifacts/models/structured."
                )
            else:
                total_check = 0
                for item in breakdown:
                    col_f, col_a, col_r = st.columns([3, 1, 4])
                    icon = (
                        "➕" if item["type"] == "addition"
                        else "➖" if item["type"] == "deduction"
                        else "📌"
                    )
                    with col_f:
                        st.write(f"{icon} **{item['factor']}**")
                    with col_a:
                        amount = item["amount"]
                        color  = (
                            "factor-positive" if amount >= 0
                            else "factor-negative"
                        )
                        st.markdown(
                            f'<span class="{color}">₹{amount:+,.0f}</span>',
                            unsafe_allow_html=True
                        )
                    with col_r:
                        st.caption(item["reason"])

                    if item["type"] != "neutral":
                        total_check += amount

            st.divider()
            st.markdown(
                f"**Total Recommended Amount: "
                f"₹{alimony_amount:,}/month**  "
                f"*(Annual: ₹{alimony_amount*12:,})*"
            )

            # ── LEGAL REASONING ───────────────────────────
            st.markdown("### ⚖️ Legal Reasoning")
            st.markdown(
                f'<div class="reason-card">{reasoning}</div>',
                unsafe_allow_html=True
            )

            # ── LEGAL REFERENCES ──────────────────────────
            if not use_trained_amount:
                with st.expander("📚 Legal Precedents Applied"):
                    st.markdown("""
                    | Case | Principle Applied |
                    |------|------------------|
                    | **Rajnesh v Neha** (SC 2020) | 25% of net income as base maintenance |
                    | **Kulbhushan Kumar v Raj Kumari** | 1/3rd net income cap |
                    | **Chanmuniya v Virendra** (SC 2010) | Broad interpretation of wife |
                    | **Bhuvan Mohan Singh v Meena** (SC 2014) | Enhanced maintenance for violence |
                    | **Section 125 CrPC** | Statutory framework |
                    """)

        # ── INCOME ANALYSIS ───────────────────────────────
        st.markdown("### 💰 Income & Financial Analysis")
        ia1, ia2, ia3, ia4 = st.columns(4)

        gap = husband_income - wife_income
        ia1.metric("Income Gap", f"₹{gap:,}/month")
        ia2.metric("Husband Net (70%)", f"₹{int(husband_income*0.7):,}")
        ia3.metric(
            "Maintenance as % of Income",
            f"{(alimony_amount/husband_income*100):.1f}%"
            if nlp_result["prediction"] == 1 else "N/A"
        )
        ia4.metric(
            "Husband Take-Home After",
            f"₹{husband_income - alimony_amount:,}"
            if nlp_result["prediction"] == 1 else f"₹{husband_income:,}"
        )

        # ── CASE TEXT USED ────────────────────────────────
        with st.expander("📄 View Case Text Sent to AI Model"):
            st.text_area("Case Summary", case_text, height=150)


# ════════════════════════════════════════════════════════
# TAB 2: SAMPLE CASES
# ════════════════════════════════════════════════════════
with tab2:
    st.subheader("📝 Try These Sample Cases")

    samples = [
        {
            "title"  : "🟢 Case 1: Domestic Violence + High Income Gap",
            "params" : {
                "husband_income": 95000, "wife_income": 6000,
                "marriage_years": 12, "children": 3,
                "reason": "domestic violence", "debt": 10000,
                "husband_assets": "multiple_properties",
                "wife_assets": "no_assets", "tone": "emotionally distressed"
            },
            "text"   : (
                "The petitioner is emotionally distressed. The marriage lasted "
                "12 years. Wife earns Rs 6,000 per month while husband earns "
                "Rs 95,000. They have 3 children. The dispute involves domestic "
                "violence. Husband owns multiple properties. Outstanding debts "
                "of Rs 10,000 are reported."
            )
        },
        {
            "title"  : "🔴 Case 2: Short Marriage + Both Earning",
            "params" : {
                "husband_income": 42000, "wife_income": 38000,
                "marriage_years": 2, "children": 0,
                "reason": "mutual incompatibility", "debt": 75000,
                "husband_assets": "no_assets",
                "wife_assets": "no_assets", "tone": "neutral and cooperative"
            },
            "text"   : (
                "The petitioner is neutral and cooperative. The marriage lasted "
                "2 years. Wife earns Rs 38,000 per month while husband earns "
                "Rs 42,000. No children. The dispute involves mutual "
                "incompatibility. Outstanding debts of Rs 75,000."
            )
        },
        {
            "title"  : "🟡 Case 3: Business Owner + Borderline",
            "params" : {
                "husband_income": 80000, "wife_income": 15000,
                "marriage_years": 8, "children": 1,
                "reason": "financial neglect", "debt": 40000,
                "husband_assets": "business_owner",
                "wife_assets": "jewellery_savings",
                "tone": "financially vulnerable"
            },
            "text"   : (
                "The petitioner is financially vulnerable. The marriage lasted "
                "8 years. Wife earns Rs 15,000 per month while husband earns "
                "Rs 80,000. One child. Husband is a business owner. "
                "Outstanding debts of Rs 40,000."
            )
        },
    ]

    for sample in samples:
        with st.expander(sample["title"]):
            st.info(sample["text"])
            if st.button(f"Analyse This Case", key=sample["title"]):
                res = predict(sample["text"])
                amt, bk, rsn = calculate_alimony(**sample["params"])

                if res["prediction"] == 1:
                    st.success(
                        f"✅ Maintenance GRANTED — "
                        f"{res['confidence']}% confidence"
                    )
                    st.markdown(
                        f"### Recommended Amount: ₹{amt:,}/month"
                    )
                    st.caption(rsn[:300] + "...")
                else:
                    st.error(
                        f"❌ No Maintenance — "
                        f"{res['confidence']}% confidence"
                    )


# ════════════════════════════════════════════════════════
# TAB 3: AMOUNT CALCULATOR ONLY
# ════════════════════════════════════════════════════════
with tab3:
    st.subheader("💰 Maintenance Amount Calculator")
    st.caption(
        "Calculate the estimated maintenance amount directly "
        "without running the AI prediction model."
    )

    ca1, ca2 = st.columns(2)

    with ca1:
        c_husband_income = st.number_input(
            "Husband Income (₹/month)", 0, 500000, 60000, 1000,
            key="calc_husband"
        )
        c_wife_income = st.number_input(
            "Wife Income (₹/month)", 0, 200000, 0, 1000,
            key="calc_wife"
        )
        c_children = st.slider(
            "Children", 0, 5, 1, key="calc_children"
        )
        c_reason = st.selectbox(
            "Divorce Reason", [
                "mutual incompatibility", "domestic violence",
                "financial neglect", "abandonment after marriage",
                "frequent family disputes"
            ], key="calc_reason"
        )

    with ca2:
        c_debt = st.number_input(
            "Outstanding Debt (₹)", 0, 1000000, 0, 5000,
            key="calc_debt"
        )
        c_marriage = st.slider(
            "Marriage Years", 1, 30, 7, key="calc_marriage"
        )
        c_h_assets = st.selectbox(
            "Husband Assets", [
                "no_assets", "one_property",
                "multiple_properties", "business_owner"
            ], key="calc_hassets"
        )
        c_w_assets = st.selectbox(
            "Wife Assets", [
                "no_assets", "property_owner",
                "jewellery_savings", "business_owner"
            ], key="calc_wassets"
        )

    if st.button(
        "💰 Calculate Maintenance Amount",
        type="primary",
        use_container_width=True,
        key="calc_btn"
    ):
        trained_calc = predict_trained_amount(
            husband_income = c_husband_income,
            wife_income    = c_wife_income,
            children       = c_children,
            reason         = c_reason,
            debt           = c_debt,
            husband_assets = c_h_assets,
            wife_assets    = c_w_assets,
            marriage_years = c_marriage,
        )
        amt, bk, rsn = calculate_alimony(
            husband_income = c_husband_income,
            wife_income    = c_wife_income,
            children       = c_children,
            reason         = c_reason,
            debt           = c_debt,
            husband_assets = c_h_assets,
            wife_assets    = c_w_assets,
            marriage_years = c_marriage,
            tone           = "emotionally distressed"
        )
        use_trained_calc = trained_calc is not None and trained_calc["grant_prediction"] == 1
        display_amount = trained_calc["amount"] if use_trained_calc else amt
        display_reasoning = trained_calc["reasoning"] if use_trained_calc else rsn

        st.markdown(
            f'<div class="amount-card">'
            f'<p>Estimated Monthly Maintenance</p>'
            f'<h1>₹{display_amount:,}</h1>'
            f'<p>Annual: ₹{display_amount*12:,}</p>'
            f'</div>',
            unsafe_allow_html=True
        )
        if use_trained_calc:
            st.caption(
                f"Using trained amount model • structured grant confidence "
                f"{trained_calc['grant_confidence']}%"
            )
        else:
            st.caption("Using legacy rule-based fallback because the trained model did not predict grant.")

        st.markdown("#### Breakdown")
        if use_trained_calc:
            c1, c2, c3 = st.columns(3)
            c1.metric("Model Estimate", f"₹{display_amount:,}")
            c2.metric("Grant Confidence", f"{trained_calc['grant_confidence']}%")
            c3.metric("Income Gap", f"₹{c_husband_income - c_wife_income:,}")
        else:
            for item in bk:
                icon = "➕" if item["type"] == "addition" \
                    else "➖" if item["type"] == "deduction" \
                    else "📌"
                col1, col2 = st.columns([4, 2])
                col1.write(f"{icon} {item['factor']}")
                col2.write(
                    f"₹{item['amount']:+,.0f}"
                )

        st.markdown("#### Legal Reasoning")
        st.markdown(
            f'<div class="reason-card">{display_reasoning}</div>',
            unsafe_allow_html=True
        )


# ════════════════════════════════════════════════════════
# TAB 4: HOW IT WORKS
# ════════════════════════════════════════════════════════
with tab4:
    st.subheader("ℹ️ How the Legal AI Works")

    st.markdown("### 🤖 AI Prediction (Will Maintenance Be Granted?)")
    cols = st.columns(3)
    steps = [
        ("1. Input", "Case facts entered as structured form"),
        ("2. Build Text", "Form data converted to natural language paragraph"),
        ("3. Tokenise", "Text split into 30,522-vocab subword tokens"),
        ("4. Encode", "6 transformer layers process token relationships"),
        ("5. Classify", "Linear layer maps to 2 classes (granted/denied)"),
        ("6. Predict", "Softmax gives probability for each class"),
    ]
    for i, (title, desc) in enumerate(steps):
        cols[i % 3].info(f"**{title}**\n\n{desc}")

    st.divider()
    st.markdown("### 💰 Amount Calculation (How Much?)")
    if amount_models:
        st.markdown("""
        The app currently prefers the trained structured maintenance model saved in `artifacts/models/structured`.

        | Input Group | Examples |
        |-------------|----------|
        | **Financial** | Husband income, wife income, liabilities |
        | **Family** | Children, custody, marriage duration |
        | **Legal** | Law basis, order stage, court level |
        | **Risk factors** | Domestic violence, neglect, medical expenses |
        """)
    else:
        st.markdown("""
        The maintenance amount is calculated using Indian court precedents:

        | Step | Formula | Source |
        |------|---------|--------|
        | **Base amount** | 25% of husband's net income | Rajnesh v Neha (SC 2020) |
        | **Maximum cap** | 1/3 of net income | Kulbhushan Kumar v Raj Kumari |
        | **Wife's income** | Proportional deduction | Standard judicial practice |
        | **Per child** | +5% of base per child | Section 125 CrPC |
        | **Violence** | +15% enhancement | Bhuvan Mohan Singh v Meena |
        | **Assets** | +8 to +18% based on assets | Judicial discretion |
        | **Debt** | Proportional deduction | Financial capacity principle |
        """)

    st.divider()
    st.markdown("### 📚 Legal Datasets to Improve This Model")
    st.markdown("""
    | Dataset | URL | What It Contains |
    |---------|-----|-----------------|
    | **Indian Kanoon** | indiankanoon.org/api | 30+ years Indian judgments |
    | **eCourts India** | services.ecourts.gov.in | District court cases |
    | **Supreme Court** | main.sci.gov.in/judgments | SC maintenance judgments |
    | **InLegalNLP** | huggingface.co/InLegalNLP | Indian legal NLP datasets |
    | **ILSI** | huggingface.co/datasets | Indian Legal State Instruments |
    """)

# ── Footer ────────────────────────────────────────────────
st.divider()
st.caption(
    "⚖️ Legal AI: Alimony Predictor  |  "
    "DistilBERT + Section 125 CrPC Guidelines  |  "
    "Educational purposes only  |  "
    "Consult a qualified advocate for legal matters"
)
