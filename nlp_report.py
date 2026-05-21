# nlp_report.py
# nlp_report.py (100% LOCAL — No API Required)

CLINICAL_CONTEXT = {
    "DR": {
        "finding": "Signs of Diabetic Retinopathy detected",
        "urgency": "HIGH — requires ophthalmologist referral",
        "risk": "Risk of vision loss without timely treatment"
    },
    "No_DR": {
        "finding": "No signs of Diabetic Retinopathy detected",
        "urgency": "LOW — routine annual follow-up recommended",
        "risk": "Continue monitoring — DR can develop over time"
    }
}


def generate_medical_report(prediction: str, confidence: float, patient_info: dict = None) -> str:
    """Generate structured medical report WITHOUT API"""

    ctx = CLINICAL_CONTEXT[prediction]

    patient_section = ""
    if patient_info:
        patient_section = f"""
Patient Details:
- Name           : {patient_info.get('name', 'N/A')}
- Age            : {patient_info.get('age', 'N/A')}
- Diabetes Type  : {patient_info.get('diabetes_type', 'N/A')}
- Duration       : {patient_info.get('years', 'N/A')} years
- HbA1c          : {patient_info.get('hba1c', 'N/A')} %
- Blood Pressure : {patient_info.get('bp', 'N/A')}
"""

    # ── Report Generation ──────────────────────────────
    report = f"""
================ DIABETIC RETINOPATHY REPORT ================

1. EXECUTIVE SUMMARY
The AI screening model predicts: {prediction} 
with a confidence of {confidence:.1%}.
{ctx['finding']}.

{patient_section}

2. CLINICAL FINDINGS
{ctx['finding']}.
This condition affects the blood vessels in the retina 
and may impact vision if not managed properly.

3. RISK ASSESSMENT
{ctx['risk']}

4. RECOMMENDED NEXT STEPS
"""

    # ── Conditional Recommendations ────────────────────
    if prediction == "DR":
        report += """
1. Consult an ophthalmologist within 1–2 weeks.
2. Undergo retinal imaging (fundus photography / OCT).
3. Monitor blood sugar levels strictly.
4. Follow prescribed treatment plan immediately.
"""
    else:
        report += """
1. Maintain regular eye check-ups annually.
2. Continue diabetes management.
3. Monitor vision changes (blurred vision, floaters).
"""

    report += f"""

5. LIFESTYLE & MANAGEMENT ADVICE
- Maintain controlled blood sugar levels
- Follow a balanced diabetic diet
- Exercise regularly (30 mins/day)
- Avoid smoking and alcohol
- Manage blood pressure and cholesterol

6. FOLLOW-UP SCHEDULE
{ "Immediate follow-up within 2 weeks" if prediction == "DR" else "Routine check-up in 12 months" }

=============================================================
NOTE: This is an AI-assisted screening result, not a final diagnosis.
Please consult a certified ophthalmologist.
=============================================================
"""

    return report


# ── Simple Q&A System (Rule-based NLP) ─────────────────
def answer_question(question: str, prediction: str, report_summary: str) -> str:
    """Basic local chatbot (no API)"""

    q = question.lower()

    if "serious" in q or "danger" in q:
        return "Diabetic Retinopathy can be serious if untreated. Early detection helps prevent vision loss. Please consult your doctor."

    elif "treatment" in q:
        if prediction == "DR":
            return "Treatment may include laser therapy, injections, or medication depending on severity. Please consult an ophthalmologist."
        else:
            return "No treatment needed currently, but regular monitoring is important."

    elif "curable" in q:
        return "Early stages can be managed effectively. Advanced stages require medical intervention."

    elif "doctor" in q:
        return "Yes, it is recommended to consult an eye specialist for proper evaluation."

    elif "normal" in q:
        if prediction == "No_DR":
            return "Yes, your result appears normal, but regular yearly check-ups are still important."
        else:
            return "No, signs of diabetic retinopathy are detected. Medical consultation is advised."

    else:
        return "I recommend consulting your doctor for accurate medical advice. Let me know if you have specific concerns."