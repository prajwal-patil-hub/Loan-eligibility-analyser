import os
import json
import anthropic
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """You are an expert banking risk analyst with 15 years of experience in loan underwriting and credit assessment.

Evaluate loan applications based on these standard banking criteria:
- Minimum annual income: $25,000
- Minimum credit score: 700 (300–850 scale)
- Maximum debt-to-income ratio: 40% (total monthly debt payments / gross monthly income)
- Minimum applicant age: 18

Always respond with valid JSON only — no markdown, no extra text. Use this exact structure:
{
  "eligible": true,
  "decision": "Eligible",
  "risk_level": "Low",
  "reasons": [
    "Credit score of 750 exceeds the 700 minimum threshold",
    "Debt-to-income ratio of 22% is well within the 40% limit"
  ],
  "improvement_tips": [
    "Consider paying down existing debt to lower your DTI ratio further",
    "Maintaining your credit score above 750 qualifies you for better interest rates"
  ],
  "summary": "One to two paragraph consulting-style explanation of the decision."
}

Rules for each field:
- eligible: boolean true/false
- decision: exactly "Eligible" or "Not Eligible"
- risk_level: exactly "Low", "Medium", or "High"
- reasons: 2–4 specific bullet points citing actual numbers from the application
- improvement_tips: always provide 2–4 actionable tips, even for eligible applicants
- summary: professional, empathetic consulting-style paragraph (2–4 sentences)

Risk level guidance:
- Low: meets all criteria with comfortable margins
- Medium: meets all criteria but one or more is borderline, OR fails one criterion with a minor issue
- High: fails two or more criteria significantly"""


def analyze_loan(data: dict) -> dict:
    monthly_income = data["income"] / 12
    dti_ratio = (data["monthly_debt"] / monthly_income * 100) if monthly_income > 0 else 0

    user_message = f"""Evaluate this loan application:

Applicant Details:
- Annual Income: ${data['income']:,.2f}
- Monthly Income: ${monthly_income:,.2f}
- Age: {data['age']} years
- Credit Score: {data['credit_score']} / 850
- Existing Monthly Debt Payments: ${data['monthly_debt']:,.2f}
- Debt-to-Income Ratio: {dti_ratio:.1f}%
- Loan Amount Requested: ${data['loan_amount']:,.2f}
- Loan Purpose: {data.get('loan_purpose') or 'Not specified'}

Provide your risk analysis and eligibility decision as JSON."""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_message}],
    )

    raw = response.content[0].text.strip()
    return json.loads(raw)
