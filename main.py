import json
import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from analyzer import analyze_loan

app = FastAPI(title="Loan Eligibility Analyzer")
app.mount("/static", StaticFiles(directory="static"), name="static")


class LoanApplication(BaseModel):
    income: float = Field(..., gt=0, description="Annual income in USD")
    age: int = Field(..., ge=1, le=120)
    credit_score: int = Field(..., ge=300, le=850)
    monthly_debt: float = Field(..., ge=0, description="Existing monthly debt payments in USD")
    loan_amount: float = Field(..., gt=0, description="Requested loan amount in USD")
    loan_purpose: str = Field(default="", max_length=200)

    @field_validator("income", "monthly_debt", "loan_amount")
    @classmethod
    def round_to_cents(cls, v: float) -> float:
        return round(v, 2)


@app.get("/")
def serve_frontend():
    return FileResponse("static/index.html")


@app.post("/analyze")
def analyze(application: LoanApplication):
    try:
        result = analyze_loan(application.model_dump())
        return result
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Claude returned an unexpected response format. Please try again.")
    except anthropic.APIStatusError as e:
        raise HTTPException(status_code=502, detail=f"AI service error: {e.message}")
    except anthropic.APIConnectionError:
        raise HTTPException(status_code=502, detail="Could not connect to AI service. Please try again.")
