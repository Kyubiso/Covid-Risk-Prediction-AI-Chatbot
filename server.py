from __future__ import annotations

import os

from src.agents.covid_agent import build_agent_summary, run_covid_agent
from src.tools.predict import (
    predict_covid_risk,
    predict_death_risk,
    predict_hospitalization_risk,
)
from src.tools.explain import (
    explain_covid_risk,
    explain_death_risk,
    explain_hospitalization_risk,
)


def main() -> None:
    try:
        from fastmcp import FastMCP
    except ImportError as exc:
        raise SystemExit(
            "FastMCP is not installed. Run `pip install -r requirements.txt` first."
        ) from exc

    host = os.getenv("MCP_SERVER_HOST", "0.0.0.0")
    port = int(os.getenv("MCP_SERVER_PORT", "8080"))
    transport = os.getenv("MCP_SERVER_TRANSPORT", "streamable-http")

    mcp = FastMCP("COVID Risk Prediction Server", host=host, port=port)

    @mcp.tool()
    def project_status() -> dict[str, object]:
        """Return the current state of the educational prototype."""
        return {
            "project": "COVID Epidemiological Risk Prediction System",
            "status": "prediction layer connected",
            "implemented": [
                "repository structure",
                "relative path utilities",
                "dataset preparation",
                "model training",
                "prediction layer",
                "saved trained models",
                "SHAP explanations",
                "RAG retrieval",
                "LangGraph decision routing",
            ],
            "pending": [
                "chatbot-oriented LangGraph expansion",
                "tighter UI integration with the decision router",
            ],
            "agent": build_agent_summary(),
            "disclaimer": (
                "This system is an educational decision-support prototype. "
                "It does not provide medical advice, diagnosis, or treatment "
                "recommendations."
            ),
        }

    @mcp.tool()
    def death_risk_predictor(
        sex_male: str | int | bool,
        age: int | float,
        pneumonia: str | int | bool | None = None,
        pregnant: str | int | bool | None = None,
        diabetes: str | int | bool | None = None,
        copd: str | int | bool | None = None,
        asthma: str | int | bool | None = None,
        inmsupr: str | int | bool | None = None,
        hipertension: str | int | bool | None = None,
        other_disease: str | int | bool | None = None,
        cardiovascular: str | int | bool | None = None,
        obesity: str | int | bool | None = None,
        renal_chronic: str | int | bool | None = None,
        tobacco: str | int | bool | None = None,
    ) -> dict[str, object]:
        """Predict COVID-related death risk from patient assessment data."""
        return predict_death_risk(
            sex_male=sex_male,
            age=age,
            pneumonia=pneumonia,
            pregnant=pregnant,
            diabetes=diabetes,
            copd=copd,
            asthma=asthma,
            inmsupr=inmsupr,
            hipertension=hipertension,
            other_disease=other_disease,
            cardiovascular=cardiovascular,
            obesity=obesity,
            renal_chronic=renal_chronic,
            tobacco=tobacco,
        )

    @mcp.tool()
    def hospitalization_risk_predictor(
        sex_male: str | int | bool,
        age: int | float,
        pneumonia: str | int | bool | None = None,
        pregnant: str | int | bool | None = None,
        diabetes: str | int | bool | None = None,
        copd: str | int | bool | None = None,
        asthma: str | int | bool | None = None,
        inmsupr: str | int | bool | None = None,
        hipertension: str | int | bool | None = None,
        other_disease: str | int | bool | None = None,
        cardiovascular: str | int | bool | None = None,
        obesity: str | int | bool | None = None,
        renal_chronic: str | int | bool | None = None,
        tobacco: str | int | bool | None = None,
    ) -> dict[str, object]:
        """Predict COVID-related hospitalization risk from patient assessment data."""
        return predict_hospitalization_risk(
            sex_male=sex_male,
            age=age,
            pneumonia=pneumonia,
            pregnant=pregnant,
            diabetes=diabetes,
            copd=copd,
            asthma=asthma,
            inmsupr=inmsupr,
            hipertension=hipertension,
            other_disease=other_disease,
            cardiovascular=cardiovascular,
            obesity=obesity,
            renal_chronic=renal_chronic,
            tobacco=tobacco,
        )

    @mcp.tool()
    def combined_covid_risk_predictor(
        sex_male: str | int | bool,
        age: int | float,
        pneumonia: str | int | bool | None = None,
        pregnant: str | int | bool | None = None,
        diabetes: str | int | bool | None = None,
        copd: str | int | bool | None = None,
        asthma: str | int | bool | None = None,
        inmsupr: str | int | bool | None = None,
        hipertension: str | int | bool | None = None,
        other_disease: str | int | bool | None = None,
        cardiovascular: str | int | bool | None = None,
        obesity: str | int | bool | None = None,
        renal_chronic: str | int | bool | None = None,
        tobacco: str | int | bool | None = None,
    ) -> dict[str, object]:
        """Return both death-risk and hospitalization-risk predictions in one call."""
        return predict_covid_risk(
            sex_male=sex_male,
            age=age,
            pneumonia=pneumonia,
            pregnant=pregnant,
            diabetes=diabetes,
            copd=copd,
            asthma=asthma,
            inmsupr=inmsupr,
            hipertension=hipertension,
            other_disease=other_disease,
            cardiovascular=cardiovascular,
            obesity=obesity,
            renal_chronic=renal_chronic,
            tobacco=tobacco,
        )

    @mcp.tool()
    def death_risk_explainer(
        sex_male: str | int | bool,
        age: int | float,
        pneumonia: str | int | bool | None = None,
        pregnant: str | int | bool | None = None,
        diabetes: str | int | bool | None = None,
        copd: str | int | bool | None = None,
        asthma: str | int | bool | None = None,
        inmsupr: str | int | bool | None = None,
        hipertension: str | int | bool | None = None,
        other_disease: str | int | bool | None = None,
        cardiovascular: str | int | bool | None = None,
        obesity: str | int | bool | None = None,
        renal_chronic: str | int | bool | None = None,
        tobacco: str | int | bool | None = None,
    ) -> dict[str, object]:
        """Explain the COVID-related death-risk prediction using SHAP."""
        return explain_death_risk(
            sex_male=sex_male,
            age=age,
            pneumonia=pneumonia,
            pregnant=pregnant,
            diabetes=diabetes,
            copd=copd,
            asthma=asthma,
            inmsupr=inmsupr,
            hipertension=hipertension,
            other_disease=other_disease,
            cardiovascular=cardiovascular,
            obesity=obesity,
            renal_chronic=renal_chronic,
            tobacco=tobacco,
        )

    @mcp.tool()
    def hospitalization_risk_explainer(
        sex_male: str | int | bool,
        age: int | float,
        pneumonia: str | int | bool | None = None,
        pregnant: str | int | bool | None = None,
        diabetes: str | int | bool | None = None,
        copd: str | int | bool | None = None,
        asthma: str | int | bool | None = None,
        inmsupr: str | int | bool | None = None,
        hipertension: str | int | bool | None = None,
        other_disease: str | int | bool | None = None,
        cardiovascular: str | int | bool | None = None,
        obesity: str | int | bool | None = None,
        renal_chronic: str | int | bool | None = None,
        tobacco: str | int | bool | None = None,
    ) -> dict[str, object]:
        """Explain the COVID-related hospitalization-risk prediction using SHAP."""
        return explain_hospitalization_risk(
            sex_male=sex_male,
            age=age,
            pneumonia=pneumonia,
            pregnant=pregnant,
            diabetes=diabetes,
            copd=copd,
            asthma=asthma,
            inmsupr=inmsupr,
            hipertension=hipertension,
            other_disease=other_disease,
            cardiovascular=cardiovascular,
            obesity=obesity,
            renal_chronic=renal_chronic,
            tobacco=tobacco,
        )

    @mcp.tool()
    def combined_covid_risk_explainer(
        sex_male: str | int | bool,
        age: int | float,
        pneumonia: str | int | bool | None = None,
        pregnant: str | int | bool | None = None,
        diabetes: str | int | bool | None = None,
        copd: str | int | bool | None = None,
        asthma: str | int | bool | None = None,
        inmsupr: str | int | bool | None = None,
        hipertension: str | int | bool | None = None,
        other_disease: str | int | bool | None = None,
        cardiovascular: str | int | bool | None = None,
        obesity: str | int | bool | None = None,
        renal_chronic: str | int | bool | None = None,
        tobacco: str | int | bool | None = None,
    ) -> dict[str, object]:
        """Return both SHAP-based explanations in one call."""
        return explain_covid_risk(
            sex_male=sex_male,
            age=age,
            pneumonia=pneumonia,
            pregnant=pregnant,
            diabetes=diabetes,
            copd=copd,
            asthma=asthma,
            inmsupr=inmsupr,
            hipertension=hipertension,
            other_disease=other_disease,
            cardiovascular=cardiovascular,
            obesity=obesity,
            renal_chronic=renal_chronic,
            tobacco=tobacco,
        )

    @mcp.tool()
    def covid_decision_router(
        user_message: str,
        sex_male: str | int | bool | None = None,
        age: int | float | None = None,
        pneumonia: str | int | bool | None = None,
        pregnant: str | int | bool | None = None,
        diabetes: str | int | bool | None = None,
        copd: str | int | bool | None = None,
        asthma: str | int | bool | None = None,
        inmsupr: str | int | bool | None = None,
        hipertension: str | int | bool | None = None,
        other_disease: str | int | bool | None = None,
        cardiovascular: str | int | bool | None = None,
        obesity: str | int | bool | None = None,
        renal_chronic: str | int | bool | None = None,
        tobacco: str | int | bool | None = None,
        top_k: int = 4,
        use_generation: bool = True,
    ) -> dict[str, object]:
        """Route a user request to prediction, explanation, retrieval, or full RAG."""
        patient_features = None
        if sex_male is not None and age is not None:
            patient_features = {
                "sex_male": sex_male,
                "age": age,
                "pneumonia": pneumonia,
                "pregnant": pregnant,
                "diabetes": diabetes,
                "copd": copd,
                "asthma": asthma,
                "inmsupr": inmsupr,
                "hipertension": hipertension,
                "other_disease": other_disease,
                "cardiovascular": cardiovascular,
                "obesity": obesity,
                "renal_chronic": renal_chronic,
                "tobacco": tobacco,
            }

        return run_covid_agent(
            user_message=user_message,
            patient_features=patient_features,
            top_k=top_k,
            use_generation=use_generation,
        )

    mcp.run(transport)


if __name__ == "__main__":
    main()
