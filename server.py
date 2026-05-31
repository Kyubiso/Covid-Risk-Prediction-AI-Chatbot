from __future__ import annotations

import os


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
            "status": "initial skeleton",
            "implemented": [
                "repository structure",
                "relative path utilities",
                "startup entry points",
            ],
            "pending": [
                "dataset preparation",
                "model training",
                "SHAP explanations",
                "RAG pipeline",
                "LangGraph agent",
            ],
            "disclaimer": (
                "This system is an educational decision-support prototype. "
                "It does not provide medical advice, diagnosis, or treatment "
                "recommendations."
            ),
        }

    mcp.run(transport)


if __name__ == "__main__":
    main()
