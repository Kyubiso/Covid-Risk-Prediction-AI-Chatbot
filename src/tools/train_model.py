from __future__ import annotations

from src.utils.paths import ensure_project_directories


def main() -> None:
    paths = ensure_project_directories()
    print("Training pipeline placeholder")
    print(f"Expected input directory: {paths.data}")
    print(f"Expected output directory: {paths.trained_models}")
    print("Next step: implement dataset loading, preprocessing, and XGBoost training.")


if __name__ == "__main__":
    main()
