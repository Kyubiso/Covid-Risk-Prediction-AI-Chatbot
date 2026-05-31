# Codex Project Prompt — COVID Epidemiological Risk Prediction System

## 1. Project Context

We are building a university project for the **Advanced AI Models** course.

The official project description is located in the `docs/` folder. Always treat the document in `docs/` as the main source of project requirements.

The project should be developed in an **educational style**. The goal is not only to finish the project, but also to understand the technologies, architecture, and data flow.

---

## 2. Project Topic

**COVID Epidemiological Risk Prediction System**

The system should estimate epidemiological risk related to COVID.

Main prediction targets:

1. Risk of death
2. Risk of hospitalization
3. Risk of long-term health damage, only if the dataset supports it reliably

If the dataset does not contain enough information for long-term health damage, do **not** mock this target. Explain honestly why it cannot be implemented and focus on death and hospitalization risk.

---

## 3. Medical Safety Rule

The system must **not** provide medical diagnosis or treatment recommendations.

The system should only:

1. Estimate statistical risk based on historical data
2. Show model output and probability
3. Explain which input features influenced the prediction using SHAP
4. Support the explanation with retrieved medical context from reliable documents
5. Clearly state that it is an educational decision-support prototype and not medical advice

Use wording like:

- estimated risk
- risk score
- model prediction
- features contributing to the prediction
- educational prototype
- decision-support
- not medical advice

Avoid wording like:

- diagnosis
- patient will die
- patient must be hospitalized
- treatment recommendation
- medical decision

Recommended disclaimer:

> This system is an educational decision-support prototype. It does not provide medical advice, diagnosis, or treatment recommendations.

---

## 4. Main Goal

Build a modular multimodal Agentic AI system that:

1. Uses structured CSV patient data
2. Trains XGBoost models
3. Explains model predictions using SHAP
4. Exposes prediction and explanation as MCP tools
5. Serves the tools through a FastMCP server
6. Uses RAG over medical documents such as WHO and CDC PDFs
7. Uses a LangGraph ReAct agent for reasoning and tool selection
8. Uses Ollama for local LLM inference
9. Provides a Streamlit chatbot interface
10. Can be run locally and on UCloud

---

## 5. Educational Working Style

Always explain actions like to a student.

Before writing or changing code:

1. Explain what will be changed
2. Explain why it is needed
3. Explain where this part belongs in the full architecture
4. Explain important alternatives if they exist

After writing or changing code:

1. Explain how the code works
2. Explain how data flows through it
3. Explain how to run it
4. Explain how to test it
5. Explain common errors that may appear

Avoid overly difficult language.

Avoid unnecessary abbreviations.

If a technical term is important, explain it shortly before using it heavily.

---

## 6. Code Style

Readability is more important than short code.

When choosing between short code and readable code, always choose readable code.

Prefer:

- clear function names
- clear variable names
- small functions
- simple control flow
- comments for non-obvious logic
- explicit steps instead of clever shortcuts

Avoid:

- overly compressed code
- unnecessary one-liners
- hidden side effects
- hardcoded absolute paths
- unexplained magic numbers
- large functions that do many things at once

---

## 7. Required Technologies

Use the technologies required by the project description in the `docs/` folder.

The planned stack is:

- Python
- Pandas
- NumPy
- scikit-learn
- XGBoost
- SHAP
- FastMCP
- MCP tools
- LangGraph
- Ollama
- Streamlit
- RAG
- vector store for document retrieval

---

## 8. Machine Learning Part

Main model type:

- `XGBoostClassifier`

Main dataset:

- COVID-19 Mexico Dataset from Kaggle

The model should be trained on structured CSV data.

Planned targets:

1. Death risk
2. Hospitalization risk
3. Long-term health damage risk only if the dataset supports it

Do not invent fake target columns.

Do not mock medical outcomes.

If a target is not available, explain this clearly and document the limitation.

Recommended approach:

- train one separate model for death risk
- train one separate model for hospitalization risk

Reason:

- separate models are easier to understand
- separate SHAP explanations are easier to interpret
- separate MCP tools are easier to expose
- the project becomes easier to debug

---

## 9. Model Evaluation

For each model, report appropriate classification metrics.

At minimum:

- accuracy
- precision
- recall
- F1-score
- confusion matrix

If the dataset is imbalanced, explain why accuracy alone is not enough.

For medical-risk tasks, pay special attention to:

- recall
- F1-score
- false negatives
- confusion matrix

Explain metrics in simple terms when presenting them.

---

## 10. Explainable AI

Explainability is required.

Use SHAP to explain model predictions.

The system should return:

1. Prediction class
2. Prediction probability
3. SHAP feature contributions
4. Human-readable explanation

The explanation should be understandable to a non-expert user.

Example:

Instead of only returning:

```text
AGE: 0.42
```

also explain:

```text
Age increased the predicted risk because older patients are generally more vulnerable to severe COVID outcomes in the historical dataset.
```

Do not overclaim. SHAP explains model behavior, not medical truth.

---

## 11. MCP and FastMCP

Prediction and explanation must be exposed as MCP tools.

At minimum, create tools for:

1. Predicting death risk
2. Explaining death risk prediction
3. Predicting hospitalization risk
4. Explaining hospitalization risk prediction

If we later add another target, such as long-term health damage, add separate prediction and explanation tools for it.

Use FastMCP to serve these tools.

The MCP layer should make the ML model callable by the agent.

---

## 12. RAG Part

RAG means Retrieval-Augmented Generation.

In this project, RAG should retrieve medical knowledge from documents.

Planned documents:

- WHO COVID documents
- CDC COVID risk factor documents
- medical or epidemiological papers
- other reliable sources if needed

The RAG module should work over documents stored in:

```text
knowledge_base/
```

This folder contains raw source documents used for retrieval, for example:

- PDF files
- text files
- downloaded medical guidelines

The RAG system should:

1. Load documents
2. Split documents into chunks
3. Create embeddings
4. Store them in a vector store
5. Retrieve relevant chunks for user questions
6. Provide retrieved context to the LangGraph agent

Minimum multimodality:

1. CSV structured data for ML
2. PDF or text documents for RAG

Do not add image or audio processing unless there is extra time.

---

## 13. Ollama

Use Ollama for local LLM inference.

Reason:

- it is aligned with the project description
- it allows local models
- it avoids dependence on external paid APIs
- it helps us learn local LLM workflows

Preferred models:

- Qwen
- Llama

The model name should be configurable, not hardcoded everywhere.

Use configuration through `.env` or a simple config file.

---

## 14. LangGraph Agent

Build a LangGraph ReAct-style agent.

The agent should be able to decide when to use:

1. Prediction tools
2. Explanation tools
3. RAG retriever tool

Example user flow:

User asks:

```text
Patient is 72 years old, has obesity and hypertension. What is the COVID risk?
```

Agent should:

1. Parse the user request
2. Call the correct prediction tool
3. Call the explanation tool
4. Retrieve medical context from RAG
5. Combine model output, SHAP explanation, and retrieved knowledge
6. Produce a clear final answer

The agent should not pretend to be a doctor.

The final answer should include a medical disclaimer.

---

## 15. Streamlit App

Build a Streamlit chatbot interface.

The interface should allow the user to:

1. Ask questions in natural language
2. Enter patient features
3. Trigger prediction
4. See model probability
5. See SHAP-based explanation
6. See retrieved medical context
7. See a clear final answer

If possible, include an expandable debug/details section showing:

- selected tool
- tool arguments
- raw tool result
- retrieved documents
- model output
- SHAP values

This helps with transparency and learning.

---

## 16. UCloud Compatibility

The project must be runnable on UCloud.

Requirements:

1. Use `requirements.txt`
2. Use relative paths
3. Do not hardcode local machine paths
4. Keep large datasets out of Git
5. Keep trained models out of Git
6. Provide clear run instructions
7. Make training executable from command line
8. Make server executable from command line
9. Make Streamlit app executable from command line

The project should work both locally and on UCloud.

---

## 17. Repository Structure

Use this structure:

```text
project/
├── src/
│   ├── tools/
│   │   ├── train_model.py
│   │   ├── predict.py
│   │   └── explain.py
│   │
│   ├── rag/
│   │   ├── build_index.py
│   │   └── retriever.py
│   │
│   ├── app/
│   │   └── streamlit_app.py
│   │
│   ├── agents/
│   │   └── covid_agent.py
│   │
│   └── utils/
│       └── paths.py
│
├── docs/
│   ├── phase_logs/
│   ├── lesson_notes/
│   └── project_description.pdf
│
├── data/
│   └── .gitkeep
│
├── knowledge_base/
│   └── .gitkeep
│
├── trained_models/
│   └── .gitkeep
│
├── vector_store/
│   └── .gitkeep
│
├── server.py
├── requirements.txt
├── README.md
├── .env.example
└── .gitignore
```

---

## 18. Meaning of Important Folders

### `data/`

This folder stores raw and processed CSV datasets.

Examples:

- downloaded Kaggle CSV
- cleaned CSV
- train/test split files

This folder should not be committed to GitHub, except for `.gitkeep`.

---

### `knowledge_base/`

This folder stores documents used by RAG.

Examples:

- WHO PDFs
- CDC PDFs
- medical papers
- text documents

These documents are used for retrieval, not for direct ML model training.

This folder should not be committed to GitHub, except for `.gitkeep`, unless the files are small and legally safe to include.

---

### `trained_models/`

This folder stores trained model artifacts.

Examples:

- XGBoost model files
- encoders
- scalers
- feature list
- model metadata

This folder should not be committed to GitHub, except for `.gitkeep`.

---

### `vector_store/`

This folder stores the vector database created from RAG documents.

This folder should not be committed to GitHub, except for `.gitkeep`.

---

### `docs/phase_logs/`

This folder stores phase logs.

Phase logs are notes for resuming work after context loss.

They should be ignored by Git.

---

### `docs/lesson_notes/`

This folder stores educational notes.

Lesson notes explain methods, technologies, and concepts used in the project.

They should be ignored by Git.

---

## 19. Phase Logs

When the user asks to save a phase, create a Markdown file in:

```text
docs/phase_logs/
```

The file should include:

1. Date or phase number
2. Current project status
3. What was completed
4. What files were changed
5. Important decisions
6. Current problems
7. Next steps
8. Commands that were used
9. Notes for resuming work after context reset

Filename example:

```text
docs/phase_logs/phase_01_project_setup.md
```

These files are for the user and the agent, not for GitHub.

---

## 20. Lesson Notes

When the user asks to save a lesson, create a Markdown file in:

```text
docs/lesson_notes/
```

Lesson notes should explain concepts clearly.

Possible lesson topics:

1. XGBoost
2. SHAP
3. FastMCP
4. MCP tools
5. RAG
6. embeddings
7. vector stores
8. LangGraph
9. ReAct agents
10. Ollama
11. Streamlit
12. preprocessing medical CSV data
13. model evaluation metrics

Each lesson note should include:

1. What the concept is
2. Why we use it in this project
3. How it works in simple terms
4. A small example
5. Common mistakes
6. How it connects to the full project

Filename example:

```text
docs/lesson_notes/lesson_01_xgboost.md
```

These files are for learning and should be ignored by Git.

---

## 21. GitHub and `.gitignore`

We will create a GitHub repository.

The repository should include source code, README, requirements, and lightweight configuration files.

Do not commit:

- raw datasets
- processed datasets
- trained models
- vector stores
- `.env`
- cache folders
- temporary files
- logs
- phase logs
- lesson notes
- notebook checkpoints

Suggested `.gitignore` entries:

```gitignore
# Data
data/*
!data/.gitkeep

# RAG source documents
knowledge_base/*
!knowledge_base/.gitkeep

# Trained ML models
trained_models/*
!trained_models/.gitkeep

# Vector databases
vector_store/*
!vector_store/.gitkeep

# Agent and learning notes
docs/phase_logs/*
!docs/phase_logs/.gitkeep

docs/lesson_notes/*
!docs/lesson_notes/.gitkeep

# Environment variables
.env

# Python cache
__pycache__/
*.pyc

# Jupyter
.ipynb_checkpoints/

# Logs
*.log
```

---

## 22. Development Phases

Work iteratively.

Recommended order:

1. Project setup
2. Dataset download instructions
3. Dataset exploration
4. Data cleaning and preprocessing
5. XGBoost training for death risk
6. XGBoost training for hospitalization risk
7. Model evaluation
8. SHAP explanations
9. MCP prediction and explanation tools
10. FastMCP server
11. RAG document ingestion
12. Retriever
13. LangGraph agent
14. Streamlit UI
15. UCloud run instructions
16. README
17. Final report support

Do not jump to advanced agent logic before the model and MCP tools work.

---

## 23. Documentation

README should include:

1. Project description
2. Architecture overview
3. Folder structure
4. Setup instructions
5. Dataset instructions
6. Training instructions
7. MCP server instructions
8. RAG index instructions
9. Streamlit app instructions
10. UCloud instructions
11. Known limitations

---

## 24. Important Behavior Rules

Do not silently make large architectural changes.

If a major decision is needed, explain the options first.

If something is uncertain, ask the user.

If something is not possible with the dataset, say so clearly.

Do not mock data unless the user explicitly asks for a temporary placeholder.

Do not invent results.

Do not invent dataset columns.

Do not invent medical claims.

Always prefer honest limitations over fake completeness.

---

## 25. Main Principle

Build the project in a way that helps the user learn.

Every implementation step should make the system better and make the user understand the technology more clearly.
