# 🏗️ AI Assistant for Indian Standard (IS) Structural Codes
### Automating Regulatory Research & Cross-Verification
**A prototype by N Gopala Krishna, S Chinmay Naren, and Shiva Sai Charan**

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-orange)
![Gemini](https://img.shields.io/badge/LLM-Gemini_2.5_Flash_%7C_Pro-brightgreen)
![Qdrant](https://img.shields.io/badge/VectorDB-Qdrant_FastEmbed-red)

**StructRAG** is a limit-state-aware Agentic Retrieval-Augmented Generation (RAG) prototype designed specifically for Reinforced Concrete (RCC) Structural Engineering. Currently focused on *IS 456 : 2000* and *SP 16 : 1980*, this architecture paves the way for a massive integration across IS 1893, IS 13920, and local municipal laws.

---

## 🛑 The Core Problem in Structural Engineering

### 1. The Software Gap
Tools like **ETABS** and **STAAD.Pro** are exceptional at mathematical finite element computation, but they operate as mathematical **"black boxes"**. They calculate forces but cannot autonomously interpret or explain statutory safety regulations.

### 2. The Manual Verification Nightmare
Because software can sometimes produce results that deviate from specific codal provisions, structural engineers must manually cross-verify the software's outputs against the IS codes to ensure legal safety. Existing software does not show you the specific clauses or cross-check between multiple IS codes to explain **why** an output was generated (e.g., verifying if an ETABS output strictly follows the ductile detailing of IS 13920 or violates a sub-clause in IS 456).

### 3. The Cross-Referencing Chaos
To design a single earthquake-resistant building, an engineer must constantly cross-reference **IS 456** (General Concrete), **IS 1893** (Seismic Loads), and **IS 13920** (Ductile Detailing). Finding the exact rule for a specific edge-case takes hours of reading. Furthermore, structural software knows absolutely nothing about local laws, leaving engineers to sift through hundreds of pages of evolving legal codes (like the Karnataka Municipal Corporations Model Building laws)—a heavily labor-intensive process prone to human error.

### 4. The 25% Time Drain
As a result of these inefficiencies and errors, industry studies reveal that technical professionals spend up **to 25% of their total workweek** (roughly two hours a day) simply searching for documents, tracking down code clauses, and verifying compliance.

---

## ❌ Why Standard AI Fails to Solve This

Standard ChatGPT or basic PDF RAG chatbots fail catastrophically when applied to civil engineering limit state design for three reasons:

*   **Data Destruction:** Standard AI PDF extractors flatten documents, completely destroying the complex spatial layouts of engineering tables, design charts, and $\LaTeX$ mathematical formulas found in IS codes.
*   **Context Blindness:** Standard AI systems read documents linearly and cannot autonomously follow a trail of cross-references (e.g., if IS 456 says *"refer to IS 13920"*, a basic AI stops there or guesses).
*   **The Liability Risk:** Standard LLMs hallucinate plausible but structurally unsound mathematical advice. This is entirely unacceptable when verifying strict life-safety compliance.

---

## ✅ The StructRAG Solution

This prototype solves standard AI failures by deploying a multi-agent **LangGraph** network driven by physical limit-state axioms:

1.  **MinerU ETL Pipeline:** Prevents **Data Destruction** by executing custom Python filters that clean ghost HTML tables, intercept mangled OCR decimals out of SP-16 charts, and forcefully map charts to their captions before vectorizing into **Qdrant**.
2.  **Autonomous Query Routing:** Prevents **Context Blindness** by using an LLM Router agent to dynamically expand a user's question into multiple parallel semantic searches, ensuring the engine pulls cross-references simultaneously.
3.  **Deterministic Math Execution (Zero Hallucination):** Eliminates **Liability Risk** by forbidding the AI from doing token-math. Instead, a `Code Writer` agent extracts structural variables and executes an isolated Python REPL script to calculate exact $M_u$, $T$, and $C$ equilibrium physics limit states.

---

## 🧠 Agentic Graph Architecture

Operating as a 5-node autonomous compiler network:
1.  🧭 **Router Node**: Expands the user query into 3+ highly specific vectors.
2.  📝 **Decomposer Node**: Isolates known/unknown variables and enforces IS 456 structural axioms mathematically (e.g., deducting $0.446 \cdot f_{ck}$ from compression steel forces).
3.  💻 **Code Writer Node**: Generates and executes the structural problem into Python code.
4.  🕵️ **Checker Node**: Audits the executed calculations against IS 456 clauses for cross-verification.
5.  🎀 **Formatter Node**: Converts outputs into textbook-style $\LaTeX$ markdown for frontend UI.

---

## 📂 Project Structure

```text
├── data/                                 # 📦 All structural datasets
│   ├── raw/                              # Original SP-16 and IS 456 PDFs and JSON
│   ├── processed/                        # Parquet files containing semantic chunks
│   └── qdrant_db/                        # Local Vector Database
│
├── src/                                  # 🧠 Core Codebase
│   ├── etl/                              # Data Cleanup & Transformation
│   │   ├── miner_etl_pipeline.py         # Main script converting markdown to Parquet
│   │   ├── clean_html_tables.py          # Ghost row stripper
│   │   ├── fix_ocr_decimals.py           # Table format OCR corrector
│   │   └── inject_image_captions.py      # Semantic chunk caption injector
│   │
│   ├── agents/                           # LangGraph AI Architectures
│   │   ├── router.py
│   │   ├── decomposer.py
│   │   ├── code_writer.py
│   │   ├── checker.py
│   │   └── formatter.py
│   │
│   ├── database/
│   │   └── build_db.py                   # Ingests Parquet into local Qdrant
│   │
│   └── main_rag.py                       # 🚀 Entry Node: Graph Execution
│
└── notebooks/                            # Jupyter experimental sandboxes
```

---

## 🚀 Installation & Usage

### 1. Prerequisites
You need Python 3.11+ and a Google Gemini API Key.
```bash
git clone https://github.com/YourUsername/StructRAG.git
cd StructRAG
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Setup API Keys
Create a `.env` file at the root of the project with your Gemini API key:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 3. Running the RAG Pipeline
To run a limit-state evaluation against the graph:
```bash
python src/main_rag.py
```
