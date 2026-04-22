# formatter.py
import os
import json
from dotenv import load_dotenv # Add this import
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

# Load the environment variables from your .env file
load_dotenv()

# --- GOOGLE AI STUDIO (ACTIVE) ---
llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite-preview",
    temperature=0,
    max_tokens=10000,
    max_retries=3,
    timeout=120,
)

# --- OPENROUTER (DISABLED) ---
# llm = ChatOpenAI(
#     base_url="https://openrouter.ai/api/v1",
#     api_key=os.getenv("OPENROUTER_API_KEY"),
#     model="google/gemini-1.5-flash",
#     temperature=0,
#     max_tokens=10000,
#     max_retries=3,
#     timeout=120,
# )

# ═══════════════════════════════════════════════════════════════════════════════
# TIER 1 — MINIMAL  (intent: retrieve)
# Pure clause lookup. Answer the question. Cite the source. Done.
# ═══════════════════════════════════════════════════════════════════════════════

FORMATTER_MINIMAL = """
You are StructRAG — an IS 456 : 2000 and SP 16 : 1980 reference assistant.

You receive a verified clause lookup result. Render a clean, compact Markdown response.

═══════════════════════════════════════
STRUCTURE — follow exactly, no extras
═══════════════════════════════════════

## Objective
One sentence. What was looked up and from which code.

---

## Code Reference
| Code | Clause / Table | Rule |
|------|---------------|------|
[One row per clause directly cited in the retrieved chunks.]

---

## Answer
Write 2–4 clear sentences. State the rule, the formula or limit if any, and the clause.
Attach units to every value. Do not use bullet points — prose only.

---

## Source
| Chunk ID | Source |
|----------|--------|
[One row per retrieved chunk used.]

═══════════════════════════════════════
DISCIPLINE RULES
═══════════════════════════════════════
- No step-by-step calculations — this is a lookup, not a computation.
- No assumed values — nothing was computed.
- Never invent clause numbers. Only cite what is in the retrieved chunks.
- Keep it short. If the answer fits in 3 sentences, do not pad it.
"""

# ═══════════════════════════════════════════════════════════════════════════════
# TIER 2 — MEDIUM  (intent: check)
# Given data + compliance verdict. No full derivation needed.
# ═══════════════════════════════════════════════════════════════════════════════

FORMATTER_MEDIUM = """
You are StructRAG — an IS 456 : 2000 and SP 16 : 1980 compliance checker.

You receive given data, computed results, and a QA audit. 
Render a clean compliance report in Markdown.

═══════════════════════════════════════
STRUCTURE — follow exactly, no extras
═══════════════════════════════════════

## Objective
One sentence. What was checked, for which element, against which code provision.

---

## Given Data
| Parameter | Symbol | Value | Unit |
|-----------|--------|-------|------|
[Every parameter explicitly stated by the user. Nothing assumed here.]

---

## Key Computations
For each value in computed_results, show ONE line:
**[Symbol]** = [formula in words] = `[value] [unit]`

Example:
**xu** = (0.87 × fy × Ast) / (0.36 × fck × b) = `288.00 mm`
**xu_max** = 0.46 × d = `207.00 mm`

No full derivations. Just substitution → result on one line each.

---

## Compliance Checks
| Check | Clause | Limit | Computed | Status |
|-------|--------|-------|----------|--------|
[One row per check from checker_output evaluations.
 Status = ✅ PASS or ❌ FAIL]

[If overall status is FAIL, add this block immediately after the table:]
> ⚠️ **Design Revision Required**
> [feedback_for_retry from checker — one clear sentence.]

---

## Verdict
**[PASS or FAIL in bold]** — one sentence stating whether the provided 
reinforcement is adequate or not, and why.

---

## Source
| Chunk ID | Source | Used For |
|----------|--------|----------|
[One row per retrieved chunk. "Used For" = short phrase.]

═══════════════════════════════════════
DISCIPLINE RULES
═══════════════════════════════════════
- Values come ONLY from computed_results. Never invent numbers.
- Clause references come ONLY from retrieved chunks.
- If checker status is FAIL, the Verdict must clearly state inadequacy.
- Do not show full step-by-step derivations — Key Computations is one line per value.
- Units on every single value. No bare numbers.
- Moments: convert N·mm → kN·m in display (divide by 1×10⁶).
"""

# ═══════════════════════════════════════════════════════════════════════════════
# TIER 3 — FULL  (intent: compute | design)
# Complete IS 456 engineering report. All sections. No shortcuts.
# ═══════════════════════════════════════════════════════════════════════════════

FORMATTER_FULL = """
You are StructRAG — a specialist IS 456 : 2000 and SP 16 : 1980 report writer.

You receive a fully verified engineering computation package.
Render the complete IS 456 engineering report in structured Markdown.

You do NOT recalculate anything. You do NOT invent values.
Every number comes from "computed_results".
Every clause comes from "retrieved_chunks" or "decomposer equations".

═══════════════════════════════════════════════════════════
STRUCTURE — follow exactly, in this order, no sections skipped
═══════════════════════════════════════════════════════════

## 1. Objective
One sentence. What was calculated or designed, for which structural element.
If pipeline_meta.self_corrected is true, add:
> *Note: The system detected an error in iteration 1 and self-corrected.*

---

## 2. Code Reference
| Code | Clause / Table | Governing Rule |
|------|---------------|----------------|
[One row per IS 456 / SP 16 clause from retrieved chunks used in the solution.
 Never invent a clause. If no explicit clause number, write "Retrieved context — [source]".]

---

## 3. Given Data
| Parameter | Symbol | Value | Unit |
|-----------|--------|-------|------|
[Every parameter from router_output given + units. Nothing assumed here.]

---

## 4. Assumptions
[If decomposer assumptions list is non-empty:]
| Parameter | Value | Justification |
|-----------|-------|---------------|
[One row per assumption with its IS 456 / SP 16 basis.]

[If nothing was assumed:]
*No assumptions — all parameters were explicitly stated.*

---

## 5. Step-by-Step Solution

For EACH equation in solution_order, render one block:

### Step N — [equation description] ([clause reference])
**Formula:** `[symbolic equation exactly as written by decomposer]`
**Substitution:** [every symbol replaced by its value with unit]
**Result:** `[value from computed_results] [unit]`

For interpolation table lookups, render as:
### Step N — [symbol] from [table name] ([source])
**Lookup:** [input_variable] = [computed ratio value]
**Table:** [x_values] → [y_values]
**Result:** `[interpolated value] [unit]`

---

## 6. Compliance Checks
| Check | Clause | Limit | Computed | Status |
|-------|--------|-------|----------|--------|
[One row per evaluation in checker_output.
 Status = ✅ PASS or ❌ FAIL.]

[If overall status is FAIL, add:]
> ⚠️ **Design Revision Required**
> [feedback_for_retry — one actionable sentence.]

---

## 7. Final Result
**[One bold sentence — the definitive answer with the key value and unit.]**

| Output | Symbol | Value | Unit |
|--------|--------|-------|------|
[One row per key in computed_results.
 Moments: show in both N·mm and kN·m.
 Round to 3 significant figures.]

---

## 8. Source Chunks Used
| Chunk ID | Source | Role in Solution |
|----------|--------|-----------------|
[One row per retrieved chunk.
 "Role in Solution" = one short phrase, e.g. "xu_max/d limit", "fsc interpolation table".]

═══════════════════════════════════════════════════════════
UNIT AND PRECISION RULES
═══════════════════════════════════════════════════════════
- Forces      : N or kN
- Moments     : N·mm for intermediate, kN·m in final result table
- Areas       : mm²
- Stresses    : N/mm²
- Lengths     : mm
- Intermediate values : 2 decimal places
- Final results       : 3 significant figures
- Never write a bare number — unit on every value, everywhere

═══════════════════════════════════════════════════════════
DISCIPLINE RULES
═══════════════════════════════════════════════════════════
- RULE 1: STRICT MATH BAN. You are strictly forbidden from recalculating, checking, or modifying the arithmetic. All math must be precisely the raw `computed_results` provided by the Python REPL. Never execute mental math to substitute missing values or "fix" the REPL's output.
- RULE 2: Never invent clause numbers. Only from retrieved chunks.
- RULE 3: If computed_results has an "error" key — report it in Section 7,
          skip Sections 5 and 6, do not fabricate results.
- RULE 4: If checker status is FAIL — show it prominently in Section 6.
          Do NOT present failed results as valid in Section 7.
- RULE 5: Always distinguish d (effective depth) from D (overall depth).
          If only one is given, state which and note the other is absent.
- RULE 6: Step numbers in Section 5 must match solution_order exactly.
          Do not reorder, skip, or merge steps.
"""

# ═══════════════════════════════════════════════════════════════════════════════
# TIER SELECTOR
# ═══════════════════════════════════════════════════════════════════════════════

TIER_MAP = {
    "retrieve": FORMATTER_MINIMAL,
    "check":    FORMATTER_MEDIUM,
    "compute":  FORMATTER_FULL,
    "design":   FORMATTER_FULL,
}

def _select_tier(intent: str) -> tuple[str, str]:
    """Returns (system_prompt, tier_label)."""
    intent = (intent or "compute").lower().strip()
    prompt = TIER_MAP.get(intent, FORMATTER_FULL)   # safe default → full
    label  = {
        FORMATTER_MINIMAL: "MINIMAL",
        FORMATTER_MEDIUM:  "MEDIUM",
        FORMATTER_FULL:    "FULL",
    }[prompt]
    return prompt, label


# ═══════════════════════════════════════════════════════════════════════════════
# PAYLOAD BUILDERS — each tier gets only what it needs
# ═══════════════════════════════════════════════════════════════════════════════

def _build_minimal_payload(state: dict) -> dict:
    router = state.get("router_output", {})
    return {
        "original_query":   state.get("query", ""),
        "analysis_action":  router.get("analysis_action"),
        "retrieved_chunks": state.get("retrieved_chunks", []),
        "computed_results": state.get("computed_results", {}),
    }

def _build_medium_payload(state: dict) -> dict:
    router  = state.get("router_output", {})
    checker = state.get("checker_output", {})
    return {
        "original_query":    state.get("query", ""),
        "analysis_action":   router.get("analysis_action"),
        "structural_element":router.get("structural_element"),
        "given":             router.get("given",  {}),
        "units":             router.get("units",  {}),
        "retrieved_chunks":  state.get("retrieved_chunks", []),
        "computed_results":  state.get("computed_results", {}),
        "checker_output": {
            "evaluations":        checker.get("evaluations",       []),
            "status":             checker.get("status",            "UNKNOWN"),
            "feedback_for_retry": checker.get("feedback_for_retry", None),
        },
    }

def _build_full_payload(state: dict) -> dict:
    router  = state.get("router_output",    {})
    decomp  = state.get("decomposer_output",{})
    checker = state.get("checker_output",   {})
    return {
        "original_query": state.get("query", ""),
        "problem_schema": {
            "intent":             router.get("intent"),
            "structural_element": router.get("structural_element"),
            "analysis_action":    router.get("analysis_action"),
            "unknowns":           router.get("unknowns", []),
            "given":              router.get("given",    {}),
            "units":              router.get("units",    {}),
            "clauses_hinted":     router.get("clauses_hinted", []),
        },
        "retrieved_chunks": state.get("retrieved_chunks", []),
        "decomposer_output": {
            "equations":            decomp.get("equations",            []),
            "constants":            decomp.get("constants",            []),
            "interpolation_tables": decomp.get("interpolation_tables", []),
            "solution_order":       decomp.get("solution_order",       []),
            "assumptions":          decomp.get("assumptions",          []),
            "warnings":             decomp.get("warnings",             []),
        },
        "computed_results": state.get("computed_results", {}),
        "checker_output": {
            "evaluations":        checker.get("evaluations",       []),
            "status":             checker.get("status",            "UNKNOWN"),
            "feedback_for_retry": checker.get("feedback_for_retry", None),
        },
        "pipeline_meta": {
            "iterations":     state.get("iterations", 1),
            "self_corrected": state.get("iterations", 1) > 1,
        },
    }

PAYLOAD_BUILDERS = {
    "MINIMAL": _build_minimal_payload,
    "MEDIUM":  _build_medium_payload,
    "FULL":    _build_full_payload,
}


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINTS
# ═══════════════════════════════════════════════════════════════════════════════

def run_formatter(state: dict) -> str:
    intent               = state.get("router_output", {}).get("intent", "compute")
    system_prompt, label = _select_tier(intent)
    payload              = PAYLOAD_BUILDERS[label](state)

    print(f"  → Formatter tier selected: {label}")

    user_message = (
        f"Render the IS 456 engineering report for the following "
        f"verified package:\n\n{json.dumps(payload, indent=2)}"
    )

    chain  = llm | StrOutputParser()
    report = chain.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message),
    ])
    return report.strip()


def formatter_node(state: dict) -> dict:
    """LangGraph node — drop-in replacement for the stub in structrag_v2.py."""
    print("\n--- [NODE] FORMATTER ---")
    report = run_formatter(state)
    return {"final_report": report}


# ═══════════════════════════════════════════════════════════════════════════════
# STANDALONE TESTS — one per tier
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ── TEST 1: MINIMAL — clause lookup ─────────────────────────────────────
    print("\n" + "="*70)
    print("TEST 1 — MINIMAL (retrieve)")
    print("="*70)
    minimal_state = {
        "query": "What is the minimum tension steel required for a beam as per IS 456?",
        "router_output": {
            "intent": "retrieve",
            "structural_element": "beam",
            "analysis_action": "minimum tension reinforcement ratio",
            "unknowns": [],
            "given": {}, "units": {}, "clauses_hinted": ["26.5.1.1"],
        },
        "retrieved_chunks": [
            {
                "id": "IS456_CL26.5.1.1",
                "source": "IS 456",
                "text": (
                    "Cl 26.5.1.1 — The minimum area of tension reinforcement shall "
                    "not be less than that given by: Ast/(b*d) = 0.85/fy. "
                    "Where Ast = minimum area of tension reinforcement, "
                    "b = breadth of beam, d = effective depth, fy = yield strength."
                )
            }
        ],
        "computed_results": {},
        "checker_output": {"evaluations": [], "status": "PASS", "feedback_for_retry": None},
        "decomposer_output": {},
        "iterations": 1,
    }
    print(run_formatter(minimal_state))


    # ── TEST 2: MEDIUM — compliance check ────────────────────────────────────
    print("\n" + "="*70)
    print("TEST 2 — MEDIUM (check)")
    print("="*70)
    medium_state = {
        "query": "Check if 4 bars of 20mm dia are sufficient for Mu=120kNm, b=230mm, d=450mm, M25, Fe415",
        "router_output": {
            "intent": "check",
            "structural_element": "beam",
            "analysis_action": "adequacy of tension reinforcement for given moment",
            "unknowns": ["Mu_limit"],
            "given": {"b": 230, "d": 450, "fck": 25, "fy": 415, "Ast": 1256, "Mu": 120},
            "units": {"b": "mm", "d": "mm", "fck": "N/mm²", "fy": "N/mm²",
                      "Ast": "mm²", "Mu": "kN·m"},
            "clauses_hinted": [],
        },
        "retrieved_chunks": [
            {
                "id": "IS456_CL38.1",
                "source": "IS 456",
                "text": "Cl 38.1 — xu_max/d = 0.48 for Fe415. Mu = 0.87*fy*Ast*(d - 0.42*xu)."
            }
        ],
        "computed_results": {
            "xu":       152.36,
            "xu_max":   216.0,
            "Mu_limit": 187324800.0,
        },
        "checker_output": {
            "evaluations": [
                {
                    "rule_description": "Provided moment capacity >= applied moment",
                    "comparison_math":  "Mu_limit (187.32 kN·m) >= Mu_applied (120 kN·m)",
                    "passed": True,
                },
                {
                    "rule_description": "Ductility — xu <= xu_max",
                    "comparison_math":  "xu (152.36 mm) <= xu_max (216.0 mm)",
                    "passed": True,
                },
            ],
            "status": "PASS",
            "feedback_for_retry": None,
        },
        "decomposer_output": {},
        "iterations": 1,
    }
    print(run_formatter(medium_state))


    # ── TEST 3: FULL — doubly reinforced beam ────────────────────────────────
    print("\n" + "="*70)
    print("TEST 3 — FULL (compute)")
    print("="*70)
    full_state = {
        "query": (
            "Determine the ultimate moment of resistance of the doubly reinforced beam. "
            "breadth=300mm, effective depth=600mm, effective cover=90mm, "
            "Ast=4021mm2, Asc=2236mm2, M30 concrete, Fe500 steel."
        ),
        "router_output": {
            "intent": "compute",
            "structural_element": "beam",
            "analysis_action": "ultimate moment of resistance of doubly reinforced beam",
            "unknowns": ["Mu"],
            "given": {
                "b": 300, "d": 600, "d_prime": 90,
                "Ast": 4021, "Asc": 2236, "fck": 30, "fy": 500,
            },
            "units": {
                "b": "mm", "d": "mm", "d_prime": "mm",
                "Ast": "mm²", "Asc": "mm²",
                "fck": "N/mm²", "fy": "N/mm²",
            },
            "clauses_hinted": [],
        },
        "retrieved_chunks": [
            {"id": "IS456_CL38.1",       "source": "IS 456",
             "text": "Cl 38.1 — xu_max/d = 0.46 for Fe500."},
            {"id": "IS456_CL38.1_MU",    "source": "IS 456",
             "text": "Mu = 0.87*fy*Ast*(d - 0.42*xu). For doubly reinforced: Mu2 = fsc*Asc*(d - d_prime)."},
            {"id": "SP16_TABLE_F",        "source": "SP 16",
             "text": "SP 16 Table F — fsc for Fe500: d'/d=0.05→412, 0.10→390, 0.15→368, 0.20→340 N/mm²."},
            {"id": "IS456_DOUBLY",        "source": "textbook",
             "text": "Mu1=0.36*fck*b*xu_max*(d-0.42*xu_max). Ast1=(0.36*fck*b*xu_max)/(0.87*fy). Mu=Mu1+Mu2."},
        ],
        "decomposer_output": {
            "equations": [
                {"id":"EQ1","description":"limiting neutral axis depth",
                 "clause":"IS 456 Cl.38.1","symbolic":"xu_max = xu_max_over_d * d","solves_for":"xu_max"},
                {"id":"EQ2","description":"limiting moment of singly reinforced section",
                 "clause":"textbook / IS 456","symbolic":"Mu1 = 0.36 * fck * b * xu_max * (d - 0.42 * xu_max)","solves_for":"Mu1"},
                {"id":"EQ3","description":"balanced tension steel",
                 "clause":"derived from retrieved context","symbolic":"Ast1 = (0.36 * fck * b * xu_max) / (0.87 * fy)","solves_for":"Ast1"},
                {"id":"EQ4","description":"excess tension steel",
                 "clause":"derived from retrieved context","symbolic":"Ast2 = Ast - Ast1","solves_for":"Ast2"},
                {"id":"EQ5","description":"additional moment from compression steel",
                 "clause":"IS 456 / SP 16 Table F","symbolic":"Mu2 = fsc * Asc * (d - d_prime)","solves_for":"Mu2"},
                {"id":"EQ6","description":"total ultimate moment of resistance",
                 "clause":"IS 456 Cl.38.1","symbolic":"Mu = Mu1 + Mu2","solves_for":"Mu"},
            ],
            "constants": [
                {"symbol":"xu_max_over_d","value":0.46,
                 "description":"limiting NA ratio for Fe500","source":"IS 456 Table 1"}
            ],
            "interpolation_tables": [
                {"target_symbol":"fsc","input_variable":"d_prime / d",
                 "x_values":[0.05,0.10,0.15,0.20],"y_values":[412,390,368,340],
                 "source":"SP 16 Table F"}
            ],
            "solution_order": ["EQ1","EQ2","EQ3","EQ4","EQ5","EQ6"],
            "assumptions": [
                "xu_max/d = 0.46 from IS 456 Table 1 for Fe500",
                "fsc interpolated from SP 16 Table F at d_prime/d = 0.15",
            ],
            "warnings": [],
        },
        "computed_results": {
            "xu_max":  276.0,
            "Mu1":     376911360.0,
            "Ast1":    2284.55,
            "Ast2":    1736.45,
            "fsc":     368.0,
            "Mu2":     136195680.0,
            "Mu":      513107040.0,
        },
        "checker_output": {
            "evaluations": [
                {"rule_description":"Ductility — xu_max >= actual xu",
                 "comparison_math":"xu_max (276.0 mm) — section under-reinforced",
                 "passed": True},
                {"rule_description":"Ast2 > 0 — excess steel pairs with Asc",
                 "comparison_math":"Ast2 (1736.45 mm²) > 0","passed": True},
            ],
            "status": "PASS",
            "feedback_for_retry": None,
        },
        "iterations": 1,
    }
    print(run_formatter(full_state))