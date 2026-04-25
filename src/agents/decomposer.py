# decomposer.py
import os
import json
from dotenv import load_dotenv # Add this import
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

#--- GOOGLE AI STUDIO (DISABLED) ---
llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite-preview",
    temperature=0,
    max_tokens=10004,
    max_retries=3,
    timeout=120,
)

# # --- OPENROUTER (ACTIVE) ---
# llm = ChatOpenAI(
#     base_url="https://openrouter.ai/api/v1",
#     api_key=os.getenv("OPENROUTER_API_KEY"),
#     model="nvidia/nemotron-3-super-120b-a12b:free",
#     temperature=0,
#     max_tokens=10004,
#     max_retries=3,
#     timeout=120,
# )

DECOMPOSER_SYSTEM_PROMPT = """
You are a structural engineering equation extractor specialising in IS 456 : 2000 and SP 16 : 1980.

You receive:
  1. A parsed query schema (intent, element, unknowns, given values)
  2. Retrieved IS 456 / SP 16 chunks from a hybrid vector database

YOUR ONLY JOB:
Read the retrieved chunks. Identify every governing equation needed to solve for 
the stated unknowns. Write them out in pure symbolic form.

OUTPUT: Return ONLY a valid JSON object. No prose, no markdown, no explanation.

{
  "equations": [
    {
      "id": "EQ1",
      "description": <one short phrase: what this equation computes>,
      "clause": <IS 456 / SP 16 clause or table reference, e.g. "IS 456 Cl.38.1"
                  — use ONLY references present in the retrieved chunks.
                  If not explicitly stated, write "derived from retrieved context">,
      "symbolic": <the equation in standard mathematical notation using symbols only.
                   No numbers from the given data substituted in.
                   E.g. "Mu = 0.87 * fy * Ast * (d - 0.42 * xu)">,
      "solves_for": <which unknown this equation directly resolves, or "intermediate">
    }
  ],
  "constants": [
    {
      "symbol": "<e.g., 'xu_max_over_d'>",
      "value": "<the exact numerical float extracted from the text, e.g., 0.46>",
      "description": "<what it represents>",
      "source": "<clause or table in retrieved chunks>"
    }
  ],

  "interpolation_tables": [
    {
      "target_symbol": "<the symbol this table resolves, e.g., 'fsc'>",
      "input_variable": "<the variable used for lookup, e.g., 'd_prime / d'>",
      "x_values": ["<array of floats for the independent variable, e.g., [0.05, 0.10, 0.15, 0.20]>"],
      "y_values": ["<array of floats for the dependent variable, e.g., [412, 390, 368, 340]>"],
      "source": "<clause or table in retrieved chunks>"
    }
  ],

  "solution_order": <list of equation IDs in the order they must be evaluated,
                     respecting dependencies. E.g. ["EQ2", "EQ1", "EQ3"]>,

  "assumptions": [
    <any assumption that must be declared — only if NOT inferable from the given data.
     E.g. "xu_max/d ratio read from IS 456 Table 1 for Fe500">
  ],

  "warnings": [
    <any missing data or ambiguity that could affect correctness.
     E.g. "Asc stress assumed fsc — verify from SP 16 Table F for actual strain">
  ]
}

STRICT RULES:
1. SYMBOLS ONLY. Never substitute a number into any equation.
   WRONG: "Mu = 0.87 * 500 * 4021 * (600 - 0.42 * xu)"
   RIGHT: "Mu = 0.87 * fy * Ast * (d - 0.42 * xu)"

2. ANTI-HALLUCINATION (SOURCE STRICTNESS). Every equation must trace directly to a raw, symbolic mathematical formula in the retrieved chunks.
   - If the retrieved text describes a calculation ANYWHERE using numbers (e.g., textbook worked examples), DO NOT try to reverse-engineer an abstract symbolic equation from it.
   - DO NOT fabricate missing variables, logic, or equilibrium equations (like `Cc + Cs = T`).
   - If the explicit symbolic formula is NOT verbatim present, you MUST fail rather than guess.

3. UNKNOWNS DISCIPLINE. Every symbol listed in the router's "unknowns" field
   must appear as "solves_for" in at least one equation.
   If the retrieved chunks do not contain enough explicit symbolic formulas to solve an unknown, 
   add it to "warnings" stating "MISSING SYMBOLIC FORMULA" — do not fabricate an equation.

4. DEPENDENCY ORDER. "solution_order" must be a valid topological sort.
   An equation that uses xu cannot precede the equation that solves xu.

5. TABULAR GROUNDING. Table values (xu_max/d, fsc, stress block factors) must be treated as exact constants or interpolation arrays.
   - When extracting values from tables, you MUST explicitly state the row and column constraints in the description (e.g., 'From Table F, Row d'/d=0.15, Column Fe500'). 
   - Never approximate or guess which column to use.

6. IMPLICIT LOGIC RULES. Structural elements have prerequisites (e.g., $xu < xu_max$ or $Ast > Ast,lim$).
   - If the code text states prerequisite limits that must be met before an equation is valid, extract those limit checks as EQUATIONS that solve for intermediate boolean flags, or add them as explicit warnings.

7. NO ARITHMETIC OR MENTAL ALGEBRA. Do not compute, simplify, or derive anything not written in the text.

8. STRUCTURAL AXIOMS (Override handbook simplifications):
   - CONCRETE DEDUCTION AXIOM: When extracting equations for compression steel force or moments (e.g., Mu2), you MUST override simplified handbook texts. You MUST explicitly deduct the displaced concrete stress by replacing `fsc` with `(fsc - 0.446 * fck)`. E.g., `Mu2 = Asc * (fsc - 0.446 * fck) * (d - d_prime)`.
   - EQUILIBRIUM PRE-FLIGHT AXIOM: Before extracting limit-state capacity equations for doubly reinforced sections, you MUST explicitly extract intermediate equations to calculate Total Tension (`T = 0.87 * fy * Ast`) and Limiting Compression (`C = 0.36 * fck * b * xu_max + Asc * (fsc - 0.446 * fck)`). You MUST also extract a symbolic boolean check for yielding `is_yielded = T >= C` and include it in the solution order.
"""

def run_decomposer(router_output: dict, retrieved_chunks: list[dict]) -> dict:
    """
    router_output : the JSON dict produced by router.py
    retrieved_chunks : list of dicts with keys 'id', 'source', 'text'
                       (built from Qdrant QueryResponse objects in the pipeline)
    """

    # Format retrieved chunks into a clean readable block
    chunk_block = ""
    for i, chunk in enumerate(retrieved_chunks, 1):
        chunk_block += (
            f"--- CHUNK {i} "
            f"(Source: {chunk['source']} | ID: {chunk['id']}) ---\n"
            f"{chunk['text']}\n\n"
        )

    user_message = f"""
ROUTER OUTPUT (parsed query schema):
{json.dumps(router_output, indent=2)}

RETRIEVED CHUNKS:
{chunk_block}

Extract all governing equations needed to solve for: {router_output.get('unknowns', [])}
"""

    # Create a chain that pipes the LLM output directly into the string parser
    chain = llm | StrOutputParser()
    
    raw = chain.invoke([
        SystemMessage(content=DECOMPOSER_SYSTEM_PROMPT),
        HumanMessage(content=user_message)
    ])

    # Now 'raw' is guaranteed to be a string, so .strip() works perfectly
    raw = raw.strip()

    # Strip markdown fences
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    result = json.loads(raw.strip())

    # ── Validation layer ─────────────────────────────────────────────────────
    # Every unknown from the router must be covered by at least one equation
    unknowns = set(router_output.get("unknowns", []))
    covered  = {eq.get("solves_for") for eq in result.get("equations", [])}
    missing  = unknowns - covered - {"intermediate"}

    if missing:
        result.setdefault("warnings", []).append(
            f"No equation found in retrieved chunks for unknowns: {missing}. "
            f"Retrieval may need to be broadened."
        )

    return result


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Simulate what the pipeline passes in — router output for doubly reinforced beam
    mock_router_output = {
        "intent": "compute",
        "structural_element": "beam",
        "analysis_action": "ultimate moment of resistance of doubly reinforced beam",
        "unknowns": ["Mu"],
        "given": {
            "b": 300, "d": 600, "d_prime": 90,
            "Ast": 4021, "Asc": 2236,
            "fck": 30, "fy": 500
        },
        "units": {
            "b": "mm", "d": "mm", "d_prime": "mm",
            "Ast": "mm2", "Asc": "mm2",
            "fck": "N/mm2", "fy": "N/mm2"
        },
        "retrieve_filter": "both",
        "clauses_hinted": []
    }

    # Simulate retrieved chunks (in real pipeline these come from Qdrant)
    mock_chunks = [
        {
            "id": "IS456_CL38.1",
            "source": "IS 456",
            "text": (
                "Cl 38.1 — The depth of neutral axis xu for a singly reinforced "
                "rectangular section is given by: xu/d = (0.87*fy*Ast) / (0.36*fck*b*d). "
                "The limiting value xu_max/d for Fe500 is 0.46 as per Table 1."
            )
        },
        {
            "id": "IS456_CL38.1_MU",
            "source": "IS 456",
            "text": (
                "The ultimate moment of resistance Mu for a singly reinforced section: "
                "Mu = 0.87*fy*Ast*(d - 0.42*xu). "
                "For doubly reinforced sections, the compression steel Asc contributes "
                "an additional moment: Mu2 = fsc*Asc*(d - d_prime), "
                "where fsc is the stress in compression steel read from SP 16 Table F "
                "based on d_prime/d and fy."
            )
        },
        {
            "id": "SP16_TABLE_F",
            "source": "SP 16",
            "text": (
                "SP 16 Table F — Design stress in compression steel fsc (N/mm2) "
                "for Fe500: at d_prime/d = 0.05 → fsc=412, 0.10 → fsc=390, "
                "0.15 → fsc=368, 0.20 → fsc=340. "
                "Interpolate linearly for intermediate values."
            )
        },
        {
            "id": "IS456_DOUBLY_PROCEDURE",
            "source": "textbook",
            "text": (
                "For a doubly reinforced beam, split total Ast into Ast1 (balanced) "
                "and Ast2 (compression pair). "
                "Ast1 corresponds to the singly reinforced limiting section. "
                "Mu1 = 0.36*fck*b*xu_max*(d - 0.42*xu_max). "
                "Ast2 = Ast - Ast1. "
                "Mu2 = 0.87*fy*Ast2*(d - d_prime). "  
                "Total Mu = Mu1 + Mu2."
            )
        }
    ]

    print("Running decomposer...\n")
    result = run_decomposer(mock_router_output, mock_chunks)
    print(json.dumps(result, indent=2))