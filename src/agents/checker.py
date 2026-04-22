import os
import json
from dotenv import load_dotenv # Add this import
from typing import List, Literal, Optional
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# --- 1. THE STRICT AUDIT SCHEMA ---
class EvaluationCheck(BaseModel):
    rule_description: str = Field(description="The engineering rule being checked (e.g., 'Ductility limit IS 456 Cl 38.1')")
    comparison_math: str = Field(description="The exact numerical comparison (e.g., 'xu (350) <= xu_max (280)')")
    passed: bool = Field(description="True if the rule is satisfied, False if it is violated.")

class CheckerOutput(BaseModel):
    evaluations: List[EvaluationCheck] = Field(description="List of all checks performed on the results.")
    status: Literal["PASS", "FAIL"] = Field(description="FAIL if ANY evaluation is False. PASS only if ALL are True.")
    feedback_for_retry: Optional[str] = Field(description="If FAIL, provide a precise 1-sentence instruction on what the previous agents must change (e.g., 'Section is over-reinforced. Use doubly reinforced equations.'). If PASS, return null.")

# --- 2. INITIALIZE STRUCTURED LLM ---
# --- GOOGLE AI STUDIO (ACTIVE) ---
llm = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite-preview",
    temperature=0, # Must be zero for objective auditing
    max_retries=3,
    timeout=120,
)

# --- OPENROUTER (DISABLED) ---
# llm = ChatOpenAI(
#     base_url="https://openrouter.ai/api/v1",
#     api_key=os.getenv("OPENROUTER_API_KEY"),
#     model="google/gemini-2.5-flash",
#     temperature=0,
#     max_retries=3,
#     timeout=120,
# )
structured_checker = llm.with_structured_output(CheckerOutput)

CHECKER_SYSTEM_PROMPT = """
You are a strict QA Auditor for IS 456 and SP 16.

You receive: Given Variables, Computed Results, and Retrieved Code Chunks.

YOUR DIRECTIVES:
1. Read the given variables and computed results carefully.
2. From those alone, infer what type of section and design procedure was used.
3. Identify ALL applicable IS 456 constraints for THAT specific situation.
4. For every constraint, create one EvaluationCheck.
5. Compare numerical values strictly against those constraints.
6. If the status is FAIL, write one actionable sentence of feedback.

CRITICAL REASONING RULE:
Do not apply a fixed checklist. Instead, ask yourself:
  - What structural element is this?
  - What design procedure does the computed results imply?
  - Which IS 456 / SP 16 limits govern THIS specific procedure?

The retrieved code chunks contain the governing rules.
Read them. Apply only what is relevant to what was actually computed.
Never apply a rule that contradicts the procedure evidenced in the results.
"""

def run_checker(given_vars: dict, computed_results: dict, retrieved_chunks: list[dict]) -> dict:
    
    # Format chunks for the auditor
    chunk_block = ""
    for chunk in retrieved_chunks:
        chunk_block += f"[{chunk['source']}]: {chunk['text']}\n"

    user_message = f"""
GIVEN VARIABLES:
{json.dumps(given_vars, indent=2)}

COMPUTED RESULTS (From Python Execution):
{json.dumps(computed_results, indent=2)}

RETRIEVED CODE CHUNKS:
{chunk_block}
"""

    response: CheckerOutput = structured_checker.invoke([
        SystemMessage(content=CHECKER_SYSTEM_PROMPT),
        HumanMessage(content=user_message)
    ])
    
    return response.model_dump()


# --- 3. DELIBERATE FAILURE TEST ---
if __name__ == "__main__":
    # print("--- RUNNING DELIBERATE FAILURE TEST ---\n")
    
    # # Scenario: User asked to check a beam with WAY too much steel.
    # mock_given = {
    #     "b": 300, 
    #     "d": 600, 
    #     "fck": 20, 
    #     "fy": 415,
    #     "Ast": 5000 # Massively over-reinforced
    # }
    
    # # These are the results Phase 3 Python REPL would spit out based on equilibrium
    # mock_computed_results = {
    #     "xu_max": 288.0,         # 0.48 * 600
    #     "xu": 835.6,             # (0.87 * 415 * 5000) / (0.36 * 20 * 300)
    #     "Mu": 560000000.0        # Junk moment because xu is physically outside the beam
    # }
    
    # mock_chunks = [
    #                 {
    #             "source": "IS 456 Cl 26.5.1.1",
    #             "text": "The maximum area of tension reinforcement shall not exceed 0.04 bD."
    #         }
    # ]

    # print("--- RUNNING TEST 2: THE BOUNDARY CONDITION ---\n")
    # mock_given = {"b": 300, "d": 500, "fck": 25, "fy": 500}
    
    # # 0.46 * 500 = 230. The section is perfectly balanced.
    # mock_computed_results = {
    #     "xu_max": 230.0,
    #     "xu": 230.0, 
    #     "Mu": 180000000.0
    # }
    
    # mock_chunks = [
    #     {
    #         "source": "IS 456 Cl 38.1", 
    #         "text": "The limiting value of the depth of neutral axis xu_max/d is 0.46 for Fe 500. The actual depth of neutral axis xu shall be less than or equal to xu_max."
    #     }
    # ]

    # print("--- RUNNING TEST 3: SHEAR CRUSHING LIMIT ---\n")
    # mock_given = {"b": 300, "d": 500, "fck": 25, "Vu": 600000} # 600 kN shear force
    
    # # tau_v = 600000 / (300*500) = 4.0 N/mm2
    # mock_computed_results = {
    #     "tau_v": 4.0,
    #     "tau_c_max": 3.1 # Max limit for M25
    # }
    
    # mock_chunks = [
    #     {
    #         "source": "IS 456 Cl 40.1", 
    #         "text": "The nominal shear stress tau_v shall be calculated by: tau_v = Vu / bd."
    #     },
    #     {
    #         "source": "IS 456 Cl 40.2.3", 
    #         "text": "Under no circumstances, even with shear reinforcement, shall the nominal shear stress tau_v in beams exceed tau_c_max given in Table 20. For M25 concrete, tau_c_max is 3.1 N/mm2. If tau_v > tau_c_max, the section shall be redesigned."
    #     }
    # ]

    print("--- RUNNING TEST 4: THE SYCOPHANT TRAP ---\n")
    mock_given = {"b": 250, "d": 450, "fck": 20, "fy": 415, "Ast": 3000}
    
    mock_computed_results = {
        "xu_max": 216.0,
        "xu": 350.5, 
        "is_safe": True, # A hallucinated flag from a rogue REPL script
        "status_message": "Design is adequate"
    }
    
    mock_chunks = [
        {
            "source": "IS 456 Cl 38.1", 
            "text": "The actual depth of neutral axis xu shall be less than or equal to xu_max to ensure a ductile failure."
        }
    ]

    result = run_checker(mock_given, mock_computed_results, mock_chunks)
    print(json.dumps(result, indent=2))

    


    result = run_checker(mock_given, mock_computed_results, mock_chunks)
    print(json.dumps(result, indent=2))