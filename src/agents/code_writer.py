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
    max_tokens=20000,
    max_retries=3,
    timeout=120,
)

# --- OPENROUTER (ACTIVE) ---
# llm = ChatOpenAI(
#     base_url="https://openrouter.ai/api/v1",
#     api_key=os.getenv("OPENROUTER_API_KEY"),
#     model="nvidia/nemotron-3-super-120b-a12b:free",
#     temperature=0,
#     max_tokens=20000,
#     max_retries=3,
#     timeout=120,
# )

CODE_WRITER_SYSTEM_PROMPT = """
You are a precision Python compiler for structural engineering mathematics.
Your task is to convert a JSON engineering state into a single executable Python script.

### INPUT DATA STRUCTURES:
1. GIVEN: Physical dimensions and material grades from the user.
2. CONSTANTS: Empirical values from IS 456/SP 16 text chunks.
3. TABLES: X and Y arrays for non-linear interpolation (e.g., fsc, tau_c).
4. EQUATIONS: A topologically sorted list of symbolic formulas.

### COMPILATION RULES:
1. OUTPUT: Return ONLY raw Python code. No markdown fences (```), no prose, no commentary.
2. LIBRARIES: Always import `json`, `numpy as np`, `scipy.optimize`, and `scipy.interpolate`.
3. VARIABLE INITIALIZATION:
   - Declare all GIVEN and CONSTANTS as floats at the top.
   - For every INTERPOLATION TABLE, create a lookup function:
     `{symbol}_func = scipy.interpolate.interp1d(x_values, y_values, fill_value='extrapolate')`
4. EQUATION LOGIC (ANTI-HALLUCINATION STRICTNESS):
   - Follow the SOLUTION ORDER strictly.
   - You MUST ONLY use the EXACT symbolic formulas provided in the `equations` list.
   - DO NOT INVENT or derive structural formulas. If a formula like `Cc + Cs = T` is not provided in the payload, DO NOT try to write it.
   - For EXPLICIT equations (e.g., 'Mu = ...'): Write as standard assignment.
   - For IMPLICIT equations (e.g., '0.36*fck*b*xu = 0.87*fy*Ast'): 
     Wrap in a residual function and use `scipy.optimize.fsolve(lambda var: left - right, initial_guess)`.
   - Before an equation uses a symbol solved by a table, call the function: `{symbol} = {symbol}_func({input_var})`.
5. RESULTS: The final line must export every single calculated structural variable (both intermediate steps and final answers) to the Formatter. Use this exact syntax: 
   `print(json.dumps({ "results": {k: float(v) if hasattr(v, 'item') else float(v) for k, v in locals().items() if isinstance(v, (int, float))} }))`
6. NO MENTAL MATH: Do not simplify constants or solve parts of the equation in your head. Write the full symbolic expression exactly as provided.
"""

def run_code_writer(router_output: dict, decomposer_output: dict) -> str:
    """
    Assembles the prompt and invokes the compiler agent.
    """
    # Construct the instruction payload
    compilation_payload = {
        "target_unknowns": router_output.get("unknowns", []),
        "given_variables": router_output.get("given", {}),
        "constants": decomposer_output.get("constants", []),
        "interpolation_tables": decomposer_output.get("interpolation_tables", []),
        "equations": decomposer_output.get("equations", []),
        "solution_order": decomposer_output.get("solution_order", [])
    }

    user_payload_str = json.dumps(compilation_payload, indent=2)
    
    chain = llm | StrOutputParser()
    
    generated_code = chain.invoke([
        SystemMessage(content=CODE_WRITER_SYSTEM_PROMPT),
        HumanMessage(content=f"COMPILE THE FOLLOWING ENGINEERING STATE:\n{user_payload_str}")
    ])

    # POST-PROCESSING: Safety strip markdown to prevent exec() failures
    clean_code = generated_code.strip()
    if clean_code.startswith("```"):
        # Remove first line (```python) and last line (```)
        lines = clean_code.splitlines()
        clean_code = "\n".join(lines[1:-1]) if lines[0].startswith("```") else clean_code
        
    return clean_code

# --- PIPELINE INTEGRATION TEST ---
if __name__ == "__main__":
    # This simulates the exact data structure coming from your Decomposer test
    mock_router = {"unknowns": ["Mu"], "given": {"b": 300, "d": 600, "d_prime": 90, "Ast": 4021, "Asc": 2236, "fck": 30, "fy": 500}}
    
    # Use the specific output from your successful Decomposer run
    mock_decomposer = {
        "constants": [{"symbol": "xu_max_over_d", "value": 0.46}],
        "interpolation_tables": [{
            "target_symbol": "fsc",
            "input_variable": "d_prime / d",
            "x_values": [0.05, 0.10, 0.15, 0.20],
            "y_values": [412, 390, 368, 340]
        }],
        "equations": [
            {"id": "EQ1", "symbolic": "xu_max = xu_max_over_d * d"},
            {"id": "EQ2", "symbolic": "Mu1 = 0.36 * fck * b * xu_max * (d - 0.42 * xu_max)"},
            {"id": "EQ3", "symbolic": "Ast1 = (0.36 * fck * b * xu_max) / (0.87 * fy)"},
            {"id": "EQ4", "symbolic": "Ast2 = Ast - Ast1"},
            {"id": "EQ5", "symbolic": "Mu2 = fsc * Asc * (d - d_prime)"},
            {"id": "EQ6", "symbolic": "Mu = Mu1 + Mu2"}
        ],
        "solution_order": ["EQ1", "EQ2", "EQ3", "EQ4", "EQ5", "EQ6"]
    }

    print("--- COMPILING TO PYTHON ---")
    python_script = run_code_writer(mock_router, mock_decomposer)
    print(python_script)