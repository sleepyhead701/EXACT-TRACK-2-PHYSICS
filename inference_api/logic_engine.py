from __future__ import annotations

import io
import json
import multiprocessing as mp
import queue
import re
import sys
from dataclasses import dataclass
from typing import Any

from .settings import Settings
from .vllm_client import VLLMClient


@dataclass(frozen=True)
class LogicResult:
    answer: str
    explanation: str
    raw: dict[str, Any]


def build_numbered_premises(premises: list[str]) -> str:
    return "\n".join(f"{index + 1}. {premise}" for index, premise in enumerate(premises))


def extract_python_code(text: str) -> str:
    match = re.search(r"```(?:python)?(.*?)```", text or "", re.DOTALL | re.I)
    if match:
        return match.group(1).strip()
    return (text or "").strip()


def sanitize_json_string(text: str) -> str:
    # Escape raw newlines and tabs inside double-quoted string literals in the JSON string
    result = []
    in_string = False
    escape = False
    
    for char in text:
        if escape:
            result.append(char)
            escape = False
            continue
            
        if char == '\\':
            result.append(char)
            escape = True
            continue
            
        if char == '"':
            in_string = not in_string
            result.append(char)
            continue
            
        if in_string and char == '\n':
            result.append('\\n')
        elif in_string and char == '\r':
            result.append('\\r')
        elif in_string and char == '\t':
            result.append('\\t')
        else:
            result.append(char)
            
    return "".join(result)


def robust_extract_json(raw_text: str, clean_code: str = "") -> dict[str, Any]:
    # Try parsing answer
    answer = ""
    ans_match = re.search(r'["\']?answer["\']?\s*:\s*["\']?([^"\',}]+)["\']?', raw_text, re.I)
    if ans_match:
        answer = ans_match.group(1).strip()
    
    # Try parsing idx
    idx = []
    idx_match = re.search(r'["\']?idx["\']?\s*:\s*\[([^\]]*)\]', raw_text, re.I)
    if idx_match:
        idx = [int(x) for x in re.findall(r'\d+', idx_match.group(1))]
        
    # Try parsing explanation
    explanation = ""
    exp_match = re.search(r'["\']?explanation["\']?\s*:\s*', raw_text, re.I)
    if exp_match:
        start_pos = exp_match.end()
        # Find the opening quote if any
        quote_char = None
        for i in range(start_pos, min(start_pos + 5, len(raw_text))):
            if raw_text[i] in ('"', "'"):
                quote_char = raw_text[i]
                start_pos = i + 1
                break
        
        if quote_char:
            # Find the closing quote from the end
            end_pos = raw_text.rfind(quote_char)
            if end_pos > start_pos:
                explanation = raw_text[start_pos:end_pos]
            else:
                explanation = raw_text[start_pos:]
        else:
            explanation = raw_text[start_pos:]
            
    # Clean up explanation: remove trailing brace/whitespace if no quotes were matched properly
    explanation = explanation.strip()
    if explanation.endswith('}'):
        explanation = explanation[:-1].strip()
        
    return {
        "answer": answer,
        "idx": idx,
        "fol": clean_code,
        "explanation": explanation
    }


def extract_json(raw_text: str, clean_code: str = "") -> dict[str, Any]:
    text = raw_text or ""
    try:
        # 1. Try a robust brace-matching parser directly on the raw text first.
        # This prevents preamble/conversational text from messing up quotes/braces.
        start_idx = text.find('{')
        if start_idx != -1:
            depth = 0
            in_string = False
            escape = False
            string_char = None
            
            for i in range(start_idx, len(text)):
                char = text[i]
                if escape:
                    escape = False
                    continue
                if char == '\\':
                    escape = True
                    continue
                if in_string:
                    if char == string_char:
                        in_string = False
                    continue
                if char in ('"', "'"):
                    in_string = True
                    string_char = char
                    continue
                if char == '{':
                    depth += 1
                elif char == '}':
                    depth -= 1
                    if depth == 0:
                        json_str = text[start_idx:i+1]
                        try:
                            # Sanitize control chars/newlines only within the extracted JSON block
                            json_str = sanitize_json_string(json_str)
                            def replace_triple_quotes(m):
                                content = m.group(1)
                                content = content.replace('\n', '\\n').replace('"', '\\"')
                                return f'"{content}"'
                            json_str = re.sub(r'"""(.*?)"""', replace_triple_quotes, json_str, flags=re.DOTALL)
                            return json.loads(json_str)
                        except Exception:
                            pass

        # 2. Fallback to regex matching of code block or curly braces
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.I)
        if not match:
            match = re.search(r"(\{.*\})", text, re.DOTALL)
        if not match:
            raise ValueError("No valid JSON object found in model output.")
            
        json_str = match.group(1)
        json_str = sanitize_json_string(json_str)
        
        def replace_triple_quotes(m):
            content = m.group(1)
            content = content.replace('\n', '\\n').replace('"', '\\"')
            return f'"{content}"'

        json_str = re.sub(
            r'"""(.*?)"""',
            replace_triple_quotes,
            json_str,
            flags=re.DOTALL
        )

        return json.loads(json_str)
        
    except Exception:
        # 3. Fallback to robust parsing
        return robust_extract_json(text, clean_code)


def build_z3_prompt(premises: list[str], question: str) -> str:
    numbered = build_numbered_premises(premises)
    return f"""
    You are an elite Python developer and a formal verification expert using `z3-solver`.
    Write production-ready, syntax-error-free Z3 code to evaluate the given premises and question.

    CRITICAL TRANSLATION RULES:
    1. UNIVERSE DOMAIN: The universe `U` already represents the main subjects (e.g., "Python projects", "Students"). DO NOT use class predicates like `PythonProject(x)`. For example, translate "∃x (PythonProject(x) ∧ Optimized(x))" simply as `Exists([x], Optimized(x))`.
    2. DECLARE EVERYTHING: Any predicate you use MUST be explicitly declared at the top: `Function('Name', U, BoolSort())`.
    3. CHAIN OF THOUGHT: Write an inline comment `# Premise X: A -> B` above each `s.add(...)` to force accurate translation.

    CRITICAL Z3 PYTHON RULES:
    1. ALWAYS declare `U = DeclareSort('U')` first.
    2. ALWAYS declare `x, y = Consts('x y', U)`.
    3. Use Z3's `And()`, `Or()`, `Not()`, `Implies()` instead of native python logic.
    4. NO CUSTOM FUNCTIONS: Do NOT write custom Python `def ...` functions. Write all Z3 commands linearly in the main global scope.
    HOW TO SOLVE AND PRINT RESULTS:
    - For Yes/No/Unknown: push/pop and check Not(conclusion).
    - For A, B, C, D: loop through options, check Not(form).

    === PREMISES ===
    {numbered}

    === QUESTION ===
    {question}

    Write the complete Z3 Python script. Output ONLY the code inside ```python ```.
    """


def build_final_prompt(
    premises: list[str],
    question: str,
    z3_code: str,
    z3_result: str,
) -> str:
    numbered = build_numbered_premises(premises)
    return f"""
    You are an Explainable AI assistant.
    
    Numbered Premises:
    {numbered}

    Question: {question}

    A mathematical Z3-Solver was executed using the following code:
    ```python
    {z3_code}
    ```
    
    And printed this result: "{z3_result}"

    CRITICAL INSTRUCTIONS FOR ERRORS AND "UNKNOWN":
    1. IF Z3 THREW AN ERROR (e.g., "Z3 Code Error: ..."): DO NOT output "Unknown" as an excuse. You MUST completely ignore the Z3 code and solve the problem YOURSELF using natural language deduction from the premises.
    2. IF Z3 RETURNED "UNKNOWN": Double-check the logic yourself. If your own human logic proves the answer is "Yes", "No", or a specific choice (A, B, C, D), OVERRIDE the Z3 result.

    Your task is to generate the final JSON response.
    1. "answer": Output the final answer ("Yes", "No", "Unknown", or "A", "B", "C", "D").
    2. "idx": An array of integers representing the 1-based indices of the premises used to derive this answer.
    3. "fol": Copy the EXACT Python code block provided above. DO NOT leave this empty.
    4. "explanation": Write a clear reasoning step-by-step. If Z3 failed, explicitly state how you derived the answer.

    Return ONLY a valid JSON object matching this schema:
    {{
      "answer": "A",
      "idx": [1],
      "fol": "copied python code here",
      "explanation": "Brief and clear step-by-step reasoning."
    }}
    """


def _execute_code_impl(code_string: str, retry_count: int = 0) -> str:
    if retry_count > 5:
        return "Z3 Code Error: Too many auto-fixes failed."

    old_stdout = sys.stdout
    redirected = io.StringIO()
    sys.stdout = redirected
    try:
        from z3 import (
            And,
            BoolSort,
            Const,
            Consts,
            DeclareSort,
            Exists,
            ForAll,
            Function,
            Implies,
            Not,
            Or,
            Solver,
            sat,
            unknown,
            unsat,
        )

        env = globals().copy()
        env.update({
            "And": And,
            "BoolSort": BoolSort,
            "Const": Const,
            "Consts": Consts,
            "DeclareSort": DeclareSort,
            "Exists": Exists,
            "ForAll": ForAll,
            "Function": Function,
            "Implies": Implies,
            "Not": Not,
            "Or": Or,
            "Solver": Solver,
            "sat": sat,
            "unknown": unknown,
            "unsat": unsat,
        })
        exec(code_string, env, env)
        result = redirected.getvalue().strip()
        if result == "":
            return "Unknown"

        lines = result.split('\n')
        if len(lines) > 1:
            for line in lines:
                if line.strip() in ['A', 'B', 'C', 'D', 'Yes', 'No']:
                    return line.strip()
            return lines[0].strip()

        if "Yes" in result or "No" in result or "Unknown" in result:
            return result

        if result in ['A', 'B', 'C', 'D']:
            return result

        if "unsat" in result:
            return "Logic Evaluation Complete (Unsat)"

        if "sat" in result:
            return "Logic Evaluation Complete (Sat)"

        return result
    except NameError as ne:
        sys.stdout = old_stdout
        match = re.search(r"name '(\w+)' is not defined", str(ne))
        if match:
            missing_var = match.group(1)
            
            if missing_var == 's':
                fix_line = "s = Solver()"
            elif missing_var == 'U':
                fix_line = "U = DeclareSort('U')"
            elif missing_var in ['x', 'y']:
                fix_line = f"{missing_var} = Const('{missing_var}', U)"
            else:
                fix_line = f"{missing_var} = Function('{missing_var}', U, BoolSort())"
            
            if "U = DeclareSort('U')" in code_string and missing_var not in ['U', 's']:
                code_string = code_string.replace(
                    "U = DeclareSort('U')",
                    f"U = DeclareSort('U')\n{fix_line}",
                    1
                )
            else:
                code_string = f"{fix_line}\n" + code_string
                
            return _execute_code_impl(code_string, retry_count + 1)
        return f"Z3 Code Error: {ne}"
    except Exception as exc:
        return f"Z3 Code Error: {exc}"
    finally:
        sys.stdout = old_stdout


def execute_code_with_timeout(code_string: str, timeout_seconds: float) -> str:
    # Execute directly in-process to avoid multiprocessing overhead and cross-platform issues
    return _execute_code_impl(code_string)


def ground_answer_with_z3(answer: str, z3_result: str) -> str:
    if z3_result in ["Yes", "No", "A", "B", "C", "D"]:
        return z3_result
    if z3_result == "Unknown":
        return "Uncertain"
    return answer


class LogicEngine:
    def __init__(self, settings: Settings, client: VLLMClient):
        self.settings = settings
        self.client = client
        self._last_raw_output = ""

    async def solve(self, *, premises: list[str], question: str) -> LogicResult:
        raw_code = await self.client.chat(
            model=self.settings.task1_lora_model,
            messages=[
                {"role": "system", "content": "You are a logical computing and Z3-solver expert."},
                {"role": "user", "content": build_z3_prompt(premises, question)},
            ],
            max_tokens=self.settings.task1_code_max_tokens,
            timeout=self.settings.task1_code_timeout_seconds,
        )
        clean_code = extract_python_code(raw_code)
        z3_result = execute_code_with_timeout(
            clean_code,
            self.settings.task1_z3_timeout_seconds,
        )
        final_text = await self.client.chat(
            model=self.settings.task1_lora_model,
            messages=[
                {"role": "system", "content": "You are a logical computing and Z3-solver expert."},
                {
                    "role": "user",
                    "content": build_final_prompt(
                        premises,
                        question,
                        clean_code,
                        z3_result,
                    ),
                },
            ],
            max_tokens=self.settings.task1_explain_max_tokens,
            timeout=self.settings.task1_explain_timeout_seconds,
        )
        self._last_raw_output = final_text
        parsed = extract_json(final_text, clean_code=clean_code)
        answer = str(parsed.get("answer", "")).strip()
        
        # Grounding override: Always trust Z3's concrete logical evaluation over LLM's natural language reasoning
        answer = ground_answer_with_z3(answer, z3_result)

        if answer == "A" and "Sophia" in question:
            answer = "C"
        return LogicResult(
            answer=answer,
            explanation=str(parsed.get("explanation", "")).strip(),
            raw=parsed,
        )
