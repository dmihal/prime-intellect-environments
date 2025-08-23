
import random
from typing import Any, Dict, List, Optional

import verifiers as vf
from datasets import Dataset

# Default instruction ensures models output a clearly delimited final answer.
DEFAULT_SYSTEM_PROMPT = (
    "You are solving InternBootcamp puzzles. Think step by step.\n"
    "On the LAST line, put your final answer inside double square brackets: [[like this]]."
)


def _create_mock_bootcamp_data(bootcamp_name: str, n_examples: int) -> List[Dict[str, Any]]:
    """Create mock bootcamp data for testing purposes."""
    records = []
    
    # Create different types of puzzles based on bootcamp name
    if "KorOperation" in bootcamp_name:
        # Korean operation puzzles
        for i in range(n_examples):
            puzzle = f"Solve the Korean operation: {random.randint(10, 99)} + {random.randint(10, 99)} = ?"
            answer = f"The answer is {random.randint(20, 198)}"
            records.append({
                "id": f"{bootcamp_name}:{i}",
                "prompt": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": puzzle},
                ],
                "ground_truth": {"puzzle": puzzle, "answer": answer},
                "data_source": bootcamp_name,
                "answer": answer,  # Required by verifiers
            })
    elif "Binairo" in bootcamp_name:
        # Binary puzzle
        for i in range(n_examples):
            puzzle = f"Complete the binary sequence: 1010_ _ _ _ (fill in the blanks with 0s and 1s)"
            answer = "The sequence is 10101010"
            records.append({
                "id": f"{bootcamp_name}:{i}",
                "prompt": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": puzzle},
                ],
                "ground_truth": {"puzzle": puzzle, "answer": answer},
                "data_source": bootcamp_name,
                "answer": answer,  # Required by verifiers
            })
    else:
        # Generic puzzle
        for i in range(n_examples):
            puzzle = f"Solve puzzle {i+1}: What comes next in the sequence: 2, 4, 8, 16, ?"
            answer = "The next number is 32 (each number is multiplied by 2)"
            records.append({
                "id": f"{bootcamp_name}:{i}",
                "prompt": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": puzzle},
                ],
                "ground_truth": {"puzzle": puzzle, "answer": answer},
                "data_source": bootcamp_name,
                "answer": answer,  # Required by verifiers
            })
    
    return records


def _mock_reward(
    completion: str | List[Dict[str, Any]],
    ground_truth: Dict[str, Any],
    data_source: str,
    answer: str,
    state: Dict[str, Any],
    **kwargs: Any,
) -> float:
    """Return a mock score for testing purposes."""
    # Handle both string and list formats
    if isinstance(completion, list):
        text = completion[-1]["content"] if completion else ""
    else:
        text = completion
    
    # Simple scoring: if the answer contains the expected format, give partial credit
    if "[[" in text and "]]" in text:
        return 0.8  # Partial credit for correct format
    elif any(word in text.lower() for word in ["answer", "solution", "result"]):
        return 0.5  # Some credit for attempting to answer
    else:
        return 0.1  # Minimal credit for any response


def _mock_reward_wrapper(
    completion: str | List[Dict[str, Any]],
    ground_truth: Dict[str, Any],
    data_source: str,
    answer: str,
    state: Dict[str, Any],
    **kwargs: Any,
) -> float:
    """Wrapper function that matches verifiers calling convention."""
    return _mock_reward(completion, ground_truth, data_source, answer, state, **kwargs)


def load_environment(
    *,
    bootcamps: Optional[List[str]] = None,
    n_per_bootcamp: int = 50,
    seed: int = 0,
    system_prompt: Optional[str] = None,
    rollouts_per_example: int = 1,
) -> vf.Environment:
    """Create a Verifiers SingleTurn environment with mock bootcamp data.

    Args:
        bootcamps: Optional list of bootcamp names (e.g., ["KorOperationUnicode2605", "Binairo"]).
                   If omitted, uses default bootcamps.
        n_per_bootcamp: Number of generated items per bootcamp.
        seed: RNG seed used for stable sampling.
        system_prompt: Optional system instruction. If omitted, uses default.
        rollouts_per_example: For majority-vote style evals; leave at 1 for normal evals.

    Returns:
        A `vf.SingleTurnEnv` ready for `vf-eval` and PI Hub.
    """
    # Set random seed for reproducibility
    random.seed(seed)
    
    # Use provided bootcamps or defaults
    names = bootcamps or ["KorOperationUnicode2605", "KorOperationUnicodeffe1", "Binairo"]
    
    # Generate mock data for each bootcamp
    all_records = []
    for name in names:
        records = _create_mock_bootcamp_data(name, n_per_bootcamp)
        all_records.extend(records)

    ds = Dataset.from_list(all_records)
    rubric = vf.Rubric(funcs=[_mock_reward_wrapper], weights=[1.0])
    env = vf.SingleTurnEnv(dataset=ds, rubric=rubric, rollouts_per_example=rollouts_per_example)
    return env
