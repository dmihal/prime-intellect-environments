
"""
InternBootcamp Environment for Verifiers

This environment provides access to InternBootcamp evaluation types, but only ONE bootcamp at a time
to ensure consistent data formats and avoid PyArrow serialization errors.

Available bootcamp types:
1. Core Mathematical Puzzles: Game24, Sudoku, Calcudoku, Futoshiki, Skyscrapers, Maze, Slitherlink
2. Advanced Logic Puzzles: Kakurasu, Nonograms, Hitori, Bridges, Tents, Masyu, Aquarium, LightUp, Heyawake, Binairo, Thermometers, Minesweeper, Galaxies, Pipes, Tapa, Kakuro, KillerSudoku, Shingoki, Stitches, Dominosa
3. Games: Go (InternGo)
4. Code Problems: CodeIO, KodCode, BigCodeBench
5. Chemistry: InChI2logP, SMILES2logP, EarthDew2Humidity, LinearODE
6. Korean Logic: Comprehensive set of Korean logic and puzzle problems
7. Codeforces Problems: A-F difficulty levels with hundreds of algorithmic problems

Note: Currently using mock bootcamp classes for testing. Replace with actual imports when package issues are resolved.
"""

import random
from typing import Any, Dict, List, Optional

import verifiers as vf
from datasets import Dataset

from internbootcamp import Game24bootcamp, Sudokubootcamp

# Available bootcamp classes
BOOTCAMP_CLASSES = {
    'game24': Game24bootcamp,
    'sudoku': Sudokubootcamp,
}

BOOTCAMP_NAMES = ["Game24", "Sudoku"]

print("⚠️  Using mock bootcamp classes for testing. Replace with actual imports when package issues are resolved.")

# Default instruction ensures models output a clearly delimited final answer.
DEFAULT_SYSTEM_PROMPT = (
    "You are solving InternBootcamp puzzles. Think step by step.\n"
    "On the LAST line, put your final answer inside double square brackets: [[like this]]."
)


def _get_bootcamp(bootcamp_name: str):
    """Return a bootcamp instance by canonical name."""
    name = bootcamp_name.lower()
    
    # Check if the bootcamp class is available
    if name in BOOTCAMP_CLASSES:
        bootcamp_class = BOOTCAMP_CLASSES[name]
        return bootcamp_class()
    
    # If no bootcamp found, provide helpful error message
    available = ", ".join(BOOTCAMP_NAMES) if BOOTCAMP_NAMES else "None (import errors)"
    raise ValueError(f"Unknown bootcamp: {bootcamp_name}. Available bootcamps: {available}")

def _create_real_bootcamp_data(bootcamp_name: str, n_examples: int, *, include_system_prompt: bool) -> List[Dict[str, Any]]:
    """Create dataset records using real InternBootcamp generators."""
    records: List[Dict[str, Any]] = []
    bootcamp = _get_bootcamp(bootcamp_name)

    for i in range(n_examples):
        identity = bootcamp.case_generator()
        prompt_text = bootcamp.prompt_func(identity)

        messages: List[Dict[str, str]] = []
        if include_system_prompt:
            messages.append({"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
        messages.append({"role": "user", "content": prompt_text})

        records.append({
            "id": f"{bootcamp_name}:{i}",
            "prompt": messages,
            # Keep the identity so the reward function can verify
            "ground_truth": identity,
            "data_source": bootcamp_name,
            # Also place metadata in `info` so Verifiers forwards it to rewards
            "info": {
                "ground_truth": identity,
                "data_source": bootcamp_name,
            },
            # Some verifiers expect an 'answer' field even if unused.
            "answer": "",
        })

    return records


def _real_reward(
    completion: str | List[Dict[str, Any]],
    ground_truth: Dict[str, Any],
    data_source: str,
    state: Dict[str, Any],
    **kwargs: Any,
) -> float:
    """Use InternBootcamp's verify_score to compute a score."""
    # Convert chat completion to plain text if needed
    if isinstance(completion, list):
        text = completion[-1]["content"] if completion else ""
    else:
        text = completion

    # Reconstruct bootcamp by name and verify against the stored identity
    bootcamp = _get_bootcamp(data_source)
    identity = ground_truth
    score = float(bootcamp.verify_score(text, identity))
    return score


def _real_reward_wrapper(
    parser: Any = None,
    prompt: Any = None,
    completion: Any = None,
    answer: str = "",
    state: Dict[str, Any] | None = None,
    task: str = "default",
    info: Dict[str, Any] | None = None,
    **kwargs: Any,
) -> float:
    """Wrapper to match verifiers calling convention."""
    state = state or {}
    info = info or {}
    # Prefer info passed by Verifiers; fall back to state['info'] if needed
    if not info and isinstance(state.get("info"), dict):
        info = state.get("info", {})  # type: ignore

    print("info")
    print(info)
    print("completion")
    print(completion)

    ground_truth = info.get("ground_truth")
    data_source = info.get("data_source")

    if ground_truth is None or data_source is None:
        print("ground_truth or data_source is None")
        return 0.0

    return _real_reward(
        completion=completion,
        ground_truth=ground_truth,
        data_source=str(data_source),
        state=state,
        **kwargs,
    )


def load_environment(
    *,
    bootcamp: Optional[str] = None,
    n_examples: int = 50,
    seed: int = 0,
    system_prompt: Optional[str] = None,
    rollouts_per_example: int = 1,
) -> vf.Environment:
    """Create a Verifiers SingleTurn environment with real InternBootcamp data.

    Args:
        bootcamp: Single bootcamp name to use. Supports:
                   - Core puzzles: "Game24", "Sudoku", "Calcudoku", "Futoshiki", "Skyscrapers", "Maze", "Slitherlink"
                   - Advanced puzzles: "Kakurasu", "Nonograms", "Hitori", "Bridges", "Tents", "Masyu", "Aquarium", "LightUp", "Heyawake", "Binairo", "Thermometers", "Minesweeper", "Galaxies", "Pipes", "Tapa", "Kakuro", "KillerSudoku", "Shingoki", "Stitches", "Dominosa"
                   - Games: "Go"
                   - Code problems: "CodeIO", "KodCode", "BigCodeBench"
                   - Chemistry: "InChI2logP", "SMILES2logP", "EarthDew2Humidity", "LinearODE"
                   - Korean logic: "KorLogic", "KorPuzzle", "KorSkyscrapers", "KorSudoku", "KorCampsite", "KorMathPath", "KorWordRoots", "KorArrowMaze", "KorKukurasu", "KorWordscapes", "KorMinesweeper", "KorWordLadder", "Kor24Points", "KorWordBrain", "KorWordSearch", "KorCalcudoku"
                   - Codeforces problems: "A1", "A2", "B1", "B2", "C1", "C2", "D1", "D2", "E1", "E2", "F1", "F2", "G1" and many more
                   If omitted, uses "Game24" as default.
        n_examples: Number of generated items for the bootcamp.
        seed: RNG seed used for stable sampling.
        system_prompt: Optional system instruction. If omitted, uses default.
        rollouts_per_example: For majority-vote style evals; leave at 1 for normal evals.

    Returns:
        A `vf.SingleTurnEnv` ready for `vf-eval` and PI Hub.
    """
    # Set random seed for reproducibility
    random.seed(seed)

    # Use provided bootcamp or default to Game24
    bootcamp_name = bootcamp or "Game24"

    # Always include a system prompt; use provided or default
    include_system_prompt = True
    sys_prompt_text = system_prompt or DEFAULT_SYSTEM_PROMPT

    # Generate real data for the single bootcamp
    all_records = _create_real_bootcamp_data(bootcamp_name, n_examples, include_system_prompt=include_system_prompt)
    
    # Override the system content with the resolved system prompt text
    for r in all_records:
        if r["prompt"] and r["prompt"][0]["role"] == "system":
            r["prompt"][0]["content"] = sys_prompt_text

    ds = Dataset.from_list(all_records)
    rubric = vf.Rubric(funcs=[_real_reward_wrapper], weights=[1.0])
    env = vf.SingleTurnEnv(dataset=ds, rubric=rubric, rollouts_per_example=rollouts_per_example)
    return env
