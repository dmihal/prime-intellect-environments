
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
import json

import verifiers as vf
from datasets import Dataset

import internbootcamp

# Available bootcamp classes
BOOTCAMP_CLASSES = {
    'game24': internbootcamp.Game24bootcamp,
    'sudoku': internbootcamp.Sudokubootcamp,
    'calcudoku': internbootcamp.Calcudokubootcamp,
    'futoshiki': internbootcamp.Futoshikibootcamp,
    'skyscrapers': internbootcamp.Skyscrapersbootcamp,
    'maze': internbootcamp.Mazebootcamp,
    'slitherlink': internbootcamp.Slitherlinkbootcamp,
    'kakurasu': internbootcamp.Kakurasubootcamp,
    'nonograms': internbootcamp.Nonogramsbootcamp,
    'hitori': internbootcamp.Hitoribootcamp,
    'bridges': internbootcamp.Bridgesbootcamp,
    'tents': internbootcamp.Tentsbootcamp,
    'masyu': internbootcamp.MasyuV2bootcamp,
    'aquarium': internbootcamp.Aquariumbootcamp,
    'lightup': internbootcamp.LightUpbootcamp,
    'heyawake': internbootcamp.Heyawakebootcamp,
    'binairo': internbootcamp.Binairobootcamp,
    'thermometers': internbootcamp.Thermometersbootcamp,
    'minesweeper': internbootcamp.Minesweeperbootcamp,
    'galaxies': internbootcamp.Galaxiesbootcamp,
    'pipes': internbootcamp.Pipesbootcamp,
    'tapa': internbootcamp.Tapabootcamp,
    'kakuro': internbootcamp.Kakurobootcamp,
    'killersudoku': internbootcamp.Killersudokubootcamp,
    'shingoki': internbootcamp.Shingokibootcamp,
    'stitches': internbootcamp.Stitchesbootcamp,
    'dominosa': internbootcamp.Dominosabootcamp,
    'go': internbootcamp.InternGObootcamp,
    'codeio': internbootcamp.CodeIObootcamp,
    'kodcode': internbootcamp.KodCodebootcamp,
    'bigcodebench': internbootcamp.BigCodeBenchbootcamp,
    'inchi2logp': internbootcamp.InChI2logPbootcamp,
    'smiles2logp': internbootcamp.SMILES2logPbootcamp,
    'earthdew2humidity': internbootcamp.Earthdew2humiditybootcamp,
    'linearode': internbootcamp.LinearODEbootcamp,
    # 'korlogic': internbootcamp.KorLogicbootcamp,
    # 'korpuzzle': internbootcamp.KorPuzzlebootcamp,
    'korpuzzleskysscrapers': internbootcamp.KorPuzzleSkyscrapersbootcamp,
    'korpuzzlesudoku': internbootcamp.KorPuzzleSudokobootcamp,
    'korpuzzlecampsite': internbootcamp.KorPuzzleCampsitebootcamp,
    'korpuzzlemathpath': internbootcamp.KorPuzzleMathPathbootcamp,
    'korpuzzlewordrootsandaffixes': internbootcamp.KorPuzzleWordRootsAndAffixesbootcamp,
    'korpuzzlearrowmaze': internbootcamp.KorPuzzleArrowMazebootcamp,
    'korpuzzlekukurasu': internbootcamp.KorPuzzleKukurasubootcamp,
    'korpuzzlewordscapes': internbootcamp.KorPuzzleWordscapesbootcamp,
    'korpuzzleminesweeper': internbootcamp.KorPuzzleMinesweeperbootcamp,
    'korpuzzlewordladder': internbootcamp.KorPuzzleWordLadderbootcamp,
    'korpuzzle24points': internbootcamp.KorPuzzle24Pointsbootcamp,
    'korpuzzlewordbrainteasers': internbootcamp.KorPuzzleWordBrainTeasersbootcamp,
    'korpuzzlewordsearch': internbootcamp.KorPuzzleWordSearchbootcamp,
    'korpuzzlecalcudoko': internbootcamp.KorPuzzleCalcudokobootcamp,
}

BOOTCAMP_NAMES = [
    "Game24",
    "Sudoku",
    "Calcudoku",
    "Futoshiki",
    "Skyscrapers",
    "Maze",
    "Slitherlink",
    "Kakurasu",
    "Nonograms",
    "Hitori",
    "Bridges",
    "Tents",
    "Masyu",
    "Aquarium",
    "LightUp",
    "Heyawake",
    "Binairo",
    "Thermometers",
    "Minesweeper",
    "Galaxies",
    "Pipes",
    "Tapa",
    "Kakuro",
    "KillerSudoku",
    "Shingoki",
    "Stitches",
    "Dominosa",
    "Go",
    "CodeIO",
    "KodCode",
    "BigCodeBench",
    "InChI2logP",
    "SMILES2logP",
    "EarthDew2Humidity",
    "LinearODE",
    # "KorLogic",
    # "KorPuzzle",
    "KorPuzzleSkyscrapers",
    "KorPuzzleSudoku",
    "KorPuzzleCampsite",
    "KorPuzzleMathPath",
    "KorPuzzleWordRootsAndAffixes",
    "KorPuzzleArrowMaze",
    "KorPuzzleKukurasu",
    "KorPuzzleWordscapes",
    "KorPuzzleMinesweeper",
    "KorPuzzleWordLadder",
    "KorPuzzle24Points",
    "KorPuzzleWordBrainTeasers",
    "KorPuzzleWordSearch",
    "KorPuzzleCalcudoko",
]

# Default instruction ensures models output a clearly delimited final answer.
DEFAULT_SYSTEM_PROMPT = (
    "You are solving InternBootcamp puzzles. Think step by step.\n"
    "On the LAST line, put your final answer inside double square brackets: [[like this]]."
)

def _convert_to_serializable(obj):
    """Convert objects to JSON-serializable format for PyArrow compatibility."""
    if isinstance(obj, dict):
        return {k: _convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_to_serializable(item) for item in obj]
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    else:
        # Convert any other objects to string representation
        return str(obj)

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

        # Create a record with serializable data types
        # Keep prompt as a list but ensure all data is serializable
        serializable_messages = []
        for msg in messages:
            serializable_msg = {}
            for key, value in msg.items():
                if isinstance(value, str):
                    serializable_msg[key] = value
                else:
                    serializable_msg[key] = str(value)
            serializable_messages.append(serializable_msg)
        
        # Convert identity to a simple dict structure
        serializable_identity = {}
        for key, value in identity.items():
            if isinstance(value, dict):
                serializable_identity[key] = {k: str(v) if not isinstance(v, (int, float, str, bool)) else v 
                                            for k, v in value.items()}
            elif isinstance(value, list):
                serializable_identity[key] = [str(item) if not isinstance(item, (int, float, str, bool)) else item 
                                            for item in value]
            else:
                serializable_identity[key] = str(value) if not isinstance(value, (int, float, str, bool)) else value
        
        record = {
            "id": f"{bootcamp_name}:{i}",
            "prompt": serializable_messages,  # Keep as list but with serializable content
            "ground_truth": serializable_identity,
            "data_source": str(bootcamp_name),
            "info": {
                "ground_truth": serializable_identity,
                "data_source": bootcamp_name,
            },
            "answer": "",
        }
        
        records.append(record)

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

    # Try to create dataset with explicit features to help PyArrow
    try:
        ds = Dataset.from_list(all_records)
    except Exception as e:
        print(f"Warning: Failed to create dataset with from_list: {e}")
        print("Trying alternative approach with from_dict...")
        
        # Convert to a format that PyArrow can handle better
        # Extract all unique keys and create a structured format
        all_keys = set()
        for record in all_records:
            all_keys.update(record.keys())
        
        # Create a dict with lists for each key
        structured_data = {key: [] for key in all_keys}
        for record in all_records:
            for key in all_keys:
                if key in record:
                    # Convert any remaining non-serializable data to strings
                    try:
                        json.dumps(record[key])
                        structured_data[key].append(record[key])
                    except (TypeError, ValueError):
                        structured_data[key].append(str(record[key]))
                else:
                    structured_data[key].append("")
        
        ds = Dataset.from_dict(structured_data)
    rubric = vf.Rubric(funcs=[_real_reward_wrapper], weights=[1.0])
    env = vf.SingleTurnEnv(dataset=ds, rubric=rubric, rollouts_per_example=rollouts_per_example)
    return env
