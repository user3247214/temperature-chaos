from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import re
import sys
from typing import Annotated

import torch
import typer
from rich.console import Console
from rich.table import Table
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

console = Console()
_TEMPERATURE_OVERRIDE: list[float] | None = None


@dataclass(frozen=True)
class RunStats:
    temperature: float
    runs: int
    average_length: float
    average_unique_words: float
    repetition_score: float
    semantic_diversity: float


_WORD_RE = re.compile(r"\b[\w']+\b")


def _resolve_device() -> tuple[str, torch.dtype, dict[str, object]]:
    """Choose a sensible execution target.

    Temperature only changes sampling behavior, but the speed and memory footprint of the
    generation backend still depend heavily on the device and dtype we load.
    """

    if torch.cuda.is_available():
        return "cuda", torch.float16, {"device_map": "auto"}

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps", torch.float16, {}

    return "cpu", torch.float32, {}


def _build_generator(model_name: str):
    device, dtype, extra_kwargs = _resolve_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        **extra_kwargs,
    )
    model.eval()

    if device == "cpu":
        model.to(device)

    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=0 if device == "cuda" else -1,
    )


def _tokenize_words(text: str) -> list[str]:
    return [word.lower() for word in _WORD_RE.findall(text)]


def _extract_temps_from_argv(argv: list[str]) -> list[float] | None:
    """Read temperatures from the raw argv tail before Typer parses it.

    Typer handles the named options, but this CLI also accepts the more natural
    `--temps 0.0 0.5 0.7 1.0 1.3` shape from the project brief.
    """

    if "--temps" not in argv:
        return None

    temps: list[float] = []
    cleaned_argv = [argv[0]]
    index = 1

    while index < len(argv):
        token = argv[index]
        if token == "--temps":
            index += 1
            while index < len(argv) and not argv[index].startswith("--"):
                try:
                    temps.append(float(argv[index]))
                except ValueError as exc:
                    raise typer.BadParameter(f"Invalid temperature value: {argv[index]}") from exc
                index += 1
            continue

        cleaned_argv.append(token)
        index += 1

    if not temps:
        raise typer.BadParameter("Provide one or more temperatures after --temps.")

    argv[:] = cleaned_argv
    return temps


def _repetition_score(text: str) -> float:
    words = _tokenize_words(text)
    if not words:
        return 0.0

    counts = Counter(words)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(words)


def _semantic_distance(left: str, right: str) -> float:
    left_words = set(_tokenize_words(left))
    right_words = set(_tokenize_words(right))
    if not left_words and not right_words:
        return 0.0

    union = left_words | right_words
    intersection = left_words & right_words
    return 1.0 - (len(intersection) / len(union))


def _analyze_outputs(outputs: list[str], temperature: float) -> RunStats:
    lengths = [len(_tokenize_words(text)) for text in outputs]
    unique_counts = [len(set(_tokenize_words(text))) for text in outputs]
    repetition_scores = [_repetition_score(text) for text in outputs]
    pairwise_distances = [_semantic_distance(left, right) for left, right in combinations(outputs, 2)]

    return RunStats(
        temperature=temperature,
        runs=len(outputs),
        average_length=sum(lengths) / len(lengths) if lengths else 0.0,
        average_unique_words=sum(unique_counts) / len(unique_counts) if unique_counts else 0.0,
        repetition_score=sum(repetition_scores) / len(repetition_scores) if repetition_scores else 0.0,
        semantic_diversity=sum(pairwise_distances) / len(pairwise_distances) if pairwise_distances else 0.0,
    )


def _render_report(model_name: str, prompt: str, stats: list[RunStats], samples: dict[float, list[str]]) -> None:
    console.print(f"[bold]Model:[/bold] {model_name}")
    console.print(f"[bold]Prompt:[/bold] {prompt}")

    table = Table(title="Temperature Chaos Report")
    table.add_column("Temp", justify="right")
    table.add_column("Runs", justify="right")
    table.add_column("Avg length", justify="right")
    table.add_column("Avg unique words", justify="right")
    table.add_column("Repetition score", justify="right")
    table.add_column("Semantic diversity", justify="right")

    for stat in stats:
        table.add_row(
            f"{stat.temperature:.2f}",
            str(stat.runs),
            f"{stat.average_length:.2f}",
            f"{stat.average_unique_words:.2f}",
            f"{stat.repetition_score:.3f}",
            f"{stat.semantic_diversity:.3f}",
        )

    console.print(table)

    for temp, outputs in samples.items():
        console.print(f"\n[bold]Samples at temperature {temp:.2f}[/bold]")
        for index, output in enumerate(outputs, start=1):
            console.print(f"{index}. {output}")


def main(
    model: Annotated[str, typer.Option("--model", help="Hugging Face model id.")],
    prompt: Annotated[str, typer.Option("--prompt", help="Prompt to generate from.")],
    runs: Annotated[int, typer.Option("--runs", min=1, help="How many samples to generate per temperature.") ] = 15,
    max_new_tokens: Annotated[int, typer.Option("--max-new-tokens", min=1, help="Maximum tokens to generate per run.")] = 64,
) -> None:
    """Compare how temperature affects output quality and diversity.

    Lower temperatures should generally reduce variation and repetition, while higher
    temperatures should increase diversity at the cost of more randomness.
    """

    temps = _TEMPERATURE_OVERRIDE or [0.0, 0.5, 0.7, 1.0, 1.3]
    generator = _build_generator(model)
    stats: list[RunStats] = []
    samples: dict[float, list[str]] = {}

    for temperature in temps:
        outputs: list[str] = []
        for _ in range(runs):
            generation_kwargs = {
                "max_new_tokens": max_new_tokens,
                "return_full_text": False,
                "pad_token_id": generator.tokenizer.eos_token_id,
            }
            if temperature > 0:
                generation_kwargs.update({"do_sample": True, "temperature": temperature})
            else:
                generation_kwargs.update({"do_sample": False})

            result = generator(prompt, **generation_kwargs)
            generated_text = result[0]["generated_text"].strip()
            outputs.append(generated_text)

        stats.append(_analyze_outputs(outputs, temperature))
        samples[temperature] = outputs[:3]

    _render_report(model, prompt, stats, samples)


def main_entry() -> None:
    global _TEMPERATURE_OVERRIDE
    _TEMPERATURE_OVERRIDE = _extract_temps_from_argv(sys.argv)
    typer.run(main)


if __name__ == "__main__":
    main_entry()
