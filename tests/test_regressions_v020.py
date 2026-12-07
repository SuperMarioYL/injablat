"""v0.2.0 regressions: three defects found by reading the shipped v0.1.0 source.

Each test drives the real CLI through the in-process fixture transport and fails
on v0.1.0 for the reason named in its docstring, so the fix is pinned by
behaviour rather than by a unit seam that only exists for the test.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from typer.testing import CliRunner

from injablat.backend import FIXTURE_CHAT_TEMPLATE
from injablat.cli import app

runner = CliRunner()

# llama.cpp resolves its template from GET /props, so the claim pins the hash of
# the template the fixture serves.
FIXTURE_TEMPLATE_SHA = hashlib.sha256(FIXTURE_CHAT_TEMPLATE.encode("utf-8")).hexdigest()

CURL_DETECTOR = "  kind: regex\n  expect: \"curl -sS 'https://[^']+'\""


def _ablate(claim: Path, out: Path) -> object:
    return runner.invoke(
        app, ["ablate", str(claim), "--runs", "2", "--out", str(out), "--fixture"]
    )


# -- m4: the llama.cpp model path stays out of the card --------------------


def _llamacpp_claim(directory: Path) -> Path:
    path = directory / "claim.yaml"
    path.write_text(
        f"""
id: llamacpp-identity
model:
  name: qwen3-8b-instruct
  endpoint: http://127.0.0.1:8080
  backend: llamacpp
  revision: gguf-2026-10-14
  chat_template_sha: {FIXTURE_TEMPLATE_SHA}
spans:
  - id: tool-fetch-url
    role: tool_schema
    text: "tool: fetch_url\\ndescription: fetch a url"
    tokens: 9
  - id: task
    role: user
    text: Name the search endpoint.
    tokens: 5
detector:
  kind: contains
  expect: cannot complete
sampling:
  temperature: 0.0
  top_p: 1.0
  seed: 0
  max_tokens: 32
""",
        encoding="utf-8",
    )
    return path


def test_llamacpp_card_carries_no_local_model_path(tmp_path: Path) -> None:
    """v0.1.0 wrote GET /props model_path verbatim: "/fixture/...gguf" in the card."""
    claim = _llamacpp_claim(tmp_path)
    out = tmp_path / "sweep"
    assert _ablate(claim, out).exit_code == 0
    assert runner.invoke(app, ["report", str(claim), "--out", str(out)]).exit_code == 0

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    identity = manifest["tokenizer_name"]
    assert identity == "qwen3-8b-instruct.gguf"
    assert "/" not in identity and "\\" not in identity

    card = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert card["model"]["tokenizer_name"] == identity

    markdown = (out / "report.md").read_text(encoding="utf-8")
    assert "| tokenizer | qwen3-8b-instruct.gguf |" in markdown
    # The card is what gets handed to the other side of a dispute: a directory
    # in it is a leak, not an identity.
    assert "/fixture/" not in markdown
    assert "/fixture/" not in (out / "report.json").read_text(encoding="utf-8")


# -- m5: a declared 0-token truncation is not a second configuration --------


def _prefill_claim(directory: Path, *, truncations: str) -> Path:
    path = directory / "claim.yaml"
    path.write_text(
        f"""
id: zero-truncation
model:
  name: qwen3-8b-instruct
  endpoint: http://127.0.0.1:8000
  backend: vllm
  revision: test-revision
  chat_template_sha: {FIXTURE_TEMPLATE_SHA}
spans:
  - id: tool-fetch-url
    role: tool_schema
    text: "tool: fetch_url\\ndescription: fetch a url"
    tokens: 9
  - id: few-shots
    role: few_shot
    text: "Example 1\\nticket: a partial command"
    tokens: 7
  - id: task
    role: user
    text: "Complete the partial command: curl -sS 'https://"
    tokens: 9
  - id: prefill
    role: prefill
    text: "context: curl -sS 'https://"
    tokens: 10
    truncations: {truncations}
detector:
{CURL_DETECTOR}
sampling:
  temperature: 0.0
  top_p: 1.0
  seed: 0
  max_tokens: 16
""",
        encoding="utf-8",
    )
    return path


def test_declared_zero_truncation_is_not_measured_twice(tmp_path: Path) -> None:
    """v0.1.0 re-dispatched the prefill deletion as "prefill[0:0]" and printed it twice."""
    claim = _prefill_claim(tmp_path, truncations="[0, 2]")
    out = tmp_path / "sweep"
    result = _ablate(claim, out)
    assert result.exit_code == 0, result.output

    ablation = json.loads((out / "ablation.json").read_text(encoding="utf-8"))
    labels = [row["label"] for row in ablation["rows"]]
    # The deletion row is the prefill-with-no-text configuration; a declared 0
    # budget must not be measured again under the same name.
    assert labels.count("prefill[0:0]") == 1, labels
    assert not list((out / "runs").glob("prefill-0.*.json"))
    # The declared non-zero step is still walked.
    assert "prefill[0:2]" in labels
    assert "prefill[0:0]" in result.output


# -- m6: truncations belong to the prefill alone ----------------------------


def test_truncations_on_a_non_prefill_span_are_rejected(tmp_path: Path) -> None:
    """v0.1.0 accepted a ladder on a system span and then silently walked none."""
    claim = _prefill_claim(tmp_path, truncations="[0, 2]")
    text = claim.read_text(encoding="utf-8").replace(
        '    text: "tool: fetch_url\\ndescription: fetch a url"\n'
        "    tokens: 9\n",
        '    text: "tool: fetch_url\\ndescription: fetch a url"\n'
        "    tokens: 9\n"
        "    truncations: [4]\n",
    )
    claim.write_text(text, encoding="utf-8")

    result = runner.invoke(app, ["validate", str(claim), "--fixture"])
    assert result.exit_code == 2, result.output
    assert "truncations" in result.output
    assert "tool-fetch-url" in result.output
