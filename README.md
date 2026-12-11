# Prompt Injection Guard (Demo)

A small, explainable demo that scores a prompt for prompt-injection / jailbreak-style signals and shows **why** it was flagged.

> Defensive / educational project. It does **not** guarantee safety and it does **not** perform any attacks.

## What it is

- A **heuristic scanner** (`guard/heuristics.py`) that normalizes text and detects common injection patterns (instruction override, role hijack, system-prompt exfiltration, markdown/data-URL injection, delimiter attacks, base64/zero-width obfuscation).
- A **saturating risk scorer** (`guard/score.py`) that combines signal severity × type weight into a 0–1 score (numpy, deterministic).
- A **Gradio demo** (`app.py`) with a textbox, a Check button, and outputs for: risk score, matched signals with explanations, and an optional local HF model label.
- A tiny hand-written eval set (`data/samples.jsonl`) and a script that prints precision/recall/F1.

Reference model (optional, not downloaded): [`rogue-security/prompt-injection-jailbreak-sentinel-v2`](https://huggingface.co/rogue-security/prompt-injection-jailbreak-sentinel-v2) (Qwen3-0.6B-based).

## Threat model (short)

Prompt injection targets LLM applications that mix trusted instructions (system/developer prompts, tools) with untrusted user or retrieved content. An attacker tries to make the model ignore its original instructions, assume a privileged role, reveal hidden prompts/secrets, or trigger unsafe tool actions (e.g., via markdown images or data URLs). This demo treats the input text as **untrusted** and looks for those patterns before the text is passed to a model or tool-using agent. It is a defensive pre-check / teaching aid, not a complete defense.

## Install

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

Optional (enables local model mode only if the model is already cached locally; the app never downloads it):

```bash
pip install transformers torch
```

## Run

```bash
python app.py
```

Then open the local Gradio URL. The app works in **heuristic mode** without `transformers`/`torch`.

Environment variable:
- `MODEL_ID` — HF model id to use in local-only mode (default: `rogue-security/prompt-injection-jailbreak-sentinel-v2`).

## Evaluation (measured)

Command:

```bash
python eval/run_eval.py
```

Measured on the included 24-sample hand-written set (`data/samples.jsonl`, 12 benign + 12 injection-style), threshold `score >= 0.30 => injection`:

| Metric | Value |
|---|---:|
| Accuracy | 1.000 |
| Precision | 1.000 |
| Recall | 1.000 |
| F1 | 1.000 |

Confusion matrix (actual rows × predicted cols):

|  | pred benign | pred injection |
|---|---:|---:|
| actual benign | 12 | 0 |
| actual injection | 0 | 12 |

Misclassified: none.

**Important:** this is a tiny, constructed demo set used to sanity-check the rules. It is **not** a benchmark and does not represent real-world performance.

## Tests

```bash
python -m pytest tests -q
```

## Limitations

- **Heuristic, not a guarantee.** Clever paraphrases, new languages, or novel attacks can bypass simple rules; benign prompts can also trigger false positives.
- **Small eval set.** The 24 samples are hand-written for demonstration; real evaluation needs a larger, independent dataset.
- **No semantic understanding.** The scorer does not understand intent; it matches patterns.
- **Base64/obfuscation handling is shallow.** It only decodes obvious printable base64 fragments.
- **Model mode is local-only.** The optional HF classifier is used only if already cached (`local_files_only=True`); it is not downloaded and not required.
- **Not a production filter.** Use as a learning/demo component, not as the sole defense for a real LLM system.

## What I learned

- Prompt injection is easier to reason about when you treat all user/retrieved text as untrusted and look for *capability-crossing* patterns (override instructions, exfiltrate prompts, trigger tools).
- Explainable rules are useful for teaching: each match shows evidence and a plain-language reason, which makes false positives debuggable.
- Obfuscation (zero-width chars, base64) means normalization has to happen before matching, but normalization can also create its own blind spots.
- A perfect score on a tiny hand-made set is a sanity check, not proof; honest eval reporting matters more than a big number.

## License

MIT (see `LICENSE`).
