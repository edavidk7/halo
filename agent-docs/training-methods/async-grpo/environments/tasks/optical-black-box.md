# Optical Black-Box Environment

`optical_black_box` (`OpticalBlackBoxEnvironment`, `halo/environments/tasks/optics/`) asks an agent to identify the contents of a sealed 100 mm optical cube by firing a laser into it. It speaks native tool calls, so the server needs a tool-call parser ([Tool calls](../../episodes.md#tool-calls)), and it runs in-process: the simulator is NumPy, a shot takes milliseconds.

## The box

A box has seven slots. The `center` slot holds nothing, a mirror, a beamsplitter, a polarizing beamsplitter or an equilateral prism; each of the six ports (`+x`, `-x`, `+y`, `-y`, `+z`, `-z`) holds nothing or one element 15–40 mm inside it: lens, polarizer, waveplate, single slit, diffraction grating or pinhole. `generator.py` samples boxes from a seed at three difficulties and keeps one only when every element is reachable by some beam:

| Difficulty | Active ports | Extras | Default shot budget |
|---|---|---|---|
| `easy` | 2–3, no waveplates | noiseless | 12 |
| `medium` | 3–5 | lenses, slits and pinholes decentered up to 2 mm, detector noise 0.25 | 16 |
| `hard` | 4–6 | lenses decentered up to 3 mm (slits and pinholes 2.2 mm), center tilted ~1–2°, detector noise 0.5 | 20 |

The simulator (`simulator.py`) traces rays in 3D, propagates Gaussian beams, carries 3D Jones polarization, disperses through the prism and draws slit, grating and pinhole diffraction. Detector noise comes from `build_noise_rng`, a SHA-256 of the box and `noise_seed`, so a box gives the same noise in every process.

## Tools and episode

- `fire_laser`: entry port, beam offset and tilt, wavelength (400–700 nm), polarization, screen distance and an optional analyzer. Returns, per exit port, the screen peaks (position, intensity, width, polarization angle and degree) and the remaining shot budget. The budget is `max_experiments` (constructor default 16; a dataset row's `max_experiments` overrides it).
- `submit_hypothesis`: a JSON object with `center` and `ports`, each slot an element `kind` and its parameters. It ends the episode.

The system prompt lives in `optics/prompts.py`, which imports no torch, so scripts can share it. Default `max_turns` is 24; `requires_answer` is `true`.

## Reward

`grading.py` scores a hypothesis in [0, 1]: 0.25 × center + 0.35 × port types + 0.40 × port parameters. A matched center earns 0.5 plus 0.5 for its orientation (and reflectance or prism axis); each parameter earns `1 / (1 + (err / tol)²)`, so full credit at the exact value and half at the tolerance (6° for port angles, 5° for a mirror normal, 12 % for focal length, slit width and pinhole diameter, 10 % for grating pitch, 6 mm for an element's distance, 0.8 mm for its decentering). The grade folds the element symmetries in: a mirror normal and its negation, the prism's 120° rotation, a half-wave plate's 90° axis ambiguity. A slot predicted `empty` earns its type credit when the slot is empty, so an all-empty hypothesis scores above zero on a box with empty ports; compare a model against that floor.

## Data

`generate_dataset_rows` (and `scripts/environments/generate_optics_dataset.py`) writes rows with `prompt`, `answer` and `box_spec` (the box), `difficulty`, `max_experiments`, `seed` and `split`, cycling the difficulties. Each split draws its box seeds from its own range, train `[0, 1e9)` and eval `[1e9, 2e9)`, and a request that would leave its range raises.

## Benchmark

`scripts/environments/benchmark_optics.py` plays a dataset against Gemini, Anthropic or any OpenAI-compatible server (vLLM included) through the same simulator, grader and prompt, and prints each episode with running statistics. On the OpenAI-compatible path:

- past assistant turns keep their text and tool calls, not their reasoning;
- `--thinking_level` is sent as the chat template's `reasoning_effort`;
- tool arguments that are not valid JSON come back to the model as an argument error;
- an episode that ends without a submission gets one last turn prefilled into its JSON answer (`forced_submit` on the record), so every episode is graded on the model's own conclusion.

`scripts/environments/modal_optics_grpo.py --mode eval` runs it on one Modal H200 against vLLM with the `inkling` tool-call and reasoning parsers.

`scripts/environments/eval_optics.py` is the one-command eval of an Inkling 2 model: inside the vLLM Inkling 2 image it serves the model with those parsers, plays the first 60 eval-split boxes (box seed 0) once per `--seeds` value at temperature 0.6 and medium effort, and writes each pass's `results.jsonl` and `eval_report.json` and a `summary.json`. `bash scripts/environments/eval_optics.sh <model> <output_dir> <seed>...` runs it in that image with Docker, and `modal_optics_grpo.py --mode eval-seeds` on Modal at seeds 0, 1 and 2. `benchmark_optics.py --seed` sends the seed with every request.

## Offline GRPO groups

`scripts/environments/collect_optics_grpo.py` plays train-split boxes through `benchmark_optics.run_episode`, the eval's harness, and writes Offline GRPO groups ([Offline GRPO → Dataset](../../../grpo/offline.md#dataset)). Offline GRPO trains every token of a completion, so each completion is one reply and no simulator output enters the loss:

- `first_move`: a box's opening prompt, with the first reply of each of its `--group_size` episodes (reasoning and tool calls included), each rewarded with its episode's grade.
- `answer`: one episode's history up to the forced-answer turn, with `--answer_samples` diagnoses sampled from the prefilled answer, each rewarded with its own grade.

Each row carries `tools` (a JSON string) and `reasoning_effort`, read through `tools_field` and `reasoning_effort_field`, so the template renders the prompt the server rendered. A completion whose prompt and reply pass `--max_row_tokens` (default 12,000, one H200's budget for Mini) is dropped.

`scripts/environments/modal_optics_grpo.py --mode train` runs rounds of collection, Offline GRPO from `examples/grpo/offline/inkling2/inkling2-mini-optics-lora.yaml` (attention LoRA r16), merge, a release-layout export vLLM loads, and eval. Each round draws fresh train boxes, stages run one H200 at a time, and a rerun skips every finished stage.
