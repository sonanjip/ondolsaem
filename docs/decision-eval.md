# Decision model evaluation (2026-12-09)

This compares candidates for the `decision` category against the current default, `nli-mdeberta-v3-w8`. The candidates are the "structured decisions" models Google AI Edge described on 2026-12-08 ([blog](https://developers.googleblog.com/on-device-structured-decisions-in-google-ai-edge-gallery/)), run with MediaPipe Decision Maker (`com.google.mediapipe:tasks-decision:1.3.0`).

## Setup

- **Device:** emulator `lsa_api36` (arm64, Android 16) on an Apple M4 host, CPU delegate. Use the times below only to compare the models with each other. On a phone GPU they will be much shorter.
- **Data:** `app/src/debug/assets/decision-eval.json`
  - 30 notes: 24 Korean and 6 English. 27 have one or two gold tags out of 10 tags (업무, 여행, 지출, 건강, 요리, 공부, 가족, 개발, 운동, 음악). 3 have no tag.
  - 12 file-filter pairs (file name + text, query, yes/no), shaped like Malbotdari's scheduled tasks.
  - 4 example sentences per tag, used only by the `-ex` run.
- **Runner:** the debug-only receiver `spike/DecideSpikeReceiver` (branch `spike/decision-maker`). It asks three kinds of question:
  - *tag*: one boolean question per note and tag, worded as `Decisions.hypothesis(tag, description)`;
  - *choice*: one question per note across the 10 tags plus `none`;
  - *file*: one boolean question per pair, worded as `Decisions.hypothesis(query)`.
- **NLI baseline:** the NLI model has no choice question, so its choice is the tag with the highest P(yes), or `none` when no tag reaches 0.5.

## Models

| run | model | extra download |
|---|---|---|
| nli-w8 | `nli-mdeberta-v3-w8` (current default; ONNX, sherpa-onnx ONNX Runtime) | none (already installed) |
| eg2-740m | `litert-community/embeddinggemma-2-740m-litert-lm`, descriptions only | **none**: the same file as embedding model `eg2-740m` |
| eg2-740m-ex | the same model, questions fitted from the 4 examples per tag (no `none` option) | none |
| gemma4-e2b | `litert-community/gemma-4-E2B-it-litert-lm` | **none**: the same file as chat model `chat-gemma4-e2b` |
| laya-s256 | `litert-community/MediaPipe-DecisionMaker-Laya` `laya_s256.task` (mmBERT-base, multilingual) | 678 MB |

GLiNER2.5-Decide was not run. Its encoder is DeBERTa-v3-large, which is English only.

## Results

| model | load ms | tag AUROC | F1 @0.5 (P/R, false yes) | F1 @0.7 (false yes) | best F1 (threshold) | choice top-1 | choice top-1, 27 tagged notes, no `none` | file acc | ms per boolean | ms per choice |
|---|---|---|---|---|---|---|---|---|---|---|
| nli-w8 | 1690 | 0.847 | 0.47 (0.36/0.70, 41) | 0.50 (21) | 0.58 (0.85) | 19/30 | 19/27 | 9/12 | 56 | 546 |
| eg2-740m | 474 | 0.898 | 0.64 (0.94/0.48, 1) | 0.06 (0) | 0.70 (0.45) | 16/30 | 24/27 | 9/12 | 67 | 34 |
| eg2-740m-ex | 661 | 0.970 | 0.00 | 0.00 | 0.47 (0.10) | 27/30 | **27/27** | 9/12 | 35 | 35 |
| gemma4-e2b | 3442 | **0.997** | **0.91** (0.86/0.97, 5) | **0.86** (3) | 0.91 (0.55) | **29/30** | 26/27 | **11/12** | 1746 | 3373 |
| nli-w8, phone CPU¹ | 2998 | 0.847 | 0.47 (0.36/0.70, 41) | 0.50 (21) | 0.58 (0.85) | 19/30 | — | 9/12 | 122 | 1247 |
| eg2-740m, phone CPU¹ | 1823 | 0.898 | 0.64 (0.94/0.48, 1) | 0.06 (0) | 0.70 (0.45) | 16/30 | — | 9/12 | 256 | 126 |
| eg2-740m, phone GPU¹ | 5286 | 0.899 | 0.61 (0.94/0.45, 1) | 0.06 (0) | 0.67 (0.45) | 15/30 | — | 9/12 | 138 | 70 |
| gemma4-e2b, phone GPU¹ | 7485 | 0.996 | 0.89 (0.82/0.97, 7) | 0.86 (3) | 0.91 (0.55) | 29/30 | — | 11/12 | 582 | 1087 |
| laya-s256 | 1324 | 0.838 | 0.45 (0.34/0.67, 42) | 0.06 (1) | 0.45 (0.50) | 24/30 | 23/27 | 9/12 | 200 | 200 |

¹ Galaxy Z Fold7 (SM-F966N, Snapdragon 8 Elite SM8750), questions asked one at a time (no `evaluateJson`); Gemma 4 with `--ei tokens 1024`. Answers match the emulator within noise. The phone CPU is about twice as slow as the M4 emulator (NLI 122 against 56 ms), so on the phone Gemma 4 on the GPU is about 5× NLI per yes/no question, and EmbeddingGemma on the GPU about the same as NLI. GPU loads are slow (5–7.5 s: shader compilation).

**NPU:** Decision Maker cannot run on the NPU here. With LiteRT-LM 0.18.1 the 2.3.2 Qualcomm dispatch library lacked `LiteRtDispatchQueryInterface`, which `tasks-decision` 1.3.0 needs. With LiteRT-LM 0.20.1 and the 2.4.1 dispatch libraries (as AI Edge Gallery 1.0.24, which asks for `DecisionMakerDelegate.NPU` and falls back to the GPU, then the CPU) the symbol is found, but the dispatch library then loads the QNN runtime from the APK's library folder, where OndolSaem does not ship it (it downloads it to app storage), and fails with "Failed to allocate tensors". Decision Maker has no option to point it elsewhere, so it stays on the GPU on Snapdragon phones; Tensor and MediaTek phones, whose vendor libraries are on the system, may work.

**Yes/no as a contrast (AI Edge Gallery's form).** Gallery's Decision Lab sends `yes_no` questions with `yes_description` and `no_description`, and its photo checks ask yes/no as a two-way choice between a pass and a fail description. On the phone GPU with EmbeddingGemma 2 (bench `--es bool yesno|contrast`): `yes_no` with descriptions gave exactly the same probabilities as a plain boolean (tasks-decision 1.3.0 ignores the descriptions there); a two-way choice against a generic "no" description ("이 글은 X와 관련 없는 다른 내용이다.") centres the probabilities (median 0.64 instead of 0.20) but ranks worse (AUROC 0.78 instead of 0.90, F1@0.5 0.21). Contrast needs a hand-written "no" description per question, as Gallery's rule packs have; it is not a general fix for EmbeddingGemma's yes/no. Two fixes that need nothing more from the apps did not help either (`--es bool jsonprior|prior`): `"normalize_prior": true` on a `noul` question changes nothing, and dividing out each question's own baseline (its mean answer over four neutral texts, in logits) keeps AUROC at 0.90 with F1@0.5 0.60 and the file filter worse (7/12). EmbeddingGemma's yes/no ranks about as well as it can here (best F1 0.67–0.70 at any threshold, against Gemma 4's 0.91); the gap is not one of scale or per-question bias, so the apps keep their questions as they are: name and description only.

**Several questions in one request.** These runs used `evaluateJson`, with 10 boolean questions and 1 choice question per note:
- Gemma 4 E2B: about 12.3 s, against about 21 s for the same 11 questions asked one at a time. The note is not fully shared across questions.
- EG2: 0.12 to 0.25 s. The note is embedded once.
- Yes/no and score answers from `evaluateJson` equal the per-question calls to four decimals; choice probabilities differ by up to a few hundredths, and the selected option was the same in every check.
- `MediaPipeDecider` uses `evaluateJson` since then. Malbotdari's probe (2 yes/no, 1 choice, 1 score) took 10.0 s cold with Gemma 4 asked per question, against 8.4 s cold and 3.9 s warm in one call; with EG2, 626 and 249 ms against 534 and 105 ms.

## Findings

- **Gemma 4 E2B is the most accurate by a wide margin.**
  - Its probabilities are calibrated: 0.5 and 0.7 both work as thresholds.
  - It reuses the chat model's file, so it needs no extra storage.
  - On emulator CPU it is about 30 times slower than NLI per question, and it is a heavy model: loading it unloads the idle chat model.
  - It suits few questions over many texts, as in Malbotdari's file filter. For 10 tags per note it needs a phone GPU before it is fast enough.
- **EG2 740M is fast and ranks well, but its boolean probabilities are not calibrated.**
  - Descriptions-only probabilities stay below 0.5, so fixed thresholds do not work.
  - With examples, the choice question was right on all 27 tagged notes. The fitted boolean questions, however, collapsed to about 0.1 for everything: 4 positive against 36 negative examples is too few.
  - A `none` option written as a description ("일상 메모" / everyday memo) won on 14 notes, because every note is a memo. Do not offer `none` as a description to an embedding model; read the top choice's confidence instead.
  - It also reuses an existing file (the embedding model).
- **Laya multilingual adds 678 MB and is no better than NLI for Korean booleans.** It is only better at choice. Drop it.
- **Emulator crash on Apple M4.** `tasks-decision` crashes there with SIGILL (an SVE instruction) unless the emulator boots with `arm64.nosme arm64.nosve`; `scripts/emu-start.sh` does this. LiteRT-LM is not affected.

## Recommendation

- Add MediaPipe Decision Maker as a decision engine. It coexists with LiteRT-LM 0.18.1 and LiteRT 2.3.2 and adds about 30 MB of arm64 native libraries.
- Offer two decision models that reuse files the user already has:
  - `decide-gemma4-e2b`: quality;
  - `decide-eg2-740m`: speed, choice questions.
- Add choice and score questions to the SDK (API V5).
- The choice of default decision model is left open. On a Galaxy Z Fold7 GPU Gemma takes about 0.6 s per yes/no question asked alone (NLI: 0.12 s on the same phone's CPU) and 7.5 s to load, so a first request after loading can pass a client's timeout (Soriche waits 15 s).

**Choice instead of yes/no for one category per item (Soriche).** Soriche files a notification under the category whose yes/no answer is highest, or keeps it as uncertain when none reaches 0.5. On the same 30 notes (3 belong to no tag), phone runs, filing the top tag:

| model | yes/no, top ≥ 0.5 (today) | choice, no `none` option | choice with `none`, uncertain when the top tag < 0.3 |
|---|---|---|---|
| EmbeddingGemma 2 GPU | 15 right, 0 wrong, 15 uncertain | 24 right, **6 wrong**, 0 uncertain | 16 right, 0 wrong, 14 uncertain |
| Gemma 4 E2B GPU | 27 right, 0 wrong, 3 uncertain | 26 right, 4 wrong | 26 right, 1 wrong, 3 uncertain |
| NLI (choice from yes/no) | 17 right, 5 wrong, 8 uncertain | 19 right, 11 wrong | 18 right, 9 wrong, 3 uncertain |

Choice only files more with EmbeddingGemma, by filing everything, including what fits no category, and a wrong category can apply a removal rule; with a `none` option it is as cautious as yes/no and no more right. Soriche keeps its yes/no questions.


**EmbeddingGemma first, Gemma 4 for what it is unsure about (`decide-eg2-gemma4`).** Bench engine `decider` loads a catalog model as the app does and asks the 10 tags of a note in one call (as Jogakbo does). Galaxy Z Fold7 GPU, 30 notes, screen kept on:

| model | F1 @0.5 (false yes) | F1 @0.7 (false yes) | choice top-1 | files | per note, median (max) | 30 notes | memory while loaded |
|---|---|---|---|---|---|---|---|
| `decide-eg2-740m` | 0.61 (1) | 0.06 (0) | 15/30 | 9/12 | 0.36 s (6.2 s, load) | 17 s | — |
| `decide-eg2-gemma4` | 0.85 (2) | 0.84 (0) | 27/30 | 11/12 | 1.0 s (16 s) | 77 s | ~4 GB once Gemma loads |
| `decide-gemma4-e2b` | 0.88 (5) | 0.87 (1) | 29/30 | 11/12 | 13.6 s (19.6 s) | 413 s | ~4 GB |

About a fifth of the yes/no questions go to Gemma, but most notes have at least one, so Gemma still loads; what the cascade saves is Gemma's work per note (about 5× less time than Gemma alone), at nearly the same accuracy and with fewer false tags at 0.7. The process holds about 4 GB while Gemma's decision instance is loaded and returns to about 0.2 GB when the decision model is released. One run in a process that had loaded several models before was killed by the low-memory killer; a fresh process finished.
