# speech-formatter — speech in, clean English out

Four stages, each doing one thing:

```
audio file             wav · mp3 · m4a · mp4 · aac · flac · ogg · opus · wma
  ──▶ PyAV (FFmpeg)      decode to mono float32 @ 16 kHz
  ──▶ Silero VAD         cut into speech segments, none longer than 30 s
  ──▶ faster-whisper     transcribe all segments in one batched call
  ──▶ Gemma 4 E2B-it     translate that segment into correct English
  ──▶ Transcript
```

Everything runs locally. Nothing leaves the machine once the weights are downloaded.

---

## Why it is built this way

**VAD before ASR, not inside it.** Whisper's own window is 30 s; feeding it a long
recording means it chunks the audio blindly, mid-word if it must. Silero cuts on
*silence* instead, and its `max_speech_duration_s` cap splits a long run of speech at
the last silence before the limit — hard-splitting only when there is none. So every
segment is a natural utterance that fits Whisper's window, and `vad_filter` stays off
in the ASR stage: cutting the same audio twice would fight the segmentation just made.

**Our segments, batched.** The VAD spans are handed to faster-whisper as
`clip_timestamps`, which makes it skip its own VAD *and* decode several segments per
call. Measured on a 46-segment, 12.8-minute recording (`small`, CPU, int8):

| | |
|---|---|
| one `transcribe()` per segment | 1330 s |
| one batched call, `batch_size: 8` | **183 s** — 7.3× faster |

Language detection improves too: batched detects once across all chunks instead of
guessing per segment, so short segments stop flip-flopping between languages.
Set `asr.batch_size: 1` for the old one-at-a-time path when debugging.

**Correction per segment, not per transcript.** Each segment is an independent Gemma
turn with no history. One garbled segment cannot poison the rest, a failure costs one
segment rather than the whole run, and segment timings survive to the output.

**One 30 s number, two reasons.** It is Whisper's window *and* Gemma's audio limit;
`configs/pipeline.yaml` validates it as a hard ceiling.

**Decoding through PyAV, the same decoder faster-whisper uses internally.** So the
ASR stage sees exactly the samples the VAD was given, and no `ffmpeg` binary has to be
on `PATH` — PyAV binds FFmpeg's libraries in-process.

---

## Install

The pipeline runs in the sibling Gemma project's virtualenv, which already has torch,
transformers, librosa and soundfile:

```bash
/Users/daniyal/Documents/projects/gemma/.venv/bin/pip install faster-whisper silero-vad
```

For a standalone environment instead:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Gemma's weights are **gated** on Hugging Face — accept the licence on the
[model page](https://huggingface.co/google/gemma-4-E2B-it), then `huggingface-cli login`.
First run downloads ~10 GB of Gemma, ~500 MB of Whisper-small and ~2 MB of Silero.

## Audio formats

Anything FFmpeg can decode — the extension is ignored, the file's contents decide:

| | |
|---|---|
| Verified | `wav` `mp3` `m4a` `mp4` `aac` `flac` `ogg` `opus` `aiff` `caf` |
| Also works | `wma` `webm` `mkv`, and any other container PyAV opens |

Stereo is downmixed to mono and everything is resampled to 16 kHz on load, so no stage
downstream has to care. A file that neither PyAV nor librosa can open raises `AudioError`
naming both failures.

## Usage

```bash
export PYTHONPATH=src   # or: pip install -e .

python -m speech_formatter interview.m4a
python -m speech_formatter interview.mp3 --segments --json out.json
python -m speech_formatter interview.mp3 --no-correction   # VAD + Whisper only
python -m speech_formatter interview.mp3 --language ur --model-size medium
```

### Telling it the language

Whisper detects the language by default, but detection is a guess made from a few
seconds of audio. When you know what was spoken, say so — it is faster and removes a
whole class of wrong-language transcripts:

```bash
python -m speech_formatter interview.m4a --language ur
python -m speech_formatter interview.m4a --language auto   # detect, whatever the config says
```

```python
SpeechFormatter().run("interview.m4a", language="ur")
transcribe("clip.wav", language="hi")
```

The argument beats `asr.language` in `configs/pipeline.yaml`, which beats detection:

| you pass | result |
|---|---|
| nothing | whatever `asr.language` says — detection by default |
| `"ur"` | Whisper transcribes as Urdu, overriding the config |
| `"auto"` | detect, **even when** `asr.language` names a language |

`"auto"` exists because otherwise there is no way back to detection once the config
pins a language. An unknown code fails immediately, before the audio is even read:

```
error: 'klingon' is not a Whisper language code. Use a two-letter code such as
'en', 'ur', 'hi', 'ar' — or 'auto' to detect it (100 codes are supported).
```

Note this is the *input* language. The output is always English — translation is
Gemma's job in the next stage, regardless of what went in.

```python
from speech_formatter import SpeechFormatter

transcript = SpeechFormatter().run("interview.mp3")
print(transcript.text)          # corrected English, one line per segment
print(transcript.raw_text)      # what Whisper heard, for comparison

for seg in transcript:
    print(seg.index, seg.start_s, seg.end_s, seg.language, seg.text)
```

Processing several files in one process? Share the Gemma weights:

```python
from gemma_infer import GemmaEngine
from speech_formatter import SpeechFormatter

formatter = SpeechFormatter(engine=GemmaEngine())   # weights load once
for path in paths:
    print(formatter.run(path).text)
```

### Examples

```bash
python examples/run_pipeline.py [AUDIO]        # full pipeline, segment by segment
python examples/stages_separately.py [AUDIO]   # each stage on its own, for tuning
```

## Where results go

Every run writes three files into `data/`, so the two model stages can be compared
by eye:

| File | Contents |
|---|---|
| `data/whisper_raw.txt` | what Whisper heard, one segment per line |
| `data/gemma_english.txt` | the pipeline's final text, one segment per line |
| `data/transcript.json` | the same plus timings, language, per-stage latencies, `used_raw_fallback` |

**These are scratch files — every run replaces the previous one.** Nothing appends,
nothing is timestamped, no history is kept. When a run is worth keeping, name a
destination explicitly:

```bash
python -m speech_formatter interview.m4a --json keep/interview.json --txt keep/interview.txt
python -m speech_formatter interview.m4a --no-save        # write nothing automatically
```

`gemma_english.txt` is Gemma's English in the normal case, but it holds the raw text
for any segment that fell back — and for every segment when correction is off. It is
always the current run's output; `used_raw_fallback` in the JSON says which is which.

Change the location or filenames under `output:` in `configs/pipeline.yaml`; a relative
`directory` resolves against the project root, so output lands in the same place
wherever you run the command from.

## Configuration

No prompt string or numeric constant is hard-coded in `src/`.

**`configs/pipeline.yaml`** — everything about the pipeline:

| Key | Meaning |
|---|---|
| `audio.target_sample_rate` | 16000 (or 8000); Silero supports no others |
| `vad.threshold` | speech probability cut-off — raise for noisy audio |
| `vad.max_speech_duration_s` | **the 30 s cap**; validated as `0 < x <= 30` |
| `vad.min_silence_duration_ms` | silence shorter than this does not end a segment |
| `vad.speech_pad_ms` | padding on both ends so word onsets are not clipped |
| `asr.model_size` | `tiny` … `large-v3`; `small` by default |
| `asr.batch_size` | segments decoded per Whisper call; `1` disables batching |
| `asr.device` / `compute_type` | `auto` → cpu + int8 on macOS (see below) |
| `asr.language` | `null` to detect, or e.g. `ur`; overridden per run by `--language` |
| `correction.enabled` | `false` → skip Gemma, return raw Whisper text |
| `correction.system` / `user_template` | **the translation prompt**; `{text}` is the segment |
| `correction.fallback_to_raw` | keep raw text when a segment's correction fails |
| `output.segment_separator` | how segment texts are joined |
| `output.save` / `directory` | automatic scratch output, and where it goes |
| `output.*_filename` | the three fixed filenames each run overwrites |

**`configs/model.yaml`** — Gemma's runtime only: device, dtype, sampling, thinking mode.
Decoding is greedy (`do_sample: false`) so corrections are reproducible.

Override without editing tracked files — later layers win:

```bash
# 1. configs/pipeline.local.yaml   2. $SPEECH_FORMATTER_CONFIG   3. load_pipeline_config(...)
SPEECH_FORMATTER_CONFIG=~/noisy-audio.yaml python -m speech_formatter clip.wav
```

```python
from speech_formatter import SpeechFormatter, load_pipeline_config

config = load_pipeline_config({"vad": {"threshold": 0.7}, "asr": {"language": "hi"}})
SpeechFormatter(config).run("clip.wav")
```

Bad keys and out-of-range values fail at load time, naming the key — never halfway
through a long run.

## Project layout

```
configs/
  pipeline.yaml       vad / asr / correction prompt / output
  model.yaml          gemma runtime            (vendored from ../gemma)
  prompts.yaml        gemma fallback prompt    (vendored from ../gemma)
src/speech_formatter/
  config.py           pipeline.yaml -> validated dataclasses
  types.py            SpeechSegment, AsrResult, SegmentResult, Transcript
  audio_io.py         stage 0 — decode any format to mono float32 @ 16 kHz
  vad.py              stage 1 — SileroSegmenter
  asr.py              stage 2 — WhisperTranscriber (batched + sequential paths)
  correction.py       stage 3 — GemmaCorrector
  results_io.py       writes the run's scratch output into data/
  pipeline.py         the only module that knows the stage order
  cli.py              python -m speech_formatter
src/gemma_infer/      text-only copy of ../gemma's library (see below)
examples/             one runnable script per way of driving it
tests/                weight-free tests (config, types, correction, orchestration)
```

Each stage is one class with one verb method, built from config, loading its model
lazily — so `--no-correction` never loads Gemma, and a config error surfaces before
any weights are touched.

### The vendored `gemma_infer`

`src/gemma_infer/` is a copy of `../gemma/src/gemma_infer`, trimmed to the text path so
this project is self-contained. The image and audio modalities are gone, along with the
config and message plumbing that served them; `engine.py` and `_logging.py` are verbatim.
Each file's docstring records what was removed. The `../gemma` project is never imported
or modified — update it there, re-vendor here.

## Platform notes

- **faster-whisper runs on CPU on Apple Silicon.** Its backend, CTranslate2, has no MPS
  support, so `asr.device: auto` resolves to `cpu` with `int8` quantisation. Batching
  still pays off there — the 7.3× above was measured on CPU, not GPU.
- **Gemma runs on MPS**, in bfloat16, placed with `.to("mps")` rather than `device_map`.
  Budget ~10 GB of RAM.
- Correction is the slow stage. `--no-correction` is the fast way to check segmentation
  and ASR before paying for it.

## Tests

```bash
python -m pytest -q      # no weights, no audio files required
```

The stages are stubbed, so the suite covers config validation, timestamp→segment
conversion, transcript assembly and serialisation, prompt rendering and output tidying,
and the orchestration's fallback behaviour.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `AudioError: could not decode ...` | neither decoder opened the file — check it is not truncated; the message names both failures |
| `VAD found no speech` | recording is silent or very quiet — lower `vad.threshold` toward 0.3 |
| Segments split mid-sentence | raise `vad.min_silence_duration_ms` (pauses are ending segments too eagerly) |
| One long segment, no splits | lower `vad.threshold`; background noise is reading as continuous speech |
| Wrong language detected | pass `--language ur` (or whichever) — detection on short audio is a guess |
| `ImportError: AutoModelForMultimodalLM` | `pip install -U 'transformers>=5.14.0'` |
| `401`/`403` downloading Gemma | accept the licence on the model page, then `huggingface-cli login` |
| Correction adds commentary | tighten `correction.user_template`; `tidy_output()` strips only common wrappers |
| `[raw fallback]` on a segment | Gemma returned nothing or errored; the raw Whisper text was kept |
| Very slow corrections | `correction.enabled: false`, or a smaller `correction.max_new_tokens` |
| Slow ASR | check `asr.batch_size` is above 1; raise it if RAM allows |
| Out of memory during ASR | lower `asr.batch_size` |
