# Hugging Face ATC Dataset & Whisper Model Research (`v1.2.0` Spec)

> Read-only research conducted via public Hugging Face APIs (`huggingface.co/api` and
> `datasets-server.huggingface.co/rows`) on public ATC corpora and model cards. No multi-GB
> weights were downloaded.

## 1. Sampled Public ATC Datasets

| Dataset | Total Rows | Sampled | Avg Words/Row | Punctuation / Digits | Notes |
| --- | ---: | ---: | ---: | --- | --- |
| `jacktol/ATC-ASR-Dataset` | 6,497 | 300 (offsets 0, 500, 2000) | 10.1 (min 1, max 31) | 0 / 0 (pure uppercase words) | Real ATC + ATCOSIM/UWB mix; frequent hundreds/tens callsigns (`QANTAS FOUR NINETY EIGHT`, `JETSTAR SEVEN SIXTY SEVEN`). |
| `jlvdoorn/atco2-asr-atcosim` | 8,092 | 300 (offsets 0, 1000, 4000) | 14.3 (min 1, max 57) | 0 / 0 (lowercase/title words) | European ATCO2 + ATCOSIM; heavy NATO tail signs, frequent `decimal` (`49` vs `10` `point`), long multi-turn chunks (`max 57` words). |
| `twangodev/tartanaviation-atc-labels` | 531,050 | 40 (offset 0) | ~9–15 | 0 / 0 | Live **US** VHF audio labels with `confidence`, `agreement_score`, `rover_confidence`, `callsign_matched`, `callsign_tail`. Captures real US ASR errors (`five xray pop`, `i l lost one zero`, `on the i l s for runway two eight`). |
| `Jzuluaga/uwb_atcc` | n/a | HTTP 422 on viewer API | — | — | Dataset viewer unavailable via `datasets-server` at query time; covered indirectly via `jacktol/ATC-ASR-Dataset`. |

### Aggregate Statistics (600 sampled rows: `jacktol` + `atco2-asr-atcosim`)

- **NATO phonetic density:** **726 hits across 600 rows** (>1.2/utterance). Top words: `hotel` (70), `kilo` (52), `oscar` (49), `echo` (43), `mike` (37), `bravo` (35), `papa` (32), `delta` (31), `alpha` (29), `romeo` (29), `charlie` (27), `sierra` (27).
  - Note: in `jlvdoorn/atco2-asr-atcosim`, `delta` appeared 40 times in carrier/tail contexts (`CSA One Delta Zulu`), confirming our rule that standalone airline `Delta <number>` must never become `D <number>`, while `Alpha Bravo Charlie Delta` must become `A-B-C-D`.
- **Top ATC actions/keywords:** `flight level` (101), `contact` (94), `climb` (64), `identified` (62), `niner` (54), `decimal` (50), `direct` (37), `heading` (33), `descend` (27), `thousand` (27), `knots` (25), `wind` (22), `degrees` (22), `cleared to land` (21), `hundred` (20), `radar contact` (14), `qnh` (10), `squawk` (9), `ils` (8), `taxi to` (6), `information` (6), `cleared for takeoff` (5).
- **Readbacks:** `roger` (24), `say again` (7), `affirm` (5), `standby` (4), `expedite` (1), `heavy` (1). Note: short real readbacks (`roger`, `wilco`, `affirmative`, `negative`, `unable`, `standby`) must **never** be stripped by hallucination filters.
- **`decimal` vs `point`:** `decimal` (49) vs `point` (10) across EU-heavy samples (US favors `point`). Both must be supported equally.
- **Hundreds/tens flight numbers:** 30/600 rows (`5.0%`), e.g.:
  - `QANTAS FOUR NINETY EIGHT` (`498`)
  - `JETSTAR SEVEN SIXTY SEVEN` (`767`)
  - `one hundred` (`100`)
- **Multi-turn utterances (merged exchanges):** 19/600 rows (`3.2%`) had `>= 30` words combining controller clearance + pilot readback + follow-up sign-off in one line — directly matching the user's merged 3-turn `United 520` failure sample.
- **Real US VHF noise errors observed in `tartanaviation-atc-labels`:**
  - `five xray pop` → `5 X-ray Papa` (`pop` truncated `Papa` after `xray`/`x-ray`)
  - `i l lost one zero` → `ILS 10` (mangled `ILS` when clipped on VHF)
  - `on the i l s for runway two eight` → `on the ILS for RWY 28`
  - `good bye bye now bye bye` (static/repetition tail)

## 2. Diagnosis of the 3 Live User Failure Samples

1. **Sample 1:** `"Thank you for allowing me to report the call from a week to further. Alaska is 44, 10 rates, B-Z-Z 1."`
   - **Noise hallucination prefix:** `"Thank you for allowing me to..."` is a classic stock-Whisper `base.en` hallucination on squelch/static preceding speech.
   - **Filler + comma-split callsign:** `"Alaska is 44, 10"` inserts spurious `"is"` and splits the 4-digit flight number with a comma (`44, 10`). Target: **`Alaska 4410`** (no commas!).
   - **Uncertain clearance/fix tail:** `"rates, B-Z-Z 1"` — garbled SID/fix/word from `base.en` (stock `base.en` has **61.48% WER** on ATCO2!). Needs better model + careful non-destructive normalization.

2. **Sample 2:** `"United, five twenty, there's still about ready, so if you want to push Echo, of course I have a recent wait. United, five twenty, Roger, just calling back when you're ready. United, five twenty, Wilco."`
   - **Comma after airline name:** `"United, five twenty"` breaks naive `<airline> <number>` matching.
   - **Hundreds-style spoken flight number:** `"five twenty"` → **`520`** (`United 520`, alias `UA520` / `UAL520`).
   - **Contextual NATO after `push`:** `"push Echo"` → **`push E`**.
   - **3 merged ATC turns in one caption:** Repeated callsign anchor `"United 520"` starts 3 distinct half-duplex turns — post-Whisper multi-turn splitter should emit 3 separate lines:
     1. `United 520, ... push E ...`
     2. `United 520, Roger, ...`
     3. `United 520, Wilco.`

3. **Sample 3:** `"Alright, the ops was, I'm assuming, the alpha closure over there, go ahead. Affirmative, we're going to then be alpha closure, the takeoff and lift these two out of the community and hotel. Then, actually, the alpha and the other two. Okay, we'll show that up to you at a closer time, where's my clock?"`
   - **Lowercase/contextual single-letter NATO:** `"alpha closure"` → **`A closure`**, `"the alpha"` (near `closure`/`taxiway`), `"hotel"` (in ground/taxi context — ambiguous in garbled prose without strong ground verb!).
   - **Core cause:** stock `ggml-base.en` is too small and unadapted for noisy VHF ramp/ground chatter; upgrading the ASR model is the single highest-impact fix here.

## 3. Concrete `v1.2.0` Lexicon, Regex & Normalizer Spec

See companion machine-readable file `whisper/aviation/data/hf_error_patterns.json` for full regexes, test cases, alias maps, and hallucination phrases.

1. **Comma & filler cleanup BEFORE airline digit parsing:**
   - Strip commas/semicolons immediately between airline telephony and number/word: `(United|Alaska|Delta|...), (?=\d|zero|one|...)` → `$1 `.
   - Strip filler `"is"` / `"was"` / `"at"` strictly between airline telephony and digits: `Alaska is 44, 10` → `Alaska 44 10` → `Alaska 4410`.
   - Join comma-separated numeric callsign pairs: `(Airline) (\d{1,2}),\s*(\d{2})` → `$1 $2$3` (never leaves commas inside flight numbers!).
2. **Spoken hundreds / tens / teens flight number parsing:**
   - Extend `normalize_airline_callsign_digits` with:
     - Single digit + teen/tens(+digit): `"five twenty"` → `520`, `"four ninety eight"` → `498`, `"seven sixty seven"` → `767`, `"two forty five"` → `245`, `"one twelve"` → `112`.
     - Two-digit pair + two-digit pair: `"forty four ten"` → `4410`, `"eleven forty"` → `1140`, `"fifteen oh two"` → `1502`, `"twenty three fifteen"` → `2315`.
     - Single digit + `hundred` (+ optional digit/tens): `"four hundred"` → `400`, `"three hundred five"` → `305`.
     - Comma/space tolerance between airline name and spoken number (`"United, five twenty"` → `"United 520"`).
3. **Compact IATA/ICAO alias map (optional display / matching layer):**
   - Keep spoken telephony readable in captions (`United 520`, `Alaska 4410`) while mapping cleanly to `UA520`/`UAL520`, `AS4410`/`ASA4410`, `DL88`/`DAL88`, `AA100`/`AAL100`, `B6215`/`JBU215`, `WN412`/`SWA412` in `sttParser` and callsign badges.
4. **Expanded contextual NATO words:**
   - Add preceding contexts: `push`, `pushback`, `pushing`, `spot`, `alley`, `ramp`, `apron`, `closure`, `closed`, `reopen`, `open`, `short of`, `at taxiway`.
   - Add trailing contexts: `<NATO> closure`, `<NATO> closed`, `<NATO> ramp`, `<NATO> apron`, `<NATO> intersection`, `<NATO> hold`, `<NATO> alley`, `<NATO> spot`, `<NATO> lane`, `<NATO> taxiway`.
   - Example: `"push Echo"` → `"push E"`, `"alpha closure"` → `"A closure"`.
   - Keep `Delta <digit>` / `Delta heavy` / `Delta contact` strictly protected!
   - Add real `tartanaviation` fix: `(\bx-?ray\s+)pop\b` → `$1Papa`.
   - Add `i l lost` (before digit/runway) → `ILS` (conservative context).
5. **VHF hallucination / noise prefix & outro filter:**
   - Strip or drop generic Whisper static hallucinations (`"Thank you for allowing me to..."`, `"Thank you for watching"`, `"Subscribe to..."`, `"Please like and subscribe"`, `"I'm sorry, I didn't catch that"`, `"All right, folks"`, `"www."`, `[BLANK_AUDIO]`, `(static)`, `(music)`), while **explicitly allowlisting** short real ATC readbacks (`roger`, `wilco`, `affirm`, `affirmative`, `negative`, `unable`, `standby`, `ident`, `say again`, `checked`, `copy`, `good day`, `good evening`).
   - Also prefer **leading-prefix stripping** over dropping the whole utterance when a hallucinated prefix precedes a real callsign (so `"Thank you for allowing me to report ... Alaska 4410 ..."` keeps `"Alaska 4410 ..."` instead of throwing away the flight!).

## 4. Fine-Tuned ATC Whisper Model Catalog (Hugging Face)

| Repo | Base Model | Params / Size | Published WER | License | Format / Runtime | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `borisdiakur/whisper-finetuned-for-ATC-ggml` (`whisper-medium-v3-finetuned-for-ATC-ggml.bin`) | `jacktol/whisper-medium.en-fine-tuned-for-ATC` | ~769M (`1,534 MB`) | ~15.08% (jacktol test) | MIT | **GGML (drop-in for `whisper-cli`!)** | Zero conversion needed; fastest drop-in upgrade for `atc-app`'s existing Metal `whisper-cli` pipeline. |
| `borisdiakur/whisper-finetuned-for-ATC-ggml` (`whisper-large-v3-finetuned-for-ATC-ggml.bin`) | `jacktol/whisper-large-v3-finetuned-for-ATC` | ~1.55B (`3,095 MB`) | **6.5%** (jacktol test) | MIT | **GGML (drop-in for `whisper-cli`!)** | Highest accuracy GGML drop-in; heavier RAM/latency on laptops. |
| `jacktol/whisper-large-v3-finetuned-for-ATC` | `openai/whisper-large-v3` | ~1.55B | **6.5%** (`jacktol/ATC-ASR-Dataset`) | MIT | PyTorch / `safetensors` | Gold-standard open fine-tune source (also powers Boris GGML export). |
| `SingularityUS/ATC-whisper-turbo-v1` | `openai/whisper-large-v3-turbo` | ~809M | **7.83% WER / 3.58% CER** (2,024 ATCO2+ATCOSIM) | Other (check card before redist.) | PyTorch / `safetensors` | Fast turbo architecture; author explicitly notes faster-than-real-time on Apple Silicon. |
| `tclin/whisper-large-v3-turbo-atcosim-finetune` | `openai/whisper-large-v3-turbo` | ~809M | **3.73%** (ATCOSIM) | MIT | PyTorch / `safetensors` | Best EU-ATC turbo WER; verify US VHF generalization before switching. |
| `thomaseibner/whisper-large-v3-turbo-us-atc-v3` | `openai/whisper-large-v3-turbo` | LoRA PEFT adapter | **20.60% WER / 89.48% ID recall** (0%-overlap **live US VHF KMSP**: clean 15.88%, noisy 19.01%, severe 27.37%) | MIT | PEFT LoRA / PyTorch | **Only US-VHF zero-overlap stratified benchmark found!** Most honest indicator of real LiveATC performance. |
| `jlvdoorn/whisper-large-v3-atco2-asr` | `openai/whisper-large-v3` | ~1.55B | 17.04% (ATCO2) | Apache-2.0 | PyTorch / `safetensors` | Well-known TU Delft WhisperATC line. |
| `jlvdoorn/whisper-small.en-atco2-asr` | `openai/whisper-small.en` | ~244M | 44.66% (ATCO2) | Apache-2.0 | PyTorch / CoreML via `stebox/whisperkit-atc-coreml` | Lightweight fallback; ~500 MB CoreML available. |
| `jlvdoorn/whisper-base.en-atco2-asr` | `openai/whisper-base.en` | ~74M | **61.48%** (ATCO2) | Apache-2.0 | PyTorch / ONNX (`dudiiiy/...`) | **Explains current LiveATC struggle:** `base.en` is severely under-capacity for noisy VHF even after fine-tuning. |

### Recommended Upgrade Path for This Mac (Apple Silicon)

1. **Immediate zero-refactor drop-in (recommended Step 1):** Download `whisper-medium-v3-finetuned-for-ATC-ggml.bin` (`1,534 MB`, MIT) from `borisdiakur/whisper-finetuned-for-ATC-ggml` into `models/` and point `WHISPER_MODEL_PATH` at it. Zero code changes to `whisper-cli` + Metal; slashes WER from ~60%+ (`base.en` class) to ~15% class.
2. **Best US VHF accuracy + speed (Step 2, warm Python MPS worker):** Merge `thomaseibner/whisper-large-v3-turbo-us-atc-v3` (MIT, real US VHF KMSP data, `89.48%` identifier recall) onto `openai/whisper-large-v3-turbo` and run in our warm `/Users/auti/Code/whisper-aviation/.venv` MPS server (or convert merged weights to GGML via `whisper.cpp/models/convert-h5-to-ggml.py` + `q5_0` quantization for ~570 MB fast Metal `whisper-cli`!).
3. **Optional max-accuracy offline mode (Step 3):** `whisper-large-v3-finetuned-for-ATC-ggml.bin` (`3,095 MB`, 6.5% on jacktol test, MIT).
