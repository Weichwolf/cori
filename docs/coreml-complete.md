# Complete Core ML release

The offline release contains the Python CLI, the tokenizer and
pronunciation data, the complete learned reader in Core ML, and the
matching PyTorch weights for Linux CUDA and CPU playback. The Core ML
path uses the bundled text and stress dictionaries and executes the
learned stages through Core ML. The PyTorch weights in the same archive
provide an independent inference path for comparison.

## Run

Extract the release archive and enter its `cori-coreml` directory.
Use a Python environment with PyTorch, NumPy, SciPy and safetensors.
Install Core ML Tools on Apple silicon macOS. The package targets
macOS 15 or newer. Install eSpeak NG for words outside the dictionary.
Install `ffplay` on macOS, or `paplay`, `aplay` or `ffplay` on Linux,
for live playback. The waveform and model data are local after installation.

On Apple silicon, use a Core ML Tools build containing Apple's [NumPy
buffer lifetime fix](https://github.com/apple/coremltools/pull/2829).
The published `coremltools==9.0` wheel crashed during native prediction
on macOS 27.2.1 with Python 3.12. The MacBook Neo test used the 9.0
runtime rebuilt with that patch. If a fixed build is unavailable,
use `--backend cpu` with the bundled PyTorch weights.
[Core ML Tools source build instructions](https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/BUILDING.md)

```sh
python -m pip install torch numpy scipy safetensors

python cori.py --verify-bundle
python cori.py --diagnostics 'I thought you meant the letter by the window.'
python cori.py 'I thought you meant the letter by the window.' -o trial.wav
printf '%s\n' 'When the door opened, nobody moved.' '' '“Did you hear that?” she asked.' \
  | python cori.py --diagnostics --stream -o stream.wav
```

With text on the command line, the player starts as audio is generated
and plays it at normal speed. Use `-o FILE.wav` to render a WAV at
synthesis speed or `-o -` for raw mono 22,050 Hz signed 16-bit
little-endian PCM on stdout. Use `--stream` to read text from stdin.
Without `-o`, this mode plays in a terminal and writes raw PCM when
stdout is redirected.

The CLI reports the selected backend on stderr with `--diagnostics`.
Automatic selection uses Core ML on supported Apple silicon macOS,
CUDA on Linux when available, and the bundled PyTorch reader on CPU
otherwise. Pass `--backend cpu` for a comparison with identical
text and the same source checkpoint. Long input is handled by the
same sentence scheduler in WAV and streaming mode. Very long
sentence windows are rendered with overlapped acoustic blocks.

### Benchmark

Use the same text and Python environment for both runs. Cold timing
includes startup and first inference. Warm real-time factor divides
processing time by generated audio duration.

```sh
text='“Have you read the letter?” she asked. “I read it on the way to work,” said the driver.'
python -m inference.benchmark_coreml "$text" --backend auto
python -m inference.benchmark_coreml "$text" --backend cpu
```

On the MacBook Neo, measure Core ML's CPU, GPU and Neural Engine
placement with Instruments or `powermetrics` during sustained
inference. Keep the reference and test recordings local.

## Export

From the research checkout, use the existing checkpoint and assets.
Create a new output directory.

```sh
. local/env.sh
python -m pip install --target local/coreml-deps 'coremltools==9.0' 'numpy==2.2.6'
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/local/coreml-deps" \
  python -m training.export.export_complete_coreml local/complete-coreml
```

Stage the exported assets with the inference package and upstream notices.

```sh
python -m training.export.package_complete_coreml local/complete-coreml local/notices local/cori-coreml
```

The manifest records the SHA-256 of the source Cori checkpoint and
of the exported assets. Conversion uses only the selected checkpoint,
model dependencies and fresh probe text. The runtime stays in charge
of tokenization, lexical rules, sentence scheduling, phone counts,
breath noise and overlap assembly.

## Asset notices

- Google BERT base uncased, pinned at `86b5e0934494bd15c9632b12f734a8a67f723594`.
  The package uses embeddings and the first eight layers. The weights
  are converted to Core ML and the CPU/CUDA copy is trimmed to those
  same layers. Apache 2.0. [Model](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594)
- SpeechBrain LJSpeech HiFi-GAN, pinned at
  `17fbdc3aae35b81e1554111fa54eab5f2b70cedb`. The waveform package
  is a Core ML conversion of the generator. Apache 2.0. [Model](https://huggingface.co/speechbrain/tts-hifigan-ljspeech/tree/17fbdc3aae35b81e1554111fa54eab5f2b70cedb)
- Montreal Forced Aligner English (UK) pronunciation dictionary,
  maintained by Michael McAuliffe and Morgan Sonderegger. CC BY 4.0.
  [Dictionary](https://mfa-models.readthedocs.io/en/main/dictionary/english_uk_mfa.html)
- Carnegie Mellon Pronouncing Dictionary, extracted from the
  `cmudict` 1.1.3 distribution. [CMUdict](https://github.com/cmusphinx/cmudict)
