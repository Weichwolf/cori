# Core ML playback on macOS

For text-to-waveform playback from a single archive, use the
[complete offline release](coreml-complete.md). This page describes
the original acoustic and waveform preview.

Export the current HiFi-GAN neural reader from Linux or macOS. Run the
packages with the existing Python CLI on a MacBook Neo. The text frontend,
lexicon, timing and breath mix still use the existing Python implementation.
Core ML runs the acoustic and waveform models and can schedule work on the
CPU, GPU and Neural Engine. Device placement and timing depend on the
Core ML runtime.

## Export

Use the existing Cori environment and local neural assets. Install the
export dependencies in an isolated directory so the lab can keep its
original NumPy version.

```sh
. local/env.sh
python -m pip install --target local/coreml-deps 'coremltools==9.0' 'numpy==2.2.6'
PYTHONPATH="$PWD/local/coreml-deps" python -m training.export.export_coreml local/neo
```

The exporter targets macOS 15 and creates two acoustic packages for
384 and 1,024 feature frames, one HiFi-GAN package with a variable
frame count, and a manifest that binds the packages to the original
checkpoint. The Linux export of the default checkpoint occupied about
50 MiB. The export checks PyTorch trace parity and checks that the
masked acoustic input gives the same result as the unpadded probe.

## Use the Python CLI on the Mac

Copy the repository and the exported package directory. Keep the
following assets at their existing paths.

- `local/cori-speech/neural/neural.pt`
- `local/cori-speech/hard20/pronunciation.dict`
- `local/cori-speech/bert/vocab.txt` and `local/cori-speech/bert/model.safetensors`
- `local/cori-speech/hifigan/generator.ckpt` for the PyTorch waveform fallback

Install PyTorch and the text frontend dependencies in the Mac's Python
environment. Install `espeak-ng` for out-of-dictionary pronunciations and
`ffplay` if you want immediate streaming to terminal audio.

```sh
python -m pip install torch safetensors coremltools -r requirements.txt
python cori.py --coreml local/neo "The letter is beside the blue umbrella."
python cori.py --coreml local/neo "The letter is beside the blue umbrella." -o local/neo-test.wav
printf '%s\n' "I have something else to tell you." | python cori.py --coreml local/neo --stream
```

Text supplied as an argument plays through the PCM player as it is
generated. Install `ffplay` on macOS. Use `-o` to save a WAV. Input longer
than the largest acoustic package or waveform range uses the matching
PyTorch stage. The exported route uses HiFi-GAN.

Core ML installation, prediction, audio parity and Neural Engine
placement on MacBook Neo remain to be verified on the device. Linux
validates the conversion and package metadata and exercises the Python
code separately from Apple's prediction runtime. With a PyTorch test
double for package prediction, streamed PCM differed from CPU
playback by at most one 16-bit sample count on two prompts.
