# Tuned one-part playback v1

The CPU renderer remains authoritative. Project the bank manifest through
`playback_contract.playback_patch` before training playback. The projection
is idempotent and strips chapters, phones, vocabulary and model weights.
The other inputs are the named mono signed 16-bit PCM files and a Standard
MIDI file decoded by `midi_speech.performance`.

* The version defaults to 1 for existing tuned manifests. Output runs
  at 44,100 Hz. Use a wheel range of 2, 3 or 4 semitones, oscillator
  detune 64 or 96, optional parallel BP12 cutoff and resonance, and
  unique file and selector/key/velocity entries from `bank.sample_address`.
* Each length counts output-rate frames. A 22,050 Hz entry stores half
  that many samples and permits one-shot playback only. Optional
  full-rate loop bounds are source sample indices with an exclusive end.
  The oscillator uses Q15 phase, 256 rows of eight interpolation weights,
  round-to-even, saturated signed 16-bit samples and an integer mix.
  A loop continues through the modeled amplifier release.
* MIDI Note On selects the velocity layer and key. A shared bend at
  onset must preserve that selection. CC2 drives breath. CC53 controls
  parallel BP12 mix and CC80/81 edit cutoff and resonance when enabled.
  A sampled inhalation is an ordinary one-shot.
* `gpu_synth.Oscillator` uploads PCM once. Prepare a list of decoded
  scores and call `Batch.render()`. The flat raw integer signal uses
  `Batch.slices` for boundaries. Each voice subtracts its phase origin
  from a shared prefix sum. Each 256-frame tile wraps interpolation taps
  independently. Integer atomic addition handles overlaps. CC2 uses a
  causal 221-frame average. Batches with active parallel filtering run
  the exact CPU IIR and control stages, then return to CUDA.
* For sampling-based search replace 14-bit unsigned wheel values on
  the existing segment grid. Preserve onset guards. Serialize winners
  and decode again before accepting them. This integer path does not
  propagate gradients. Final CPU output includes peak normalization.

## Reproduction

Use the [development bank and MIDI](bank-rebuild.md), PyTorch 2.11.0
with CUDA 12.8 and Triton 3.6.0. CPU tests do not import the GPU module.

```sh
python tools/benchmark_synth.py "$bank" "$run"/*.mid
```

Exactly equal integer samples imply zero spectral discrepancy and
zero onset drift. Any discrepancy fails the benchmark. It separately
renders each saved MIDI file twice through the CPU WAV writer and checks
byte identity. Temporary probes under local/ cover all 24 velocity layers,
key extrema, bipolar full-scale impulses, overlap, a long held loop and
release, pitch wheel extrema, CC2 and parallel filter sweeps. An unmapped
note must fail decoding.

On trixie's RTX 3060 all 143,546 probe frames and 4,797,117 development
frames matched. The combined four-probe batch with CPU filter took
2.236 ms. The following results use the 12 development files in lexical
order. CPU times are single cached-PCM mixes. GPU times average 20
warm calls with synchronization. Preparation includes packing and
uploading events. Peak allocated memory includes resident bank data.
Timings exclude initial table generation, disk I/O, MIDI decoding,
JIT compilation, loss computation and final WAV export.

| Passages | Frames | CPU ms | Prepare ms | GPU ms | Peak MiB |
|---:|---:|---:|---:|---:|---:|
| 1 | 359,887 | 18.39 | 1.38 | 0.915 | 41.3 |
| 4 | 1,380,051 | 71.93 | 4.58 | 3.433 | 89.8 |
| 12 | 4,797,117 | 253.49 | 16.09 | 11.166 | 246.1 |

Hardware equivalence, other patches and arbitrary controller trajectories
remain unverified.
