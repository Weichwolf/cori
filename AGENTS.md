# Cori

- Speak German with the user. Write code, issues, commits and documentation in English.
- Work on one issue and branch per host. Use `{hostname}/{id}_{slug}`, fast-forward main before work and after merge, and open and merge the PR with gh once checks and approvals pass.
- Read README.md and docs/handoff.md before training. The next GPU host starts at issue #2.
- Keep the repository private. Keep downloads, audio, sample PCM, external models, device images and render outputs under ignored local/. Remove discarded trial data after recording results.
- Restrict fitting to inventory chapters. See protocol/ for locked excerpts. Generate evaluation MIDI from text alone and keep target audio out of inference.
- The synth consumes only its shared patch, bank and MIDI. Keep playback portable to one hardware part. Neural inference belongs on the text side. Validate final outputs through actual MIDI serialization and CPU playback.
- Run python -m unittest discover -s sounds/speech and python tools/check_reference.py. Report limitations and listening results. Audio recognition is never a quality gate.
