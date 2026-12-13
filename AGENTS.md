# Cori

- Speak German with the user. Write code, issues, commits and documentation in English.
- Work on one issue and branch per host. Use `{hostname}/{id}_{slug}`, fast-forward main before work and after merge, and open and merge the PR with gh once checks and approvals pass.
- Read README.md and docs/handoff.md before training. See docs/control-lab.md and issues #6 and #7 for current work.
- Keep the repository private. Keep downloads, audio, sample PCM, external models, device images and render outputs under ignored local/. Remove discarded trial data after recording results.
- Restrict fitting to inventory chapters. See protocol/ for locked excerpts. Freeze evaluation controls and audio from text alone and keep target audio out of inference.
- Build direct neural Cori TTS first, using complete sentences or punctuation-bounded clauses. Compare small models before scaling. Functional synthesizers remain deferred. Check standalone CPU playback and personally listen to promising candidates. MIDI and specific devices are deferred.
- Run python -m unittest discover -s sounds/speech and python tools/check_reference.py. Report limitations and listening results. Audio recognition is never a quality gate.
