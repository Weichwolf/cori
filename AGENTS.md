# Cori

- Speak German with the user. Write code, issues, commits and documentation in English.
- Work on one issue and branch per host. Use `{hostname}/{id}_{slug}`, fast-forward main before work and after merge, and open and merge the PR with gh once checks and approvals pass.
- Read README.md and docs/handoff.md before training. See docs/control-lab.md and issues #6 and #7 for current work. Put client code in inference/, corpus and model build tools in training/, and trial code and reports in experiments/.
- Keep downloads, audio, sample PCM, external models, device images and render outputs under ignored local/. Remove discarded trial data after recording results.
- Restrict fitting to inventory chapters. See experiments/protocols/ for locked excerpts. Freeze evaluation controls and audio from text alone and keep target audio out of inference.
- Build direct neural Cori TTS first, using complete sentences or punctuation-bounded clauses. Compare small models before scaling. Check standalone CPU playback and personally listen to promising candidates.
- Run python -m unittest discover -s tests -t . and verify the frozen corpus contracts when changing data preparation. Report limitations and listening results. Audio recognition is never a quality gate.
