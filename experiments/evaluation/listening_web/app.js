"use strict";

const trial = document.querySelector("#trial");
const status = document.querySelector("#status");
const progress = document.querySelector("#progress");
const playButtons = [...document.querySelectorAll("[data-play]")];
const voteButtons = [...document.querySelectorAll("[data-choice]")];
const scales = [...trial.querySelectorAll(".scale")];
const save = document.querySelector("#save");
const audio = new Audio();
audio.preload = "none";
let currentTrial = null;
let side = null;
let busy = false;

function syncPlayer() {
    for (const button of playButtons) {
        const clip = button.dataset.play;
        const playing = side === clip && !audio.paused && !audio.ended;
        button.setAttribute("aria-pressed", playing);
        button.setAttribute("aria-label", clip.toUpperCase() + (playing ? " pausieren" : " abspielen"));
    }
}

for (const event of ["play", "pause", "ended"]) {
    audio.addEventListener(event, syncPlayer);
}

function show(next) {
    audio.pause();
    side = null;
    audio.removeAttribute("src");
    audio.load();
    syncPlayer();
    trial.reset();
    currentTrial = next.id;
    trial.hidden = !currentTrial;
    if (Number.isInteger(next.total) && Number.isInteger(next.remaining)) {
        const noun = next.total === 1 ? "Vergleich" : "Vergleiche";
        progress.textContent = next.total + " " + noun + " · " + next.remaining + " offen";
    }
    status.textContent = currentTrial ? "" : "Danke. Du bist auf dem neuesten Stand.";
}

function updateVoteControls() {
    voteButtons.forEach(button => { button.disabled = busy; });
    scales.forEach(scale => { scale.disabled = busy; });
    const ratings = new FormData(trial);
    save.disabled = busy || !ratings.has("a") || !ratings.has("b");
}

async function read(response) {
    if (!response.ok) throw new Error(response.status);
    return response.json();
}

async function refresh() {
    if (currentTrial || busy) return;
    busy = true;
    try {
        show(await read(await fetch("/api/next")));
    } catch {
        status.textContent = "Verbindung unterbrochen. Die Seite versucht es erneut.";
    } finally {
        busy = false;
    }
}

async function play(clip) {
    if (side === clip && !audio.paused) {
        audio.pause();
        return;
    }
    if (side !== clip) {
        side = clip;
        audio.src = "/audio/" + currentTrial + "/" + clip;
    }
    try {
        await audio.play();
        status.textContent = "";
    } catch (error) {
        if (error.name !== "AbortError") status.textContent = "Die Hörprobe konnte nicht abgespielt werden.";
    }
}

async function vote(ballot) {
    if (!currentTrial || busy) return;
    busy = true;
    updateVoteControls();
    try {
        const response = await fetch("/api/vote", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ id: currentTrial, ...ballot }),
        });
        show(await read(response));
        if (currentTrial) playButtons[0].focus();
    } catch {
        status.textContent = "Deine Wahl konnte nicht gespeichert werden. Bitte versuche es erneut.";
    } finally {
        busy = false;
        updateVoteControls();
    }
}

playButtons.forEach(button => button.addEventListener("click", () => play(button.dataset.play)));
voteButtons.forEach(button => button.addEventListener("click", () => vote({ choice: button.dataset.choice })));
trial.addEventListener("change", updateVoteControls);
trial.addEventListener("submit", event => {
    event.preventDefault();
    const ratings = new FormData(trial);
    if (ratings.has("a") && ratings.has("b")) {
        vote({ ratings: { a: Number(ratings.get("a")), b: Number(ratings.get("b")) } });
    }
});
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
window.addEventListener("focus", refresh);
setInterval(refresh, 15000);
refresh();
