"use strict";

const trial = document.querySelector("#trial");
const status = document.querySelector("#status");
const progress = document.querySelector("#progress");
const playButtons = [...document.querySelectorAll("[data-play]")];
const voteButtons = [...document.querySelectorAll("[data-choice]")];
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
    currentTrial = next.id;
    trial.hidden = !currentTrial;
    if (Number.isInteger(next.total) && Number.isInteger(next.remaining)) {
        const noun = next.total === 1 ? "Vergleich" : "Vergleiche";
        progress.textContent = next.total + " " + noun + " · " + next.remaining + " offen";
    }
    status.textContent = currentTrial ? "" : "Danke. Du bist auf dem neuesten Stand.";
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

async function vote(choice) {
    if (!currentTrial || busy) return;
    busy = true;
    voteButtons.forEach(button => { button.disabled = true; });
    try {
        const response = await fetch("/api/vote", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ id: currentTrial, choice }),
        });
        show(await read(response));
        if (currentTrial) playButtons[0].focus();
    } catch {
        status.textContent = "Deine Wahl konnte nicht gespeichert werden. Bitte versuche es erneut.";
    } finally {
        voteButtons.forEach(button => { button.disabled = false; });
        busy = false;
    }
}

playButtons.forEach(button => button.addEventListener("click", () => play(button.dataset.play)));
voteButtons.forEach(button => button.addEventListener("click", () => vote(button.dataset.choice)));
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
window.addEventListener("focus", refresh);
setInterval(refresh, 15000);
refresh();
