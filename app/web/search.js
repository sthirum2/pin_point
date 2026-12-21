const find = selector => element.querySelector(selector);
const form = find("form");
const input = find("#question");
const status = find("#status");
const hits = find("#hits");
const player = find("audio,video");

if (player) player.addEventListener("error", () => {
  status.textContent = "Recording unavailable. Check MEDIA_PATH and the media format.";
});

function clock(seconds) {
  return Math.floor(seconds / 60) + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
}

function render(row, rank) {
  const card = document.createElement("article");
  const button = document.createElement(player ? "button" : "span");
  button.textContent = (player ? "▶  " : "") + clock(row.start);
  if (player) button.onclick = async () => {
    try {
      player.currentTime = row.start;
      await player.play();
      hits.querySelectorAll("article").forEach(item => item.classList.toggle("active", item === card));
    } catch {
      status.textContent = "Playback failed. Check the recording or use the player controls.";
    }
  };
  const info = document.createElement("div");
  const meta = document.createElement("small");
  meta.textContent = "#" + (rank + 1) + "   /   " + (row.speaker || "Unknown speaker") +
    "   ·   " + clock(row.start) + " – " + clock(row.end);
  const text = document.createElement("p");
  text.textContent = row.text;
  info.append(meta, text);
  card.append(button, info);
  hits.append(card);
}

find(".examples").onclick = event => {
  if (event.target.tagName === "BUTTON") {
    input.value = event.target.textContent;
    form.requestSubmit();
  }
};

form.onsubmit = async event => {
  event.preventDefault();
  const q = input.value.trim();
  hits.replaceChildren();
  if (!q) {
    status.textContent = "Enter a question first.";
    return;
  }
  const hybrid = find("#hybrid").checked;
  const rerank = find("#rerank").checked;
  const k = Number(find("#count").value);
  const start = performance.now();
  status.textContent = "Searching… The first search may need to download a model.";
  for (const control of form.elements) control.disabled = true;
  try {
    const response = await fetch("/search", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({q, k, candidates: 10, rerank, hybrid}),
      signal: AbortSignal.timeout(120000)
    });
    if (!response.ok) {
      status.textContent = response.status === 503 ? (await response.json()).detail :
        "Search failed. Check the question and try again.";
      return;
    }
    const rows = await response.json();
    rows.forEach(render);
    status.textContent = rows.length ? rows.length + (rows.length === 1 ? " match" : " matches") + "   /   " +
      (hybrid ? "Hybrid" : "Semantic") + (rerank ? " + reranked" : "") + "   ·   " + Math.round(performance.now()-start) + " ms" :
      "No matches found. Try another question.";
  } catch (error) {
    status.textContent = error.name === "TimeoutError" ? "Search timed out. Try again after the model loads." :
      "Could not reach search. Check the local server and retry.";
  } finally {
    for (const control of form.elements) control.disabled = false;
  }
};
