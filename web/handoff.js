const queueNode = document.getElementById("queue");
const statusNode = document.getElementById("status");
const agentNode = document.getElementById("agent-id");

function actionButton(label, callback) {
  const button = document.createElement("button");
  button.textContent = label;
  button.addEventListener("click", callback);
  return button;
}

async function runAction(path, item) {
  const agentId = agentNode.value.trim();
  if (!agentId) {
    statusNode.textContent = "Enter an agent name first.";
    return;
  }
  const response = await fetch(`/api/handoffs/${item.handoff_id}/${path}`, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({agent_id: agentId}),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.detail || "Handoff action failed");
  statusNode.textContent = `${result.status} · ${result.handoff_id}`;
  await refreshQueue();
}

async function refreshQueue() {
  try {
    const response = await fetch("/api/handoffs", {cache: "no-store"});
    if (!response.ok) throw new Error(`Queue request failed (${response.status})`);
    const items = await response.json();
    queueNode.replaceChildren();
    statusNode.textContent = `${items.length} open handoff${items.length === 1 ? "" : "s"}`;
    if (!items.length) {
      const empty = document.createElement("p");
      empty.textContent = "No queued or accepted requests.";
      queueNode.append(empty);
      return;
    }
    for (const item of items) {
      const card = document.createElement("article");
      card.className = "handoff-card";
      const title = document.createElement("h2");
      title.textContent = `${item.reason} · ${item.status}`;
      const summary = document.createElement("p");
      summary.textContent = item.safe_summary;
      const meta = document.createElement("p");
      meta.className = "handoff-meta";
      meta.textContent = `${item.language} · ${new Date(item.created_at).toLocaleString()} · Call ${item.call_id}`;
      card.append(title, summary, meta);
      if (item.status === "queued") {
        card.append(actionButton("Accept", () => runAction("accept", item)));
        card.append(actionButton("Cancel", () => runAction("cancel", item)));
      } else if (item.accepted_by === agentNode.value.trim()) {
        card.append(actionButton("Complete", () => runAction("complete", item)));
      } else {
        const owner = document.createElement("span");
        owner.textContent = `Accepted by ${item.accepted_by || "another agent"}`;
        card.append(owner);
      }
      queueNode.append(card);
    }
  } catch (error) {
    statusNode.textContent = error.message;
  }
}

document.getElementById("refresh").addEventListener("click", refreshQueue);
refreshQueue();
setInterval(refreshQueue, 5000);
