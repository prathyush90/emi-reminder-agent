const $ = (id) => document.getElementById(id);
const startButton = $("start");
const stopButton = $("stop");
const statusNode = $("status");
const metricsNode = $("metrics");
const eventsNode = $("events");
const conversationNode = $("conversation");
let socket, context, stream, processor, playbackNodes = new Set(), nextPlayback = 0;
let partialBubble = null;
let activePlaybackId = null;
let activeAssistantBubble = null;
let callEnded = false;

// One visible connection state: idle, connecting, live, ended, lost.
function setStatus(state, text) {
  statusNode.className = `status ${state}`;
  $("status-text").textContent = text;
}
function showOutcome(outcome) {
  if (!outcome) return;
  const keys = ["borrower_id", "verified", "outcome", "promise_to_pay_date", "callback_at",
    "payment_link_sent", "escalate_to_human", "escalation_reason", "language", "call_ended_by"];
  const shown = Object.fromEntries(keys.filter(k => k in outcome).map(k => [k, outcome[k]]));
  $("outcome-json").textContent = JSON.stringify(shown, null, 2);
  $("outcome").hidden = false;
}

function eventLine(message) {
  const row = document.createElement("div");
  row.className = "event";
  row.textContent = `${new Date().toLocaleTimeString()}  ${message}`;
  eventsNode.prepend(row);
}
function bubble(role, text, partial = false) {
  const node = document.createElement("div");
  node.className = `bubble ${role}${partial ? " partial" : ""}`;
  node.textContent = text;
  conversationNode.append(node);
  conversationNode.scrollTop = conversationNode.scrollHeight;
  return node;
}
const firstWord = [];
function fmt(ms) { return ms == null ? "–" : ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms} ms`; }
function percentile(values, p) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.ceil((p / 100) * sorted.length) - 1)];
}
// One row per caller turn: the first output of each stage, and the gap the caller hears (end
// of their speech to the agent's first audio).
function turnLatency(msg) {
  const node = document.createElement("div");
  node.className = "metric";
  node.innerHTML = `<strong></strong><span></span>`;
  node.querySelector("strong").textContent = `Turn ${msg.turn} · first word after ${fmt(msg.first_word_ms)}`;
  node.querySelector("span").textContent =
    `STT ${fmt(msg.stt_ms)} · LLM first token ${fmt(msg.llm_first_token_ms)} (request → first token ${fmt(msg.llm_request_ttft_ms)}) · TTS first audio ${fmt(msg.tts_ms)}`;
  metricsNode.prepend(node);
  if (msg.first_word_ms != null) firstWord.push(msg.first_word_ms);
  if (firstWord.length) {
    $("latencySummary").textContent =
      `First word heard, this call · median ${fmt(percentile(firstWord, 50))} · p90 ${fmt(percentile(firstWord, 90))} · ${firstWord.length} turns`;
  }
}
function stopPlayback() {
  for (const node of playbackNodes) { try { node.stop(); } catch (_) {} }
  playbackNodes.clear();
  nextPlayback = context ? context.currentTime : 0;
}
let outputRate = 24000;  // set from the server's "ready" message
function playPcm(buffer) {
  if (!context) return;
  if (buffer.byteLength <= 16) return;
  const hex = [...new Uint8Array(buffer.slice(0, 16))].map(x => x.toString(16).padStart(2, "0"));
  const id = [hex.slice(0,4).join(""),hex.slice(4,6).join(""),hex.slice(6,8).join(""),hex.slice(8,10).join(""),hex.slice(10).join("")].join("-");
  if (id !== activePlaybackId) return;
  const pcm = new Int16Array(buffer, 16);
  const audio = context.createBuffer(1, pcm.length, outputRate);
  const samples = audio.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) samples[i] = pcm[i] / 32768;
  const source = context.createBufferSource();
  source.buffer = audio;
  source.connect(context.destination);
  source.onended = () => playbackNodes.delete(source);
  const at = Math.max(context.currentTime + 0.02, nextPlayback);
  source.start(at);
  nextPlayback = at + audio.duration;
  playbackNodes.add(source);
}
async function startCall() {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    $("mic-hint").textContent = "Microphone access needs localhost or an HTTPS URL (ngrok HTTPS works).";
    return;
  }
  startButton.disabled = true;
  callEnded = false;
  firstWord.length = 0;
  metricsNode.replaceChildren();
  $("outcome").hidden = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,noiseSuppression:true,autoGainControl:true}});
    context = new AudioContext();
    await context.audioWorklet.addModule("/static/audio-worklet.js");
    const source = context.createMediaStreamSource(stream);
    processor = new AudioWorkletNode(context, "pcm16-downsampler", {numberOfInputs:1,numberOfOutputs:1,outputChannelCount:[1]});
    processor.port.onmessage = ({data}) => { if (socket?.readyState === WebSocket.OPEN) socket.send(data); };
    source.connect(processor);
    processor.connect(context.destination);
    const scheme = location.protocol === "https:" ? "wss" : "ws";
    socket = new WebSocket(`${scheme}://${location.host}/ws/voice`);
    socket.binaryType = "arraybuffer";
    socket.onopen = () => socket.send(JSON.stringify({type:"start",borrower_id:$("borrower").value}));
    socket.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) { playPcm(event.data); return; }
      const msg = JSON.parse(event.data);
      if (msg.type === "ready") {
        outputRate = msg.sample_rate_out || 24000;
        setStatus("live", `Live call · ${msg.stt_provider} / ${msg.tts_provider}`);
        stopButton.disabled = false;
        eventLine(`Call ${msg.call_id} ready (${msg.language})`);
      } else if (msg.type === "assistant_text") {
        activeAssistantBubble = null;
        bubble("assistant", msg.text);
      } else if (msg.type === "assistant_text_delta") {
        if (!activeAssistantBubble) activeAssistantBubble = bubble("assistant", "");
        const shown = activeAssistantBubble.textContent;
        activeAssistantBubble.textContent = shown ? shown + msg.text : msg.text.trimStart();
        conversationNode.scrollTop = conversationNode.scrollHeight;
      } else if (msg.type === "assistant_text_done") activeAssistantBubble = null;
      else if (msg.type === "transcript") {
        if (!partialBubble) partialBubble = bubble("caller", msg.text, !msg.final);
        else { partialBubble.textContent = msg.text; partialBubble.classList.toggle("partial", !msg.final); }
        if (msg.final) partialBubble = null;
      } else if (msg.type === "privacy_notice") {
        eventLine(msg.text);
      } else if (msg.type === "speech_started") {
        // Speech alone (including "mm"/"yeah" or echo) no longer stops the agent; the
        // server sends barge_in once real words are transcribed.
        eventLine(`Caller speech detected · ${msg.elapsed_ms} ms`);
      } else if (msg.type === "barge_in") {
        stopPlayback(); activePlaybackId = null; activeAssistantBubble = null; eventLine("Caller interrupted the agent");
      } else if (msg.type === "backchannel_ignored") {
        eventLine(`Backchannel while agent speaking: “${msg.text}”`);
      } else if (msg.type === "turn_latency") turnLatency(msg);
      else if (msg.type === "silence_nudge") eventLine(`Silence nudge ${msg.number}`);
      else if (msg.type === "audio_start") { activePlaybackId = msg.playback_id; eventLine("Agent audio started"); }
      else if (msg.type === "audio_end") {
        eventLine("Agent audio finished");
        const playbackId = msg.playback_id;
        const waitMs = context ? Math.max(0, (nextPlayback - context.currentTime) * 1000) + 30 : 0;
        setTimeout(() => {
          if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({type:"playback_finished",playback_id:playbackId}));
        }, waitMs);
      }
      else if (msg.type === "error") eventLine(`Error: ${msg.message}`);
      else if (msg.type === "state") eventLine("Waiting for caller response");
      else if (msg.type === "call_closed") {
        callEnded = true;
        eventLine(`Call closed · ${msg.reason.replaceAll("_", " ")}`);
        showOutcome(msg.outcome);
        stopCall("Call ended · disconnected");
      }
    };
    socket.onclose = (event) => {
      if (callEnded) return;  // already cleaned up, keep the label that says why
      if (event.code === 1000) cleanup("Call ended · disconnected", "ended");
      else cleanup(`Connection lost${event.code ? ` (${event.code})` : ""}`, "lost");
    };
    socket.onerror = () => eventLine("WebSocket error");
    setStatus("connecting", "Connecting…");
  } catch (error) {
    cleanup("Could not start", "lost");
    $("mic-hint").textContent = error.message;
  }
}
function cleanup(label = "Disconnected", state = "ended") {
  stopPlayback();
  if (processor) { processor.disconnect(); processor = null; }
  if (stream) { stream.getTracks().forEach(track => track.stop()); stream = null; }
  if (context) { context.close(); context = null; }
  startButton.disabled = false;
  stopButton.disabled = true;
  setStatus(state, label);
}
function stopCall(label = "Call ended · disconnected") {
  callEnded = true;
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({type:"stop"}));
  socket?.close(1000);
  cleanup(label, "ended");
}
startButton.addEventListener("click", startCall);
stopButton.addEventListener("click", () => stopCall("Call ended by you · disconnected"));
