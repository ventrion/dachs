const $ = (id) => document.getElementById(id);
let hangUp; // while there is a call
let draft; // what is still being understood

async function call() {
  $("talk").replaceChildren();
  $("state").textContent = "Calling …";
  draft = undefined;
  let microphone, audio, socket, over = false;
  const release = () => {
    microphone?.getTracks().forEach((t) => t.stop());
    audio?.close();
    socket?.close(1000);
  };
  const end = (text) => {
    if (over) return;
    over = true;
    hangUp = undefined;
    release();
    $("state").textContent = text;
    $("call").textContent = "Call";
    $("call").classList.remove("calling");
    $("write").hidden = true;
  };
  hangUp = () => end("The call has ended.");
  $("call").textContent = "Hang up";
  $("call").classList.add("calling");
  try {
    microphone = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    audio = new AudioContext({ sampleRate: 24000 });
    await audio.audioWorklet.addModule("audio.js");
  } catch (err) {
    return end("The microphone cannot be used: " + err.message);
  }
  if (over) return release(); // they have hung up in the meantime

  const line = new AudioWorkletNode(audio, "line", { outputChannelCount: [1] });
  audio.createMediaStreamSource(microphone).connect(line).connect(audio.destination);
  socket = new WebSocket(new URL("talk", location.href));
  socket.binaryType = "arraybuffer";
  socket.onopen = () => {
    $("state").textContent = "The waiter is listening.";
    $("write").hidden = false;
  };
  socket.onclose = ({ code }) => end(code === 1000 ? "The call has ended." : "The connection was lost.");
  socket.onmessage = ({ data }) => {
    if (data instanceof ArrayBuffer) return line.port.postMessage(data, [data]);
    const m = JSON.parse(data);
    if (m.clear) line.port.postMessage("clear");
    else show(m);
  };
  line.port.onmessage = ({ data }) => {
    if (data instanceof ArrayBuffer) {
      if (socket.readyState === WebSocket.OPEN) socket.send(data);
    } else if (!over) {
      $("state").textContent = data.speaking ? "The waiter is speaking." : "The waiter is listening.";
    }
  };
  $("write").onsubmit = (ev) => {
    ev.preventDefault();
    const text = $("text").value.trim();
    if (!text) return;
    socket.send(JSON.stringify({ text }));
    show({ who: "you", text });
    $("text").value = "";
  };
}

function show({ who, text, draft: isDraft }) {
  let item = who === "you" ? draft : undefined;
  if (!item) {
    if (!text) return;
    item = document.createElement("li");
    $("talk").append(item);
  }
  item.className = isDraft ? who + " draft" : who;
  item.textContent = text;
  if (who === "you") draft = isDraft ? item : undefined;
  item.scrollIntoView({ block: "nearest" });
}

$("call").onclick = () => (hangUp ? hangUp() : call());
