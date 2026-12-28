// This part runs in the thread for audio. It passes on what the microphone
// records, in pieces of 40 ms, and plays what it is given.
registerProcessor("line", class extends AudioWorkletProcessor {
  piece = new Int16Array(960);
  filled = 0;
  waiting = []; // to be played
  played = 0; // of the first of them
  speaking = false;

  constructor() {
    super();
    this.port.onmessage = ({ data }) => {
      if (data === "clear") {
        this.waiting = [];
        this.played = 0;
      } else if (data.byteLength > 1) {
        this.waiting.push(new Int16Array(data));
      }
    };
  }

  process([microphone], [[speaker]]) {
    for (const x of microphone[0] ?? []) {
      this.piece[this.filled++] = Math.max(-1, Math.min(1, x)) * 32767;
      if (this.filled === this.piece.length) {
        this.port.postMessage(this.piece.slice().buffer);
        this.filled = 0;
      }
    }
    let i = 0;
    while (i < speaker.length && this.waiting.length > 0) {
      speaker[i++] = this.waiting[0][this.played++] / 32768;
      if (this.played === this.waiting[0].length) {
        this.waiting.shift();
        this.played = 0;
      }
    }
    if (this.speaking !== i > 0) {
      this.speaking = i > 0;
      this.port.postMessage({ speaking: this.speaking });
    }
    return true;
  }
});
