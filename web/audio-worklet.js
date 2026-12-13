class Pcm16Downsampler extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.samples = [];
    this.position = 0;
    this.frame = [];
  }
  process(inputs, outputs) {
    const output = outputs[0];
    if (output && output[0]) output[0].fill(0);
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;
    for (const value of channel) this.samples.push(value);
    while (this.position + 1 < this.samples.length) {
      const index = Math.floor(this.position);
      const fraction = this.position - index;
      const value = this.samples[index] * (1 - fraction) + this.samples[index + 1] * fraction;
      this.frame.push(Math.max(-1, Math.min(1, value)));
      this.position += this.ratio;
      if (this.frame.length === 320) {
        const pcm = new Int16Array(320);
        for (let i = 0; i < 320; i++) pcm[i] = this.frame[i] < 0 ? this.frame[i] * 32768 : this.frame[i] * 32767;
        this.port.postMessage(pcm.buffer, [pcm.buffer]);
        this.frame = [];
      }
    }
    const consumed = Math.floor(this.position);
    if (consumed > 0) {
      this.samples.splice(0, consumed);
      this.position -= consumed;
    }
    return true;
  }
}
registerProcessor("pcm16-downsampler", Pcm16Downsampler);
