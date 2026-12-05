// A separate mono track for each source. End on pauses when possible and flush the tail.
class SpeechCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Int16Array(sampleRate * 12);
    this.used = 0;
    this.quiet = 0;
    this.start = 0;
    this.peak = 0;
    this.meterFrames = 0;
    this.stopped = false;
    this.port.onmessage = () => {
      this.stopped = true;
      this.flush();
      this.port.postMessage({stopped:true});
    };
  }
  flush() {
    if (!this.used) return;
    const pcm = this.buffer.slice(0, this.used);
    this.port.postMessage({pcm, ms:Math.round(1000 * this.start / sampleRate)}, [pcm.buffer]);
    this.used = this.quiet = 0;
  }
  process(inputs) {
    if (this.stopped) return false;
    const channel = inputs[0][0];
    if (!channel) return true;
    for (let i = 0; i < channel.length; i++) {
      if (!this.used) this.start = currentFrame + i;
      const v = Math.max(-1, Math.min(1, channel[i]));
      this.peak = Math.max(this.peak, Math.abs(v));
      this.buffer[this.used++] = Math.round(v * 32767);
      this.quiet = Math.abs(v) < .008 ? this.quiet + 1 : 0;
      if (this.used === this.buffer.length ||
          (this.used >= sampleRate * 4 && this.quiet >= sampleRate * .35)) this.flush();
    }
    this.meterFrames += channel.length;
    if (this.meterFrames >= sampleRate / 2) {
      this.port.postMessage({peak:this.peak});
      this.peak = this.meterFrames = 0;
    }
    return true;
  }
}
registerProcessor('speech-capture', SpeechCapture);
