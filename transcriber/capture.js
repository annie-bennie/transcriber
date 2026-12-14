// A separate mono track for each source. End on pauses when possible and flush the tail.
class SpeechCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.quick = options?.processorOptions?.quick;
    this.buffer = new Int16Array(sampleRate * (this.quick ? 8 : 12));
    this.used = 0;
    this.quiet = 0;
    this.start = 0;
    this.peak = 0;
    this.meterFrames = 0;
    this.stopped = false;
    this.paused = false;
    this.skipped = 0;
    this.previewFrames = 0;
    this.speechFrames = 0;
    this.port.onmessage = ({data}) => {
      if (data.interval) { this.previewFrames = sampleRate * data.interval; return; }
      if (typeof data.pause === 'boolean') {
        this.paused = data.pause;
        if (this.paused) {
          this.flush();
          this.peak = this.meterFrames = 0;
          this.port.postMessage({peak:0});
        }
        return;
      }
      this.stopped = true;
      this.flush();
      this.port.postMessage({stopped:true});
    };
  }
  flush() {
    if (!this.used) return;
    const pcm = this.buffer.slice(0, this.used);
    this.port.postMessage({pcm, ms:Math.round(1000 * this.start / sampleRate)}, [pcm.buffer]);
    this.used = this.quiet = this.speechFrames = 0;
  }
  process(inputs, outputs) {
    if (this.stopped) return false;
    if (this.paused) {
      this.skipped += outputs[0][0].length;
      return true;
    }
    const channel = inputs[0][0];
    if (!channel) return true;
    for (let i = 0; i < channel.length; i++) {
      if (!this.used) this.start = currentFrame - this.skipped + i;
      const v = Math.max(-1, Math.min(1, channel[i]));
      this.peak = Math.max(this.peak, Math.abs(v));
      this.buffer[this.used++] = Math.round(v * 32767);
      this.quiet = Math.abs(v) < .008 ? this.quiet + 1 : 0;
      if (this.previewFrames && Math.abs(v) >= .008) this.speechFrames++;
      const pause = this.quick
        ? (this.used >= sampleRate * 3 && this.quiet >= sampleRate * .24) ||
          (this.used >= sampleRate * 5.5 && this.quiet >= sampleRate * .12)
        : this.used >= sampleRate * 4 && this.quiet >= sampleRate * .35;
      if (this.used === this.buffer.length || pause) this.flush();
      else if (this.previewFrames && this.used % this.previewFrames === 0) {
        if (this.speechFrames >= sampleRate * .05) {
          const pcm = this.buffer.slice(0, this.used);
          this.port.postMessage({preview:true, pcm, ms:Math.round(1000 * this.start / sampleRate)}, [pcm.buffer]);
        }
        this.speechFrames = 0;
      }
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
