// Reads videos without the browser's own player: for HEVC, which phones record and many desktop browsers cannot show. The build
// bundles this file with Mediabunny (reads the file) and hevc.js (an HEVC decoder in WebAssembly). It is loaded only when needed.
import { ALL_FORMATS, BlobSource, Input, VideoSampleSink } from 'mediabunny';
import { registerHevcDecoder } from '@hevcjs/mediabunny-plugin';

const NAMES = { avc: 'H.264', hevc: 'HEVC (H.265)', av1: 'AV1', vp8: 'VP8', vp9: 'VP9' };

/** Same interface as the Reader in frames.js. The times to jump to must be known from the start and be asked for in order. */
export class Decoder {
  stalls = 0;
  constructor(file) {
    this.input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });
  }

  async open() {
    await registerHevcDecoder();
    const track = await this.input.getPrimaryVideoTrack().catch(() => null);
    if (!track) throw new Error('This file has no video that this page can read.');
    const codec = await track.getCodec();
    if (!(await track.canDecode())) {
      const name = NAMES[codec] ?? (await track.getCodecParameterString());
      throw new Error(`This browser cannot read this kind of video${name ? ` (${name})` : ''}. Try another browser, or convert the video to an MP4 with H.264.`);
    }
    this.track = track;
    this.codec = NAMES[codec] ?? codec;
    this.width = await track.getDisplayWidth();
    this.height = await track.getDisplayHeight();
    this.start = await track.getFirstTimestamp();
    this.duration = (await track.computeDuration()) - this.start;
  }

  plan(times) {
    this.times = times[Symbol.iterator]();
    this.samples = new VideoSampleSink(this.track).samplesAtTimestamps(times.map((time) => time + this.start));
  }

  /** Decodes up to one of the planned times. False if there is no picture. */
  async jump(time) {
    let next;
    do {
      this.sample?.close();
      next = this.times.next();
      this.sample = (await this.samples.next()).value;
    } while (!next.done && next.value < time); // passes over times that nobody asked for
    if (!this.sample) this.stalls++;
    return Boolean(this.sample);
  }

  draw(context, width, height) {
    this.sample.draw(context, 0, 0, width, height);
  }

  close() {
    this.sample?.close();
    this.samples?.return().catch(() => {}); // stops the decoder
    this.input.dispose();
  }
}
