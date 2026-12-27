// Picks the sharpest frame of each stretch of a video.

const CANDIDATES = 3; // frames compared per stretch

const PATIENCE = 5000; // ms for one jump in the video
const NEEDED = 0.7; // part of the frames that must be readable

function once(target, event, ms) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`The video did not respond (${event}).`)), ms);
    target.addEventListener(event, () => { clearTimeout(timer); resolve(); }, { once: true });
  });
}

/** Browsers stop videos in pages that are not in front. */
function inFront() {
  if (!document.hidden) return Promise.resolve();
  return new Promise((resolve) => {
    document.addEventListener('visibilitychange', function look() {
      if (document.hidden) return;
      document.removeEventListener('visibilitychange', look);
      resolve();
    });
  });
}

/** A video that can jump to any time. If the decoder gets stuck, it starts over with a new one. */
class Reader {
  stalls = 0;
  constructor(file) {
    this.url = URL.createObjectURL(file);
  }

  async open() {
    this.release();
    const video = (this.video = document.createElement('video'));
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    this.failed = new Promise((_, reject) => {
      video.addEventListener('error', () => reject(new Error('This browser cannot read the video.')), { once: true });
    });
    this.failed.catch(() => {});
    const ready = once(video, 'loadeddata', 20_000);
    video.src = this.url;
    video.load();
    // iPhones decode nothing until the video has played once.
    video.play().then(() => video.pause()).catch(() => {});
    await Promise.race([ready, this.failed]);
    video.pause();
    // The sound can play without the pictures.
    if (!video.videoWidth) throw new Error('This browser cannot read the pictures of the video.');
    this.duration = video.duration;
    this.width = video.videoWidth;
    this.height = video.videoHeight;
  }

  plan() {} // it can jump anywhere

  /** Shows the frame at `time`. False if the video does not get there. */
  async jump(time) {
    for (let attempt = 0; attempt < 2; attempt++) {
      await inFront();
      try {
        if (attempt > 0) await this.open();
        const seeked = once(this.video, 'seeked', PATIENCE);
        this.video.currentTime = time;
        await Promise.race([seeked, this.failed]);
        return true;
      } catch {
        this.stalls++;
        if (document.hidden) attempt--; // not the video's fault
      }
    }
    await this.open().catch(() => {});
    return false;
  }

  draw(context, width, height) {
    context.drawImage(this.video, 0, 0, width, height);
  }

  release() {
    if (!this.video) return;
    this.video.removeAttribute('src');
    this.video.load();
  }

  close() {
    this.release();
    URL.revokeObjectURL(this.url);
  }
}

/** The browser's own player, or a decoder of ours if it cannot read the video. */
async function openVideo(file) {
  let reader = new Reader(file);
  try {
    await reader.open();
    return reader;
  } catch {
    reader.close();
  }
  await inFront();
  const { Decoder } = await import('./decode.js');
  reader = new Decoder(file);
  try {
    await reader.open();
    return reader;
  } catch (e) {
    reader.close();
    throw e;
  }
}

/** Variance of the Laplacian of the brightness, on a small copy to save time: higher is sharper. */
function sharpness(source, small) {
  const { width, height } = small.canvas;
  small.drawImage(source, 0, 0, width, height);
  const context = small;
  const { data } = context.getImageData(0, 0, width, height);
  const luma = new Float32Array(width * height);
  for (let i = 0; i < luma.length; i++) luma[i] = 0.3 * data[4 * i] + 0.59 * data[4 * i + 1] + 0.11 * data[4 * i + 2];
  let sum = 0, squares = 0, n = 0;
  for (let y = 1; y < height - 1; y++)
    for (let x = 1; x < width - 1; x++) {
      const i = y * width + x;
      const l = 4 * luma[i] - luma[i - 1] - luma[i + 1] - luma[i - width] - luma[i + width];
      sum += l; squares += l * l; n++;
    }
  return squares / n - (sum / n) ** 2;
}

/** Returns { frames: [{ name, data, sharpness }], width, height, duration, source, stalls }. */
export async function pickFrames(file, count, longSide, onProgress) {
  const reader = await openVideo(file);
  try {
    const { duration, width: videoWidth, height: videoHeight } = reader;
    if (!Number.isFinite(duration) || duration < 2) throw new Error('The video is too short.');

    const scale = Math.min(1, longSide / Math.max(videoWidth, videoHeight));
    const width = Math.round(videoWidth * scale), height = Math.round(videoHeight * scale);
    const canvas = document.createElement('canvas'), best = document.createElement('canvas');
    canvas.width = best.width = width;
    canvas.height = best.height = height;
    const context = canvas.getContext('2d');
    const keep = best.getContext('2d');
    const smallCanvas = document.createElement('canvas');
    const shrink = Math.min(1, 480 / Math.max(width, height));
    smallCanvas.width = Math.round(width * shrink);
    smallCanvas.height = Math.round(height * shrink);
    const small = smallCanvas.getContext('2d', { willReadFrequently: true });

    const frames = [];
    const total = count * CANDIDATES;
    const times = Array.from({ length: total }, (_, k) => Math.min((duration * (k + 0.5)) / total, duration - 0.05));
    reader.plan(times);
    const source = `${videoWidth}x${videoHeight}, ${file.type || 'unknown type'}, ${(file.size / 1e6).toFixed(0)} MB${reader.codec ? `, own decoder for ${reader.codec}` : ''}`;
    let missing = 0, inARow = 0;
    for (let i = 0; i < count; i++) {
      let top = -1;
      for (let c = 0; c < CANDIDATES; c++) {
        // After a failure the stretch has to do with what it has.
        if (!(await reader.jump(times[i * CANDIDATES + c]))) break;
        reader.draw(context, width, height);
        const s = sharpness(canvas, small);
        if (s > top) { top = s; keep.drawImage(canvas, 0, 0); }
        onProgress(i * CANDIDATES + c + 1, total);
      }
      if (top < 0) {
        if (++missing > (1 - NEEDED) * count || ++inARow === 5)
          throw new Error(`The video stopped responding at ${((duration * i) / count).toFixed(1)} of ${duration.toFixed(1)} s (${source}, ${reader.stalls} stalls).`);
        continue;
      }
      inARow = 0;
      const data = await new Promise((resolve) => best.toBlob(resolve, 'image/jpeg', 0.95));
      if (!data) throw new Error('A frame could not be stored.');
      frames.push({ name: `${String(i).padStart(4, '0')}.jpg`, data, sharpness: top });
    }
    return { frames, width, height, duration, source, stalls: reader.stalls };
  } finally {
    reader.close();
  }
}
