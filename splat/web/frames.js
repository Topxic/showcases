// Picks the sharpest frame of each stretch of a video.

const CANDIDATES = 3; // frames compared per stretch

function once(target, event, ms = 15000) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`The video did not respond (${event}).`)), ms);
    target.addEventListener(event, () => { clearTimeout(timer); resolve(); }, { once: true });
  });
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

/** Returns { frames: [{ name, data, sharpness }], width, height, duration, source }. */
export async function pickFrames(file, count, longSide, onProgress) {
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  const url = URL.createObjectURL(file);
  try {
    const failed = new Promise((_, reject) => {
      video.addEventListener('error', () => reject(new Error('This browser cannot read the video.')), { once: true });
    });
    failed.catch(() => {});
    const ready = once(video, 'loadeddata');
    video.src = url;
    video.load();
    // iPhones decode nothing until the video has played once.
    video.play().then(() => video.pause()).catch(() => {});
    await Promise.race([ready, failed]);
    video.pause();
    const { duration, videoWidth, videoHeight } = video;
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
    for (let i = 0; i < count; i++) {
      let top = -1;
      for (let c = 0; c < CANDIDATES; c++) {
        const time = (duration * (i * CANDIDATES + c + 0.5)) / total;
        const seeked = once(video, 'seeked');
        video.currentTime = Math.min(time, duration - 0.05);
        await Promise.race([seeked, failed]);
        context.drawImage(video, 0, 0, width, height);
        const s = sharpness(canvas, small);
        if (s > top) { top = s; keep.drawImage(canvas, 0, 0); }
        onProgress(i * CANDIDATES + c + 1, total);
      }
      const data = await new Promise((resolve) => best.toBlob(resolve, 'image/jpeg', 0.95));
      if (!data) throw new Error('A frame could not be stored.');
      frames.push({ name: `${String(i).padStart(4, '0')}.jpg`, data, sharpness: top });
    }
    return { frames, width, height, duration, source: `${videoWidth}x${videoHeight}` };
  } finally {
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(url);
  }
}
