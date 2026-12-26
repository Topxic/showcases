// Makes a splat from a visitor's video, on their device: picks sharp frames, finds the cameras with COLMAP
// and hands both to the trainer in the app (main.cpp). The app loads this file only where it can train.
import { defaultWorkers, extractFeatures, reconstruct, sequentialPairs, SiftMatcher, toColmapBinary } from './colmap/dist/index.js';
import { pickFrames } from './frames.js';

const phone = matchMedia('(hover: none) and (pointer: coarse)').matches;
const query = new URLSearchParams(location.search);
const { Module } = globalThis;

// frames: photos taken from the video. cameraSize, trainSize: their longer side, in pixels.
const QUALITY = {
  low: { frames: 80, cameraSize: 1280, trainSize: 640, gaussians: 60_000, steps: 3000, degree: 1, half: 0.5 },
  medium: { frames: 100, cameraSize: 1280, trainSize: 800, gaussians: 120_000, steps: 5000, degree: 2, half: 0.5 },
  high: { frames: 120, cameraSize: 1280, trainSize: 960, gaussians: 200_000, steps: 7000, degree: 2, half: 0.7 },
};
// Safari does not say how much memory there is, and each worker needs a lot.
const WORKERS = phone ? Math.min(navigator.deviceMemory >= 6 ? 4 : 2, defaultWorkers()) : defaultWorkers();
const PAIRS_AT_ONCE = phone ? 8 : 48; // longer pieces of GPU work freeze a phone
const FEWEST_CAMERAS = 8;
const RUNNING = 'splat-make-running';
const STAGES = ['Reading the video', 'Finding details', 'Comparing the frames', 'Finding the cameras', 'Training'];

const style = document.createElement('link');
style.rel = 'stylesheet';
style.href = new URL('style.css', import.meta.url);
document.head.append(style);

const root = document.createElement('div');
root.id = 'make';
root.innerHTML = `
  <button type="button" class="main open">Make one from your video</button>
  <section class="start" hidden>
    <h2>Make a splat from your video</h2>
    <p>Film something that stands still for 20 to 40 seconds. Walk slowly around it, keep it in the middle, and use good light.</p>
    <p class="quiet">The video stays on this device. It takes some minutes; keep this page open and in front.</p>
    <p class="bad last" role="alert" hidden></p>
    <div class="row">
      <label class="pick main film">Film now<input type="file" accept="video/*" capture="environment"></label>
      <label class="pick choose">Choose a video<input type="file" accept="video/*"></label>
      <button type="button" class="close">Close</button>
    </div>
    <div class="row"><label>Quality
      <select>
        <option value="low">Low, the fastest</option>
        <option value="medium">Medium</option>
        <option value="high">High</option>
      </select></label></div>
  </section>
  <section class="work" hidden>
    <p class="stage" role="status"></p>
    <progress max="1" value="0"></progress>
    <p class="quiet detail"></p>
    <div class="row"><button type="button" class="enough" hidden>Finish now</button><button type="button" class="cancel">Cancel</button></div>
  </section>
  <section class="done" hidden>
    <p class="summary" role="status"></p>
    <div class="row"><button type="button" class="main download">Download</button><button type="button" class="another">Another video</button><button type="button" class="close">Close</button></div>
  </section>
  <section class="report" hidden><button type="button" class="copy">Copy the report</button><details><summary>Show it</summary><pre></pre></details></section>`;
document.body.append(root);
const $ = (selector) => root.querySelector(selector);
// The app listens to the whole page.
for (const type of ['keydown', 'pointerdown', 'mousedown', 'touchstart', 'wheel'])
  root.addEventListener(type, (e) => e.stopPropagation());

$('.film').hidden = !phone; // desktops have no camera app to open
$('.choose').classList.toggle('main', !phone);
$('select').value = phone ? 'low' : 'medium';

function show(part) {
  for (const name of ['open', 'start', 'work', 'done']) $(`.${name}`).hidden = name !== part;
}

function fail(message) {
  $('.last').textContent = message;
  $('.last').hidden = !message;
  show('start');
}

const minutes = (seconds) => (seconds < 90 ? `${Math.max(10, 10 * Math.round(seconds / 10))} s` : `${Math.round(seconds / 60)} min`);
const cancelled = () => new DOMException('cancelled', 'AbortError');

/** Resolves when the browser has drawn, so that a text shows before long work begins. */
const drawn = () => new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve)));

let current = 0;
function stage(index, done = 0, total = 0, detail = '') {
  if (index !== current || done === 0) localStorage.setItem(RUNNING, STAGES[index]);
  current = index;
  $('.stage').textContent = `Step ${index + 1} of ${STAGES.length}: ${STAGES[index]}`;
  $('.detail').textContent = detail || (total ? `${done} of ${total}` : '');
  if (total) $('progress').value = done / total;
  else $('progress').removeAttribute('value');
}

async function findCameras(video, signal, report) {
  stage(1, 0, video.frames.length);
  let start = performance.now();
  const time = () => `${((performance.now() - start) / 1000).toFixed(1)} s`;
  const features = await extractFeatures(video.frames, { workers: WORKERS, signal, onProgress: (d, n) => stage(1, d, n) });
  report.push(`Details: ${time()}, ${WORKERS} workers`);

  // The end of the video may meet its beginning, so the two are compared as well.
  const pairs = sequentialPairs(video.frames.length, { window: 8, loop: true });
  stage(2, 0, pairs.length);
  start = performance.now();
  const matcher = await SiftMatcher.create();
  let matches;
  try {
    matches = await matcher.match(features.map((f) => f.descriptors), pairs, {
      batch: PAIRS_AT_ONCE,
      onProgress: (d, n) => {
        if (signal.aborted) throw cancelled();
        stage(2, d, n);
      },
    });
  } finally {
    matcher.destroy();
  }
  report.push(`Comparing: ${time()}`);

  stage(3);
  start = performance.now();
  const model = await reconstruct(video.frames.map((f) => f.name), features, matches, { signal });
  const found = model.images.filter((i) => i.registered);
  report.push(`Cameras: ${found.length} of ${video.frames.length} in ${time()}, ${model.points.length} points`);
  if (found.length < FEWEST_CAMERAS || model.points.length < 100)
    throw new Error('The cameras could not be found. Film more slowly, in better light, and something with more texture.');
  return { files: toColmapBinary(model, features), names: new Set(found.map((i) => i.name)) };
}

/** Copies the photos, smaller, and COLMAP's files into the app's memory. */
async function handOver(video, cameras, longSide) {
  const shrink = Math.min(1, longSide / Math.max(video.width, video.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(video.width * shrink);
  canvas.height = Math.round(video.height * shrink);
  const context = canvas.getContext('2d', { willReadFrequently: true });
  context.imageSmoothingQuality = 'high';
  const bytes = canvas.width * canvas.height * 4;
  const room = Module._malloc(bytes);
  for (const frame of video.frames) {
    if (!cameras.names.has(frame.name)) continue;
    const bitmap = await createImageBitmap(frame.data);
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    Module.HEAPU8.set(context.getImageData(0, 0, canvas.width, canvas.height).data, room);
    Module.ccall('splat_picture', null, ['string', 'number', 'number', 'number'], [frame.name, canvas.width, canvas.height, room]);
  }
  Module._free(room);
  Module.FS.mkdirTree('/video');
  for (const [name, data] of Object.entries(cameras.files)) Module.FS.writeFile(`/video/${name}`, data);
  return `${canvas.width}x${canvas.height}`;
}

/** Follows the training until it is over. */
function trained(steps, signal) {
  const start = performance.now();
  return new Promise((resolve, reject) => {
    const timer = setInterval(() => {
      const end = (action, value) => {
        clearInterval(timer);
        action(value);
      };
      if (signal.aborted) return end(reject, cancelled());
      const done = Module._splat_steps();
      const seconds = (performance.now() - start) / 1000;
      if (Module._splat_finished()) return end(resolve, { done, seconds });
      const left = done >= 100 ? `, about ${minutes((seconds / done) * (steps - done))} left` : '';
      stage(4, done, steps, `${done} of ${steps}${left}. Drag to look around.`);
    }, 250);
  });
}

/** How long each part of a training step takes, for the report. */
async function partTimes() {
  const parts = ['project', 'pairs', 'sort', 'render', 'compare', 'slopes', 'update'];
  const last = performance.now() + 20_000;
  Module._splat_measure();
  while (!Module._splat_measured(parts.length - 1) && performance.now() < last) await new Promise((ok) => setTimeout(ok, 100));
  const upTo = parts.map((_, i) => 1000 * Module._splat_measured(i));
  return `Parts of a step in ms: ${parts.map((name, i) => `${name} ${(upTo[i] - (upTo[i - 1] ?? 0)).toFixed(1)}`).join(', ')}`;
}

/**
 * What a visitor would lose by leaving now, or null. The browser asks before it leaves the page; the portfolio site, which
 * shows the demo in a frame, reads `plrUnsaved` and asks before it closes the frame.
 */
function unsaved(what) {
  window.plrUnsaved = what;
}
addEventListener('beforeunload', (e) => {
  if (window.plrUnsaved) e.preventDefault();
});

let abort;
async function run(file) {
  const quality = { ...QUALITY[$('select').value] };
  // For tests: ?frames=, ?steps= and so on replace single numbers.
  for (const key of Object.keys(quality)) quality[key] = Number(query.get(key)) || quality[key];
  abort = new AbortController();
  const { signal } = abort;
  const report = [navigator.userAgent, `Quality: ${$('select').value}, ${JSON.stringify(quality)}`];
  const begin = performance.now();
  $('.enough').hidden = $('.report').hidden = true;
  show('work');
  unsaved('Your splat is not finished yet.');
  stage(0);
  Module._splat_pause(1);
  let lock;
  let message;
  try {
    lock = await navigator.wakeLock?.request('screen').catch(() => undefined);
    const video = await pickFrames(file, quality.frames, quality.cameraSize, (d, n) => {
      if (signal.aborted) throw cancelled();
      stage(0, d, n);
    });
    report.push(`Video: ${video.duration.toFixed(1)} s, ${video.source}, ${video.frames.length} frames, ${video.stalls ?? 0} stalls, read in ${((performance.now() - begin) / 1000).toFixed(1)} s`);
    const cameras = await findCameras(video, signal, report);
    stage(4, 0, 0, 'Getting ready');
    await drawn();
    const size = await handOver(video, cameras, quality.trainSize);
    if (signal.aborted) throw cancelled();
    Module.ccall('splat_train', null, ['string', 'number', 'number', 'number', 'number'],
      ['/video', quality.steps, quality.gaussians, quality.degree, quality.half]);
    Module._splat_pause(0);
    $('.enough').hidden = false;
    const { done, seconds } = await trained(quality.steps, signal);
    const total = (performance.now() - begin) / 1000;
    report.push(
      `Training: ${done} steps at ${size} in ${seconds.toFixed(1)} s, ${(done / seconds).toFixed(1)} a second, ${Module._splat_count()} Gaussians`,
      `Total: ${total.toFixed(1)} s, file ${(Module._splat_file_size() / 1e6).toFixed(2)} MB`,
    );
    if (query.has('report')) report.push(await partTimes());
    const mb = (bytes) => (bytes / 1e6).toFixed(1);
    const [small, plain] = [Module._splat_file_size(), Module._splat_plain_size()];
    $('.summary').textContent = `Your splat is ready. It took ${minutes(total)}. The file has ${mb(small)} MB instead of ${mb(plain)} MB without compression.`;
    show('done');
    unsaved('You have not downloaded your splat.');
  } catch (e) {
    unsaved(null);
    message = e.name === 'AbortError' ? '' : e.message;
    if (message) report.push(`Failed during "${STAGES[current]}": ${message}`);
    fail(message);
  } finally {
    Module._splat_pause(0);
    localStorage.removeItem(RUNNING);
    lock?.release();
    if (query.has('report')) {
      $('pre').textContent = report.join('\n');
      $('.report').hidden = message === '';
    }
  }
}

for (const input of root.querySelectorAll('input'))
  input.addEventListener('change', () => {
    const [file] = input.files;
    input.value = '';
    if (file) run(file);
  });
$('.open').addEventListener('click', () => show(Module._splat_file_size() > 0 ? 'done' : 'start'));
for (const button of root.querySelectorAll('.close')) button.addEventListener('click', () => show('open'));
$('.another').addEventListener('click', () => fail(''));
$('.cancel').addEventListener('click', () => {
  abort.abort();
  Module._splat_cancel();
});
$('.enough').addEventListener('click', () => {
  Module._splat_finish_now();
  $('.enough').hidden = true;
});
$('.download').addEventListener('click', () => {
  const at = Module._splat_file();
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([Module.HEAPU8.slice(at, at + Module._splat_file_size())]));
  link.download = 'splat.spz';
  link.click();
  unsaved(null);
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
});
$('.copy').addEventListener('click', async () => {
  await navigator.clipboard.writeText($('pre').textContent);
  $('.copy').textContent = 'Copied';
});

show('open');
// A phone closes a page that takes too much memory, without an error. The next visit can tell.
const unfinished = localStorage.getItem(RUNNING);
if (unfinished) {
  localStorage.removeItem(RUNNING);
  fail(`The last splat was not finished: the page closed during "${unfinished}". If you did not close it, the browser probably ran out of memory. Close other tabs, or choose a lower quality.`);
}
