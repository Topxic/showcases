// Launches the web demos in headless Chromium, at desktop and phone size, and fails if one crashes or draws nothing, for
// example because a shader is missing from its bundle.
// Usage: node run.mjs [build dir] [app...]   (default ../../build/web-release and the three demos
// on the portfolio site; smoke3d needs minutes per frame on a software GPU)
// Writes what each demo showed to <build dir>/launch-test/<app>-<screen>.png.
import { createServer } from 'node:http';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const here = fileURLToPath(new URL('.', import.meta.url));
const dir = resolve(process.argv[2] ?? join(here, '..', '..', 'build', 'web-release'));
const apps = process.argv.length > 3 ? process.argv.slice(3) : ['smoke2d', 'cloud', 'pathtracer'];

const FRAMES = 2; // every pass has run by then; a software GPU needs seconds per frame
const TIMEOUT = 120_000;
const SCREENS = {
  // The scene window starts at x = 330 (plr::ui::beginSceneViewport); stay clear of its frame.
  desktop: { width: 900, height: 510, scene: { x: 350, y: 50, width: 530, height: 430 } },
  // Everything is scene, except the hint at the top and the Settings button at the bottom.
  phone: { width: 270, height: 480, scene: { x: 5, y: 120, width: 260, height: 280 } },
};

// Software WebGPU. Drawing to a canvas also needs Chromium's own compositor on Vulkan; without
// these flags the device is lost on the first frame.
const args = [
  '--enable-unsafe-webgpu',
  '--use-webgpu-adapter=swiftshader',
  '--enable-features=Vulkan',
  '--use-vulkan=swiftshader',
  '--use-angle=swiftshader',
];

const types = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm' };
const server = createServer(async (req, res) => {
  const path = normalize(decodeURIComponent(new URL(req.url, 'http://x').pathname)).replace(/^([/\\])+/, '');
  try {
    const body = await readFile(join(dir, path));
    res.writeHead(200, { 'Content-Type': types[extname(path)] ?? 'application/octet-stream' });
    res.end(body);
  } catch {
    res.writeHead(404).end();
  }
});
await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
const origin = `http://127.0.0.1:${server.address().port}`;

/** Runs in the page before the demo: counts frames and keeps the canvas texture readable. */
function hookCanvas(frames) {
  const proto = globalThis.GPUCanvasContext?.prototype;
  if (!proto) return;
  const { configure, getCurrentTexture } = proto;
  let device;
  let count = 0;
  proto.configure = function (config) {
    device = config.device;
    const usage = config.usage ?? GPUTextureUsage.RENDER_ATTACHMENT;
    return configure.call(this, { ...config, usage: usage | GPUTextureUsage.COPY_SRC });
  };
  proto.getCurrentTexture = function () {
    const texture = getCurrentTexture.call(this);
    // A microtask runs after the demo's frame callback has submitted its work.
    if (++count === frames) queueMicrotask(() => (globalThis.launchShot = read(texture)));
    return texture;
  };
  async function read(texture) {
    const { width, height } = texture;
    const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
    const buffer = device.createBuffer({
      size: bytesPerRow * height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [width, height]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const source = new Uint8Array(buffer.getMappedRange());
    const image = new ImageData(width, height);
    const [r, b] = texture.format.startsWith('bgra') ? [2, 0] : [0, 2];
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const from = y * bytesPerRow + x * 4;
        image.data.set([source[from + r], source[from + 1], source[from + b], 255], (y * width + x) * 4);
      }
    }
    return image;
  }
}

/** Waits for the readback; returns a PNG and how many different colours the scene area shows. */
async function readScene(scene) {
  const image = await globalThis.launchShot;
  const colours = new Set();
  for (let y = scene.y; y < scene.y + scene.height; y++) {
    for (let x = scene.x; x < scene.x + scene.width; x++) {
      const i = (y * image.width + x) * 4;
      colours.add((image.data[i] << 16) | (image.data[i + 1] << 8) | image.data[i + 2]);
    }
  }
  const canvas = document.createElement('canvas');
  canvas.width = image.width;
  canvas.height = image.height;
  canvas.getContext('2d').putImageData(image, 0, 0);
  return { colours: colours.size, png: canvas.toDataURL('image/png').split(',')[1] };
}

async function launch(browser, app, screen) {
  const { width, height, scene } = SCREENS[screen];
  const page = await browser.newPage({ viewport: { width, height } });
  const errors = [];
  let crashed;
  const crash = new Promise((_, fail) => (crashed = fail));
  crash.catch(() => {});
  page.on('pageerror', (e) => crashed(new Error(e.message)));
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  try {
    await page.addInitScript(hookCanvas, FRAMES);
    const response = await page.goto(`${origin}/${app}.html`);
    if (!response.ok()) throw new Error(`no ${app}.html in ${dir}; build it with the web-release preset`);
    await Promise.race([crash, page.waitForFunction(() => globalThis.launchShot, null, { timeout: TIMEOUT })]);
    const { colours, png } = await Promise.race([crash, page.evaluate(readScene, scene)]);
    await writeFile(join(dir, 'launch-test', `${app}-${screen}.png`), Buffer.from(png, 'base64'));
    // Two are enough: this early, smoke2d shows only its obstacles on the background.
    if (colours < 2) throw new Error('the scene is empty');
    if (errors.length) throw new Error('errors in the console');
    return null;
  } catch (e) {
    return [e.message, ...errors].join('\n    ');
  } finally {
    await page.close();
  }
}

await mkdir(join(dir, 'launch-test'), { recursive: true });
const browser = await chromium.launch({ args });
let failed = 0;
for (const [app, screen] of apps.flatMap((a) => Object.keys(SCREENS).map((s) => [a, s]))) {
  const start = Date.now();
  const problem = await launch(browser, app, screen);
  if (problem) failed++;
  console.log(`${problem ? 'FAIL' : 'ok  '} ${app} on ${screen} (${((Date.now() - start) / 1000).toFixed(0)} s)${problem ? `\n    ${problem}` : ''}`);
}
await browser.close();
server.close();
process.exit(failed ? 1 : 0);
