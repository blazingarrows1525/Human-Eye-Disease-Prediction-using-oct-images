const VERTEX = `#version 300 es
void main() {
  vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(corner * 2.0 - 1.0, 0.0, 1.0);
}`;

/** Without a vertex shader of its own, the program runs `fragment` once for every pixel of the canvas. */
export function buildProgram(gl: WebGL2RenderingContext, fragment: string, vertex = VERTEX): WebGLProgram | null {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]] as const) {
    const shader = gl.createShader(type);
    if (!shader) return null;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (gl.getProgramParameter(program, gl.LINK_STATUS)) return program;
  if (!gl.isContextLost()) {
    console.error("WebGL:", ...(gl.getAttachedShaders(program) ?? []).map((s) => gl.getShaderInfoLog(s)), gl.getProgramInfoLog(program));
  }
  return null;
}

export function findUniforms<Name extends string>(gl: WebGL2RenderingContext, program: WebGLProgram, names: readonly Name[]) {
  return Object.fromEntries(names.map((name) => [name, gl.getUniformLocation(program, name)])) as Record<Name, WebGLUniformLocation | null>;
}

const MAX_PIXELS = 2_400_000;

interface Stage {
  canvas: HTMLCanvasElement;
  gl: WebGL2RenderingContext;
  /** Fetches what the scene needs, once, when the canvas comes near the screen. */
  load: () => Promise<unknown>;
  /**
   * Times are in milliseconds since the page opened, and in seconds since the last frame. `isNew` tells whether a
   * picture made from these numbers differs from the one on screen, so that a scene at rest costs next to nothing.
   */
  draw: (now: number, dt: number, aspect: number, isNew: (...numbers: number[]) => boolean) => void;
  onFail: () => void;
}

/** Draws a scene while it is near the screen, as sharply as the graphics chip can manage. Returns how to stop. */
export function runStage({ canvas, gl, load, draw, onFail }: Stage): () => void {
  let stopped = false;
  let state: "waiting" | "loading" | "ready" = "waiting";
  let frame = 0;
  let near = false;
  let last = 0;
  let scale = Math.min(window.devicePixelRatio || 1, 1.75);
  let slowFrames = 0;
  let onScreen = "";

  function isNew(...numbers: number[]): boolean {
    const picture = [canvas.width, canvas.height, ...numbers.map((number) => number.toFixed(4))].join();
    if (picture === onScreen) return false;
    onScreen = picture;
    return true;
  }

  function resize(): number {
    const { clientWidth, clientHeight } = canvas;
    const fit = Math.min(scale, Math.sqrt(MAX_PIXELS / Math.max(1, clientWidth * clientHeight)));
    const width = Math.max(2, Math.round(clientWidth * fit));
    const height = Math.max(2, Math.round(clientHeight * fit));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      gl.viewport(0, 0, width, height);
    }
    return clientWidth / Math.max(1, clientHeight);
  }

  function step(now: number) {
    frame = requestAnimationFrame(step);
    const gap = now - last;
    last = now;
    if (!canvas.clientWidth || !canvas.clientHeight) return;
    // Trade sharpness for smoothness on slow graphics chips.
    slowFrames = gap > 26 && gap < 200 ? slowFrames + 1 : Math.max(0, slowFrames - 1);
    if (slowFrames > 24 && scale > 0.7) {
      scale *= 0.8;
      slowFrames = 0;
    }
    const aspect = resize();
    draw(now, Math.min(Math.max(gap, 0) / 1000, 0.1), aspect, isNew);
  }

  function run() {
    cancelAnimationFrame(frame);
    if (stopped || state !== "ready" || !near || document.hidden) return;
    last = performance.now();
    onScreen = "";
    frame = requestAnimationFrame(step);
  }

  function fail(event?: Event) {
    event?.preventDefault();
    if (!stopped) onFail();
  }

  const watcher = new IntersectionObserver(
    ([entry]) => {
      near = entry.isIntersecting;
      if (near && state === "waiting") {
        state = "loading";
        load().then(() => {
          state = "ready";
          run();
        }, () => fail());
      }
      run();
    },
    { rootMargin: "50% 0px" },
  );
  gl.bindVertexArray(gl.createVertexArray());
  watcher.observe(canvas);
  document.addEventListener("visibilitychange", run);
  canvas.addEventListener("webglcontextlost", fail);

  return () => {
    stopped = true;
    cancelAnimationFrame(frame);
    watcher.disconnect();
    document.removeEventListener("visibilitychange", run);
    canvas.removeEventListener("webglcontextlost", fail);
  };
}

export async function loadTexture(gl: WebGL2RenderingContext, url: string): Promise<WebGLTexture> {
  const image = new Image();
  image.src = url;
  await image.decode();
  return makeTexture(gl, image);
}

export function makeTexture(gl: WebGL2RenderingContext, image: HTMLImageElement | HTMLCanvasElement): WebGLTexture {
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return texture;
}
