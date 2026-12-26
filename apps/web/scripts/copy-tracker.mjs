// The site serves the camera tracker itself, so that no other server learns who uses it. Only its program is copied here;
// the two models next to it are Google's, from https://ai.google.dev/edge/mediapipe (Apache License 2.0).
// Stay on tasks-vision 0.10.21 or check first: newer versions report their use to Google.
import { cpSync, mkdirSync } from "node:fs";

const from = "node_modules/@mediapipe/tasks-vision/wasm";
const to = "public/track/wasm";
mkdirSync(to, { recursive: true });
for (const file of ["vision_wasm_internal.js", "vision_wasm_internal.wasm"]) cpSync(`${from}/${file}`, `${to}/${file}`);
