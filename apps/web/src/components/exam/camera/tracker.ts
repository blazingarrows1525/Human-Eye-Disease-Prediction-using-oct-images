import type { FaceLandmarkerOptions, NormalizedLandmark, PoseLandmarkerOptions } from "@mediapipe/tasks-vision";
import { eyeSpan } from "@/lib/sight/gauge";
import type { Body } from "@/lib/sight/pose";

/** Everything here runs in the browser. No picture is stored or sent anywhere. */

type Vision = typeof import("@mediapipe/tasks-vision");
type Files = Parameters<Vision["FaceLandmarker"]["createFromOptions"]>[0];
type Options = FaceLandmarkerOptions & PoseLandmarkerOptions;

const HOME = "/track";
const [NOSE, SHOULDER, ELBOW, WRIST, HIP] = [0, 11, 13, 15, 23];
/** How sure the tracker has to be that it sees a joint. */
const SURE = 0.5;

export async function openCamera(): Promise<HTMLVideoElement> {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
  });
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;
  await video.play();
  return video;
}

export function closeCamera(video: HTMLVideoElement) {
  (video.srcObject as MediaStream | null)?.getTracks().forEach((track) => track.stop());
  video.srcObject = null;
}

/** Runs `look` on the camera's picture every so often, until the signal says stop. */
function follow(video: HTMLVideoElement, every: number, signal: AbortSignal, look: (now: number) => void) {
  let last = -Infinity;
  let frame = requestAnimationFrame(function step(now) {
    if (now - last >= every && video.readyState >= 2) {
      last = now;
      look(now);
    }
    frame = requestAnimationFrame(step);
  });
  signal.addEventListener("abort", () => cancelAnimationFrame(frame), { once: true });
}

/** On the processor, because a page that also draws can wait long for the graphics card, and some computers have none. */
async function load<Tracker>(model: string, create: (vision: Vision, files: Files, options: Options) => Promise<Tracker>): Promise<Tracker> {
  const vision = await import("@mediapipe/tasks-vision");
  const files = await vision.FilesetResolver.forVisionTasks(`${HOME}/wasm`);
  return create(vision, files, { baseOptions: { modelAssetPath: `${HOME}/${model}`, delegate: "CPU" }, runningMode: "VIDEO" });
}

/** Reports how far apart both eyes are in the picture, five times a second. */
export async function watchEyes(video: HTMLVideoElement, signal: AbortSignal, onSee: (span: number | null, now: number) => void) {
  const tracker = await load("face_landmarker.task", (vision, files, options) => vision.FaceLandmarker.createFromOptions(files, options));
  if (signal.aborted) return tracker.close();
  follow(video, 200, signal, (now) => onSee(eyeSpan(tracker.detectForVideo(video, now).faceLandmarks[0], video.videoWidth, video.videoHeight), now));
  signal.addEventListener("abort", () => tracker.close(), { once: true });
}

/** Reports where somebody's arms are, about fifteen times a second. */
export async function watchArms(video: HTMLVideoElement, signal: AbortSignal, onSee: (body: Body | null, now: number) => void) {
  const tracker = await load("pose_landmarker_lite.task", (vision, files, options) => vision.PoseLandmarker.createFromOptions(files, options));
  if (signal.aborted) return tracker.close();
  follow(video, 66, signal, (now) => onSee(readBody(tracker.detectForVideo(video, now).landmarks[0], video.videoWidth / video.videoHeight), now));
  signal.addEventListener("abort", () => tracker.close(), { once: true });
}

function readBody(points: NormalizedLandmark[] | undefined, shape: number): Body | null {
  if (!points) return null;
  const at = (i: number) => ({ x: points[i].x * shape, y: points[i].y });
  // The person's left is odd, and their right is one more.
  const arm = (right: 0 | 1) => {
    const [shoulder, elbow, wrist] = [SHOULDER, ELBOW, WRIST].map((i) => i + right);
    // A hand outside the picture is guesswork. An arm of no length points nowhere.
    const seen = points[wrist].visibility > SURE && points[elbow].visibility > SURE;
    return { shoulder: at(shoulder), elbow: at(elbow), wrist: at(seen ? wrist : elbow) };
  };
  if (points[SHOULDER].visibility < SURE || points[SHOULDER + 1].visibility < SURE) return null;
  const between = (i: number) => ({ x: (at(i).x + at(i + 1).x) / 2, y: (at(i).y + at(i + 1).y) / 2 });
  const [top, bottom] = [between(SHOULDER), between(HIP)];
  const hips = points[HIP].visibility > SURE && points[HIP + 1].visibility > SURE;
  return { nose: at(NOSE), left: arm(0), right: arm(1), torso: hips ? Math.hypot(top.x - bottom.x, top.y - bottom.y) : null };
}
