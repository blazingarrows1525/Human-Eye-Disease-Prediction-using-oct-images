/** Reads an answer from an arm: somebody covers one eye with one hand and points with the other arm. */

interface Joint {
  /** Across and down the camera's picture, in units of the same length. */
  x: number;
  y: number;
}
interface Arm {
  shoulder: Joint;
  elbow: Joint;
  wrist: Joint;
}
/** The person's own left and right. */
export interface Body {
  nose: Joint;
  left: Arm;
  right: Arm;
  /** From the shoulders to the hips, or null when the hips are out of the picture. Turning around doesn't change it. */
  torso: number | null;
}

/** The arm has to stay put this long, in milliseconds, or every swing would be an answer. */
const HOLD = 900;
/** The camera loses people for a moment now and then. */
const GRACE = 250;
/** A slow computer looks only a few times a second. Longer than this without a look, and anything may have happened. */
const BLIND = 1000;

/**
 * Where an arm points, in eighths of a circle that start at the person's right and turn left, like the dial. Straight
 * down is where arms hang, so the lower three directions are never an answer.
 */
export function pointing({ nose, left, right }: Body): number | null {
  const width = Math.hypot(left.shoulder.x - right.shoulder.x, left.shoulder.y - right.shoulder.y);
  const answers = [left, right].flatMap(({ elbow, wrist }) => {
    if (Math.hypot(wrist.x - nose.x, wrist.y - nose.y) < 0.6 * width) return []; // the hand over the eye
    // The camera faces the person, so their right is the picture's left.
    const [across, up] = [elbow.x - wrist.x, elbow.y - wrist.y];
    if (Math.hypot(across, up) < 0.4 * width) return [];
    const eighths = Math.atan2(up, across) / (Math.PI / 4);
    if (eighths < -0.5 && eighths > -3.5) return [];
    return [Math.round(eighths < -3.5 ? 4 : Math.max(0, eighths))];
  });
  return answers.length === 1 || answers[0] === answers[1] ? (answers[0] ?? null) : null;
}

export function startPointer() {
  let towards: number | null = null;
  let since = 0;
  let lastSeen = -Infinity;
  let taken = false;

  return {
    /** Takes what the camera sees now. `held` runs from 0 to 1, and `answer` is set once, when it gets there. */
    see(body: Body | null, now: number): { towards: number | null; held: number; answer: number | null } {
      const direction = body && pointing(body);
      if (direction === null) {
        if (now - lastSeen > GRACE) towards = null;
        return { towards: taken ? null : towards, held: towards === null || taken ? 0 : Math.min(1, (lastSeen - since) / HOLD), answer: null };
      }
      if (direction !== towards || now - lastSeen > BLIND) {
        towards = direction;
        since = now;
        taken = false;
      }
      lastSeen = now;
      if (taken) return { towards: null, held: 0, answer: null };
      const held = Math.min(1, (now - since) / HOLD);
      taken = held === 1;
      return { towards, held, answer: taken ? direction : null };
    },
  };
}

/** Somebody who looks this much larger than at the start has come a fifth closer. */
const CLOSER = 1.25;
const SUSTAINED = 1000;
/** How long it takes until somebody stands still and the camera has caught up, in milliseconds. */
const SETTLING = 2000;

/** Remembers how large somebody looked at their spot, and tells when they've walked toward the screen. */
export function startTether() {
  let start = 0;
  let settled: number | null = null;
  let since: number | null = null;
  return {
    /** They're at their spot now. */
    hold() {
      start = 0;
      settled = since = null;
    },
    closer(body: Body | null, now: number): boolean {
      settled ??= now + SETTLING;
      if (now < settled) start = Math.max(start, body?.torso ?? 0);
      if (!start || !body?.torso || body.torso < CLOSER * start) since = null;
      else since ??= now;
      return since !== null && now - since >= SUSTAINED;
    },
  };
}
