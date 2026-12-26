/** From pixels to millimeters to the angle something fills in the eye, which is what eye charts are really about. */

/** Every bank card in the world has this size (ISO/IEC 7810, ID-1). */
export const CARD = { width: 85.6, height: 53.98 };

const ARCMINUTE = Math.PI / 180 / 60;
/** Where a dot moving outward enters the blind spot, as Li and others measured on screens (Scientific Reports, 2020). */
const BLIND_SPOT = (13.5 * Math.PI) / 180;

/** The width of a ring's gap. At logMAR 0 it fills one arcminute, which is 6/6 or 20/20. The whole ring is five gaps wide. */
export const gapMm = (logMar: number, distanceMm: number) => 2 * distanceMm * Math.tan((10 ** logMar * ARCMINUTE) / 2);

/** The size, in millimeters on the screen, of something that fills this many degrees. */
export const degreesToMm = (degrees: number, distanceMm: number) => 2 * distanceMm * Math.tan((degrees * Math.PI) / 360);

/** The smallest gap the screen can draw from here: one pixel. */
export const finestLogMar = (distanceMm: number, pixelsPerMm: number) => Math.log10(1 / pixelsPerMm / distanceMm / ARCMINUTE);

/** How far away to sit so that the screen can draw rings of this size. */
export const distanceToTest = (logMar: number, pixelsPerMm: number) => 1 / pixelsPerMm / (10 ** logMar * ARCMINUTE);

/** How far the eye is, when a dot this far to the side of the point it looks at has just vanished. */
export const blindSpotDistance = (offsetMm: number) => offsetMm / Math.tan(BLIND_SPOT);

/** The lines of a standard chart, from logMAR -0.3 up in steps of 0.1, as the distance at which a typical eye reads them. */
export const LINES = [10, 12.5, 16, 20, 25, 32, 40, 50, 63, 80, 100, 125, 160, 200, 250, 320, 400, 500];

/** The nearest line, the way opticians write it: what you read at 6 meters (20 feet), a typical eye reads at the second distance. */
export function snellen(logMar: number): { meters: string; feet: string } {
  const feet = LINES[Math.min(LINES.length - 1, Math.max(0, Math.round(10 * logMar) + 3))];
  const meters = 0.3 * feet;
  return { meters: `6/${meters < 10 ? Math.round(10 * meters) / 10 : Math.round(meters)}`, feet: `20/${feet}` };
}

/** Where the test is taken: device pixels per millimeter, and millimeters from eye to screen. */
export interface Setup {
  pixelsPerMm: number;
  distance: number;
}
