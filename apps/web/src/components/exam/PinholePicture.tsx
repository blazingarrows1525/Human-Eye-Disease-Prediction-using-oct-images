/** A card with a tiny hole in front of an eye lets only the straightest light through. */
export function PinholePicture() {
  return (
    <svg viewBox="0 0 420 260" role="img" aria-label="Light passes through a tiny hole in a card and makes a sharp spot at the back of an eye." className="w-full max-w-md" strokeLinecap="round">
      <path d="M20 130L190 130M20 60L186 116M20 200L186 144" stroke="#a8201a" strokeWidth="3" opacity="0.8" />
      <path d="M200 130H392" stroke="#a8201a" strokeWidth="3" />
      <path d="M192 34V126M192 134V226" stroke="#10252c" strokeWidth="14" strokeLinecap="butt" />
      <circle cx="318" cy="130" r="76" fill="#fff" stroke="#10252c" strokeWidth="5" />
      <path d="M252 92a50 46 0 0 0 0 76" fill="#dbe4e7" stroke="#10252c" strokeWidth="3" />
      <path d="M264 94v24M264 142v24" stroke="#38625f" strokeWidth="9" />
      <path d="M256 130H392" stroke="#a8201a" strokeWidth="3" />
      <circle cx="392" cy="130" r="6" fill="#a8201a" />
    </svg>
  );
}
