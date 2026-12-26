/** Sounds for people who stand too far away to read the screen. */

let speaker: AudioContext | null = null;

/** Browsers allow sound only after a tap or a key, so call this from one. */
export function wakeSpeaker() {
  speaker ??= new AudioContext();
  void speaker.resume();
}

/** A short tone: an answer was taken. It never says whether it was right. */
export function chime() {
  if (!speaker) return;
  const [tone, volume] = [speaker.createOscillator(), speaker.createGain()];
  const now = speaker.currentTime;
  tone.frequency.value = 660;
  volume.gain.setValueAtTime(0.12, now);
  volume.gain.exponentialRampToValueAtTime(0.001, now + 0.18);
  tone.connect(volume).connect(speaker.destination);
  tone.start(now);
  tone.stop(now + 0.2);
}

/** Speaks with a voice that is installed on the device. Others would send the words to a company's server. */
export function say(words: string) {
  const voice = window.speechSynthesis?.getVoices().find(({ localService, lang }) => localService && lang.startsWith("en"));
  if (!voice) return;
  const speech = new SpeechSynthesisUtterance(words);
  speech.voice = voice;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(speech);
}
