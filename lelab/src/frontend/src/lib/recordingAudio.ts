// New default: sound enabled. Subsequent mute choices remain persistent.
const MUTE_KEY = "lelab.recording.muted.v2";
let muted = false;
let ctx: AudioContext | null = null;

export const getMuted = (): boolean => {
  try { muted = localStorage.getItem(MUTE_KEY) === "1"; } catch { /* storage may be blocked */ }
  return muted;
};
export const setMuted = (value: boolean): void => {
  muted = value;
  try { localStorage.setItem(MUTE_KEY, value ? "1" : "0"); } catch { /* use in-memory preference */ }
};

/** Call directly from a click/key gesture, before any network await. */
export const unlockRecordingAudio = async (): Promise<boolean> => {
  try {
    if (!ctx || ctx.state === "closed") ctx = new AudioContext();
    if (ctx.state !== "running") await ctx.resume();
    return ctx.state === "running";
  } catch (error) {
    console.warn("Recording sound unavailable", error);
    return false;
  }
};

const playSequence = (tones: [number, number, number][]): void => {
  if (getMuted() || !ctx || ctx.state !== "running") return;
  try {
    const c = ctx;
    const now = c.currentTime;
    for (const [frequency, durationMs, offsetMs] of tones) {
      const osc = c.createOscillator();
      const gain = c.createGain();
      osc.frequency.value = frequency;
      osc.type = "sine";
      osc.connect(gain);
      gain.connect(c.destination);
      const start = now + offsetMs / 1000;
      const stop = start + durationMs / 1000;
      gain.gain.setValueAtTime(0, start);
      gain.gain.linearRampToValueAtTime(0.2, start + 0.01);
      gain.gain.setValueAtTime(0.2, stop - 0.02);
      gain.gain.linearRampToValueAtTime(0, stop);
      osc.onended = () => { osc.disconnect(); gain.disconnect(); };
      osc.start(start);
      osc.stop(stop);
    }
  } catch (error) {
    // Sound must never break recording status polling or stop controls.
    console.warn("Could not play recording cue", error);
  }
};
export const playRecordingStartCue = (): void => playSequence([[660, 80, 0], [880, 80, 90]]);
export const playResetStartCue = (): void => playSequence([[660, 80, 0], [440, 80, 90]]);
export const playRecordingStopCue = (): void => playSequence([[880, 120, 0], [440, 180, 150]]);
export const playAutoAdvanceWarning = (): void => playSequence([[880, 70, 0], [880, 70, 1000], [880, 70, 2000]]);
