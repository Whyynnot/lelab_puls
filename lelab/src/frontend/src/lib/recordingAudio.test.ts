// @vitest-environment jsdom
import { beforeEach, afterEach, expect, test, vi } from 'vitest';
let instance: any;
let oscillators: any[];
beforeEach(() => {
  vi.resetModules(); localStorage.clear(); oscillators = [];
  vi.stubGlobal('AudioContext', class {
    state = 'suspended'; currentTime = 5; destination = {};
    constructor() { instance = this; }
    resume = vi.fn(async () => { this.state = 'running'; });
    createOscillator() {
      const osc = { frequency: { value: 0 }, type: '', connect: vi.fn(), disconnect: vi.fn(), start: vi.fn(), stop: vi.fn(), onended: null };
      oscillators.push(osc); return osc;
    }
    createGain() { return { gain: { setValueAtTime: vi.fn(), linearRampToValueAtTime: vi.fn() }, connect: vi.fn(), disconnect: vi.fn() }; }
  });
});
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });
test('unlocks suspended audio and plays distinct start and stop cues', async () => {
  const audio = await import('./recordingAudio');
  expect(audio.getMuted()).toBe(false);
  expect(await audio.unlockRecordingAudio()).toBe(true);
  expect(instance.resume).toHaveBeenCalledTimes(1);
  audio.playRecordingStartCue(); audio.playRecordingStopCue();
  expect(oscillators.map(o => o.frequency.value)).toEqual([660, 880, 880, 440]);
  expect(oscillators[0].start).toHaveBeenCalledWith(5);
  oscillators[0].onended();
  expect(oscillators[0].disconnect).toHaveBeenCalled();
});
test('mute suppresses cues and persists', async () => {
  const audio = await import('./recordingAudio');
  await audio.unlockRecordingAudio(); audio.setMuted(true);
  audio.playRecordingStartCue(); audio.playRecordingStopCue();
  expect(oscillators).toHaveLength(0);
  expect(audio.getMuted()).toBe(true);
});
test('missing audio support cannot break recording', async () => {
  vi.stubGlobal('AudioContext', undefined);
  vi.spyOn(console, 'warn').mockImplementation(() => {});
  const audio = await import('./recordingAudio');
  expect(await audio.unlockRecordingAudio()).toBe(false);
  expect(() => audio.playRecordingStartCue()).not.toThrow();
});
test('storage denial preserves in-memory mute and does not throw', async () => {
  vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => { throw new Error('denied'); });
  vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('denied'); });
  const audio = await import('./recordingAudio');
  audio.setMuted(true); expect(audio.getMuted()).toBe(true);
});
