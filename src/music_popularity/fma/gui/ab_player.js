// All sources use one audio clock. Switching tracks only changes gain envelopes.
"use strict";
const byId = id => document.getElementById(id);
const config = JSON.parse(byId("audio").textContent);
byId("audio").remove();
const {rate, channels, start, end, offset, peaks} = config;
const play = byId("play");
const region = byId("region");
const slider = document.querySelector("input");
const canvas = document.querySelector("canvas");
const fade = 0.012;
const tracks = config.tracks.map(encoded => {
  if (Uint8Array.fromBase64) return new Int16Array(Uint8Array.fromBase64(encoded).buffer);
  const raw = atob(encoded);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return new Int16Array(bytes.buffer);
});
config.tracks = null;
const frames = tracks[0].length / channels;
const duration = frames / rate;
const peak = Math.max(...peaks, 0.0001);
let context;
let selected = 0;
let buffers;
let transport;
let left, right, position;
let focused = true;
let scrubbing = false;
let animation;

function clock(seconds) {
  const ticks = Math.round((offset + seconds) * 10);
  const mins = Math.floor(ticks / 600);
  return mins + ":" + ((ticks % 600) / 10).toFixed(1).padStart(4, "0");
}

function drawWave() {
  const density = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  canvas.width = Math.round(width * density);
  canvas.height = Math.round(height * density);
  const pen = canvas.getContext("2d");
  pen.scale(density, density);
  const scale = width / (right - left);
  pen.fillStyle = "#244c42";
  pen.fillRect((start - left) * scale, 0, (end - start) * scale, height);
  for (let x = 0; x < width; x += 3) {
    const time = left + x / scale;
    const sample = peaks[Math.floor(time / duration * peaks.length)];
    const bar = Math.max(2, height * 0.95 * Math.sqrt(sample / peak));
    pen.fillStyle = time >= start && time < end ? "#ddff94" : "#79a9a0";
    pen.fillRect(x, (height - bar) / 2, 2, bar);
  }
}

function showPosition(time) {
  byId("current").textContent = clock(time);
  slider.setAttribute("aria-valuetext", clock(time));
  slider.value = time;
}

function setRange() {
  left = focused ? Math.max(0, start - 1) : 0;
  right = focused ? Math.min(duration, end + 1) : duration;
  if (!(position >= left && position < right)) position = left;
  slider.min = left;
  slider.max = right;
  byId("left").textContent = clock(left);
  byId("right").textContent = clock(right);
  byId("edit").textContent = "편집 " + clock(start) + " – " + clock(end);
  region.setAttribute("aria-pressed", String(focused));
  region.textContent = focused ? "구간 반복 중" : "전체 듣는 중";
  region.title = focused ? "전체 구간 듣기로 전환" : "편집 구간 반복으로 전환";
  buffers = null;
  showPosition(position);
  drawWave();
}

function audioBuffer(track) {
  const first = Math.round(left * rate);
  const size = Math.round(right * rate) - first;
  const buffer = context.createBuffer(channels, size, rate);
  const ramp = Math.min(Math.round(0.005 * rate), Math.floor(size / 2));
  for (let channel = 0; channel < channels; channel++) {
    const output = buffer.getChannelData(channel);
    for (let n = 0; n < size; n++) {
      output[n] = track[(first + n) * channels + channel] / 32768;
    }
    // Avoid discontinuities when repeating the context.
    for (let n = 0; n < ramp; n++) {
      output[n] *= n / ramp;
      output[size - n - 1] *= n / ramp;
    }
  }
  return buffer;
}

function currentTime() {
  if (!transport) return position;
  const elapsed = position - left + Math.max(0, context.currentTime - transport.started);
  return focused ? left + elapsed % (right - left) : Math.min(right, left + elapsed);
}

function update() {
  if (!transport) return;
  if (!scrubbing) showPosition(currentTime());
  animation = requestAnimationFrame(update);
}

function pause() {
  if (!transport) return;
  position = currentTime();
  const now = context.currentTime;
  const {master, sources} = transport;
  transport = null;
  master.gain.cancelScheduledValues(now);
  master.gain.setTargetAtTime(0, now, fade / 3);
  for (const source of sources) {
    source.onended = null;
    source.stop(now + 2 * fade);
  }
  cancelAnimationFrame(animation);
  play.classList.remove("playing");
  play.setAttribute("aria-label", "재생");
}

function begin() {
  try {
    context ??= new AudioContext();
    context.resume().catch(playbackError);
    buffers ??= tracks.map(audioBuffer);
    if (position >= right - 0.001) position = left;
    const master = context.createGain();
    master.connect(context.destination);
    const sources = buffers.map(buffer => {
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.loop = focused;
      return source;
    });
    const gates = sources.map((source, index) => {
      const gate = context.createGain();
      gate.gain.value = index === selected ? 1 : 0;
      source.connect(gate).connect(master);
      return gate;
    });
    const started = context.currentTime + fade;
    master.gain.setValueAtTime(0, started);
    master.gain.linearRampToValueAtTime(1, started + fade);
    for (const source of sources) source.start(started, position - left);
    transport = {master, gates, sources, started};
    sources[0].onended = () => {
      pause();
      position = left;
      showPosition(position);
    };
    play.classList.add("playing");
    play.setAttribute("aria-label", "일시 정지");
    byId("error").textContent = "";
    update();
  } catch (error) {
    playbackError();
  }
}

function playbackError() {
  pause();
  byId("error").textContent = "재생을 시작할 수 없습니다. 브라우저의 오디오 권한을 확인하세요.";
}

const buttons = tracks.map((_, index) => {
  const button = document.createElement("button");
  button.textContent = (config.transfer ? ["원곡", "변환곡"] : ["원곡", "A안", "B안"])[index];
  button.setAttribute("aria-pressed", String(index === selected));
  button.onclick = () => {
    selected = index;
    buttons.forEach((item, number) => item.setAttribute("aria-pressed", String(number === selected)));
    if (!transport) return;
    const now = context.currentTime;
    transport.gates.forEach((gate, number) => {
      gate.gain.setTargetAtTime(number === selected ? 1 : 0, now, fade / 3);
    });
  };
  byId("tracks").append(button);
  return button;
});

play.onclick = () => transport ? pause() : begin();
region.onclick = () => {
  const resume = Boolean(transport);
  pause();
  focused = !focused;
  setRange();
  if (resume) begin();
};
slider.oninput = () => {
  scrubbing = true;
  showPosition(slider.valueAsNumber);
};
slider.onchange = () => {
  const resume = Boolean(transport);
  pause();
  position = slider.valueAsNumber;
  scrubbing = false;
  if (resume) begin();
};
window.addEventListener("pagehide", () => context?.close());
new ResizeObserver(drawWave).observe(canvas);
setRange();
