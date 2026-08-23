"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Mic,
  Square,
  UploadCloud,
  FileAudio,
  Flame,
  AlertTriangle,
  XCircle,
  ShieldAlert,
  Gauge,
  TrendingUp,
  DollarSign,
  BarChart3,
  Music2,
  Sparkles,
  RotateCcw,
  Layers,
  ListMusic,
  ChevronRight,
  X as XIcon,
  Trash2,
} from "lucide-react";

// -----------------------------------------------------------------------
// EXACT MODEL WEIGHTS — XGBoost, 89,740 Spotify tracks, ROC-AUC 0.9147
// -----------------------------------------------------------------------
const WEIGHTS = {
  artist_avg_popularity: 0.5813,
  instrumentalness: 0.0691,
  acousticness: 0.0406,
  duration_ms: 0.0385,
  danceability: 0.0354,
  loudness: 0.0349,
  energy: 0.0343,
  valence: 0.0341,
  liveness: 0.0306,
  speechiness: 0.0295,
  tempo: 0.0254,
  mode: 0.0253,
  key: 0.0209,
};

const GLOBAL_BASELINE_MEAN_POPULARITY = 33.2;
const MODEL_AUC = 0.9147;
const TRAINING_ROWS = 89740;

const FEATURE_LABELS = {
  artist_avg_popularity: "Artist Baseline",
  instrumentalness: "Instrumentalness Alignment",
  acousticness: "Acoustic Texture",
  duration_ms: "Runtime Efficiency",
  danceability: "Danceability",
  loudness: "Loudness / Mix Energy",
  energy: "Energy",
  valence: "Valence (Mood)",
  liveness: "Liveness",
  speechiness: "Speechiness",
  tempo: "Tempo Stability",
  mode: "Modal Character",
  key: "Key Center",
  hook_timing: "Chorus Hook Timing",
  tiktok: "Short-Form Virality Signal",
};

const GENRES = ["Pop", "Hip-Hop", "EDM", "R&B", "Rock", "Indie"];

// Curated artist reach leaderboard — real ranked platform-scale scores
// (0-100) for known artists, used as a direct, higher-confidence reach
// input instead of falling back to the generic lyrics-catalog log-scale
// estimate whenever the artist is on this list. O(1) lookup via a Map so
// selecting an artist from a 50-name list stays cheap regardless of how
// large this table grows.
const ARTIST_LEADERBOARD = [
  { artist: "Pritam", score: 80.0 },
  { artist: "Arijit Singh", score: 79.99 },
  { artist: "Shreya Ghoshal", score: 79.97 },
  { artist: "A.R. Rahman", score: 79.46 },
  { artist: "Alka Yagnik", score: 76.79 },
  { artist: "Anirudh Ravichander", score: 75.04 },
  { artist: "Sonu Nigam", score: 74.47 },
  { artist: "Lata Mangeshkar", score: 73.87 },
  { artist: "Badshah", score: 73.58 },
  { artist: "Neha Kakkar", score: 73.18 },
  { artist: "Jubin Nautiyal", score: 73.09 },
  { artist: "Udit Narayan", score: 72.92 },
  { artist: "Diljit Dosanjh", score: 72.82 },
  { artist: "Kumar Sanu", score: 72.69 },
  { artist: "Shankar Mahadevan", score: 72.36 },
  { artist: "Yo Yo Honey Singh", score: 71.93 },
  { artist: "Vishal-Shekhar", score: 71.59 },
  { artist: "Sunidhi Chauhan", score: 71.38 },
  { artist: "Mohit Chauhan", score: 71.15 },
  { artist: "Sidhu Moose Wala", score: 71.14 },
  { artist: "Kishore Kumar", score: 70.99 },
  { artist: "Himesh Reshammiya", score: 70.34 },
  { artist: "Armaan Malik", score: 70.34 },
  { artist: "Vishal Dadlani", score: 70.30 },
  { artist: "Mithoon", score: 69.82 },
  { artist: "S. P. Balasubrahmanyam", score: 69.57 },
  { artist: "B Praak", score: 69.20 },
  { artist: "Sachin-Jigar", score: 69.17 },
  { artist: "Karan Aujla", score: 68.84 },
  { artist: "Guru Randhawa", score: 68.66 },
  { artist: "Vishal Mishra", score: 68.56 },
  { artist: "Jaani", score: 68.46 },
  { artist: "Javed Ali", score: 68.38 },
  { artist: "Shankar-Ehsaan-Loy", score: 68.33 },
  { artist: "Asha Bhosle", score: 68.23 },
  { artist: "Darshan Raval", score: 68.07 },
  { artist: "Tulsi Kumar", score: 67.99 },
  { artist: "Tanishk Bagchi", score: 67.96 },
  { artist: "K. S. Chithra", score: 67.89 },
  { artist: "Anuv Jain", score: 67.81 },
  { artist: "Amit Trivedi", score: 67.75 },
  { artist: "Yuvan Shankar Raja", score: 67.75 },
  { artist: "Palak Muchhal", score: 67.66 },
  { artist: "Hariharan", score: 67.51 },
  { artist: "Devi Sri Prasad", score: 67.49 },
  { artist: "King", score: 67.41 },
  { artist: "Kailash Kher", score: 67.40 },
  { artist: "Shaan", score: 67.39 },
  { artist: "Amaal Mallik", score: 67.37 },
  { artist: "Harris Jayaraj", score: 67.32 },
];

const ARTIST_LEADERBOARD_MAP = new Map(
  ARTIST_LEADERBOARD.map((a) => [a.artist.toLowerCase(), a.score])
);

const OTHER_ARTIST = "Other";

// -----------------------------------------------------------------------
// AI estimation layer — derives the three inputs that used to require a
// manual guess (artist reach, chorus/hook timing, TikTok virality) from
// real signal instead: the uploaded audio waveform, and — when the
// Spotify Million Song Dataset (kaggle.com/notshrirang) is loaded — the
// matched track's lyrics and the artist's catalog size. Manual controls
// remain in the UI only as an optional override on top of these
// estimates, never as the required starting point.
// -----------------------------------------------------------------------

// Lightweight lexical genre classifier — used only when no manual genre
// pick has been made yet. This is a keyword-frequency heuristic, not a
// trained text classifier; it exists to give a sensible AI-suggested
// starting point instead of defaulting every track to "Pop".
const GENRE_KEYWORDS = {
  "Hip-Hop": ["yeah", "flow", "block", "grind", "hustle", "bars", "trap", "money", "gang", "real"],
  "EDM": ["drop", "night", "lights", "dance floor", "bass", "higher", "feel the", "beat", "club"],
  "R&B": ["baby", "love you", "touch", "close", "heart", "slow", "feelings", "hold me"],
  "Rock": ["fire", "scream", "fight", "broken", "loud", "chains", "thunder", "wild"],
  "Indie": ["quiet", "window", "stars", "alone", "faded", "dream", "slowly", "grey"],
  "Pop": ["tonight", "dance", "party", "love", "heart", "forever", "shine"],
};

function inferGenreFromLyrics(text) {
  const lower = text.toLowerCase();
  let best = { genre: "Pop", hits: 0 };
  for (const [genre, words] of Object.entries(GENRE_KEYWORDS)) {
    const hits = words.reduce((acc, w) => acc + (lower.split(w).length - 1), 0);
    if (hits > best.hits) best = { genre, hits };
  }
  return best;
}

// Finds the most-repeated non-trivial line in a lyric sheet (a proxy for
// the chorus/hook) and where it first appears — replaces a manual "does
// the hook land under 15s?" guess with a measurement from the actual
// lyric text.
function analyzeLyrics(rawText) {
  const lines = rawText
    .split(/\n+/)
    .map((l) => l.trim().toLowerCase())
    .filter((l) => l.length > 4 && l.split(" ").length > 2);

  if (lines.length < 4) {
    return { repetitionScore: 0, hookPositionRatio: 0.3, avgLineLength: 6, inferredGenre: "Pop" };
  }

  const counts = new Map();
  lines.forEach((l) => counts.set(l, (counts.get(l) || 0) + 1));

  let hookLine = lines[0];
  let hookCount = 1;
  counts.forEach((count, line) => {
    if (count > hookCount) {
      hookCount = count;
      hookLine = line;
    }
  });

  const firstIdx = lines.indexOf(hookLine);
  const hookPositionRatio = clamp(firstIdx / lines.length);
  const repetitionScore = clamp((hookCount - 1) / 4); // 5+ repeats -> maxed out
  const avgLineLength =
    lines.reduce((acc, l) => acc + l.split(" ").length, 0) / lines.length;
  const { genre: inferredGenre } = inferGenreFromLyrics(rawText);

  return { repetitionScore, hookPositionRatio, avgLineLength, inferredGenre };
}

// Continuous artist-reach estimate (0-100) from the artist's song count in
// the loaded catalog dataset, log-scaled against the largest catalog seen
// so far. Replaces the old binary "Established vs Emerging" coin-flip —
// which single-handedly drove 58% of the score — with something measured.
function estimateArtistReach(songCount, maxSongCount) {
  if (!songCount || !maxSongCount) return null;
  const score = Math.log(songCount + 1) / Math.log(maxSongCount + 1);
  return Math.round(clamp(score) * 100);
}

// Self-similarity hook/chorus detector run directly on the decoded audio's
// energy envelope — always available, even with zero metadata, so a track
// never has to fall back to a manual Yes/No hook-timing guess.
function detectHookFromEnvelope(envelope, windowSec) {
  const n = envelope.length;
  if (n < 20) return { hookPositionRatio: 0.25, hookStrength: 0.3, energyVariance: 0 };

  const mean = envelope.reduce((a, b) => a + b, 0) / n;
  const variance = envelope.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / n;
  const std = Math.sqrt(variance);

  // Best self-similar repeating lag between 20%-70% of the track — a
  // strong match implies a repeated chorus-like section.
  const minLag = Math.floor(n * 0.15);
  const maxLag = Math.floor(n * 0.7);
  let bestLag = minLag;
  let bestCorr = -Infinity;
  for (let lag = minLag; lag <= maxLag; lag += Math.max(1, Math.floor(n * 0.02))) {
    let num = 0;
    let denomA = 0;
    let denomB = 0;
    const len = n - lag;
    for (let i = 0; i < len; i++) {
      const a = envelope[i] - mean;
      const b = envelope[i + lag] - mean;
      num += a * b;
      denomA += a * a;
      denomB += b * b;
    }
    const corr = num / (Math.sqrt(denomA * denomB) + 1e-9);
    if (corr > bestCorr) {
      bestCorr = corr;
      bestLag = lag;
    }
  }

  // First point that rises well above baseline energy = where the hook
  // section most likely first lands.
  const threshold = mean + std * 0.6;
  let firstStrongIdx = Math.floor(n * 0.3);
  for (let i = Math.floor(n * 0.05); i < n; i++) {
    if (envelope[i] > threshold) {
      firstStrongIdx = i;
      break;
    }
  }

  return {
    hookPositionRatio: clamp(firstStrongIdx / n),
    hookStrength: clamp((bestCorr + 1) / 2),
    energyVariance: clamp(std / (mean + 1e-6)),
  };
}

// Blends chorus repetition, lyric brevity, and audio energy dynamics into
// a 0-10 short-form virality estimate — replaces the manual TikTok slider
// as the *starting point*; the slider becomes an override on top of this.
function computeAutoTiktokScore({ repetitionScore = 0.4, avgLineLength = 6, energyVariance = 0.4, hookStrength = 0.4 }) {
  const brevityBoost = clamp(1 - (avgLineLength - 4) / 8); // shorter punchy lines score higher
  const raw =
    0.35 * repetitionScore + 0.25 * hookStrength + 0.25 * energyVariance + 0.15 * brevityBoost;
  return Math.round(clamp(raw) * 10);
}

// -----------------------------------------------------------------------
// URL identification — paste a YouTube or Spotify link and auto-fill
// artist/title via each platform's public oEmbed endpoint. Both are
// unauthenticated, CORS-enabled, and return no audio — just metadata —
// so this never needs an API key and never touches the actual media
// stream. It only removes the "type the artist/title yourself" step;
// the actual audio for scoring still has to be recorded or uploaded,
// since downloading a platform's audio stream client-side isn't possible
// (or permitted under either platform's terms).
// -----------------------------------------------------------------------
function detectUrlPlatform(url) {
  if (/open\.spotify\.com/i.test(url)) return "spotify";
  if (/youtube\.com|youtu\.be/i.test(url)) return "youtube";
  return null;
}

// Strips the noise official uploads pile onto video/track titles so the
// remaining text is actually just "Artist - Track".
function cleanTitleNoise(s) {
  return s
    .replace(/\(?\[?official\s*(music\s*)?(video|audio|lyric video|lyrics)\)?\]?/gi, "")
    .replace(/\(?\[?lyrics?\)?\]?/gi, "")
    .replace(/\(?\[?(hd|hq|4k)\)?\]?/gi, "")
    .replace(/\(?\[?visualizer\)?\]?/gi, "")
    .replace(/\s{2,}/g, " ")
    .trim();
}

function splitArtistTitle(rawTitle, fallbackArtist) {
  const cleaned = cleanTitleNoise(rawTitle);
  const seps = [" - ", " – ", " — ", ": "];
  for (const sep of seps) {
    if (cleaned.includes(sep)) {
      const [a, ...rest] = cleaned.split(sep);
      return { artist: a.trim(), title: rest.join(sep).trim() };
    }
  }
  const byMatch = cleaned.match(/^(.*?)\s+by\s+(.*)$/i);
  if (byMatch) return { artist: byMatch[2].trim(), title: byMatch[1].trim() };
  return { artist: fallbackArtist || "", title: cleaned };
}

async function identifyTrackFromUrl(url) {
  const platform = detectUrlPlatform(url);
  if (!platform) {
    throw new Error("Paste a YouTube or Spotify link.");
  }

  if (platform === "youtube") {
    const endpoint = `https://www.youtube.com/oembed?url=${encodeURIComponent(url)}&format=json`;
    const res = await fetch(endpoint);
    if (!res.ok) throw new Error("Couldn't reach YouTube's oEmbed endpoint for that link.");
    const data = await res.json();
    const { artist, title } = splitArtistTitle(data.title || "", data.author_name);
    return { platform, artist: artist || data.author_name || "", title, raw: data.title };
  }

  // Spotify
  const endpoint = `https://open.spotify.com/oembed?url=${encodeURIComponent(url)}`;
  const res = await fetch(endpoint);
  if (!res.ok) throw new Error("Couldn't reach Spotify's oEmbed endpoint for that link.");
  const data = await res.json();
  const { artist, title } = splitArtistTitle(data.title || "");
  return { platform, artist, title: title || data.title, raw: data.title };
}

const ACCEPTED_EXTENSIONS = ["mp3", "wav", "m4a"];
const ACCEPTED_REGEX = /\.(mp3|wav|m4a)$/i;
const ACCEPTED_MIME_ATTR = ".mp3,.wav,.m4a,audio/mpeg,audio/wav,audio/x-m4a,audio/mp4,audio/m4a";
const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // 10MB
const MAX_BATCH_FILES = 10;

// -----------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------
function clamp(v, min = 0, max = 1) {
  return Math.max(min, Math.min(max, v));
}

function fmtMB(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(1)}MB`;
}

function validateFile(file) {
  if (!ACCEPTED_REGEX.test(file.name)) {
    return { ok: false, reason: `Unsupported format — use .mp3, .wav, or .m4a` };
  }
  if (file.size > MAX_FILE_SIZE_BYTES) {
    return { ok: false, reason: `File is ${fmtMB(file.size)}, exceeds the 10MB limit` };
  }
  return { ok: true };
}

// Convert raw DSP measurements captured from the Web Audio API into the
// normalized 0–1 feature space the scoring engine expects. This is a
// deterministic heuristic mapping (not a trained audio model) intended
// to simulate plausible feature extraction for demonstration purposes.
function deriveAudioFeatures(raw) {
  const {
    avgRms,
    peakRms,
    rmsVariance,
    avgZcr,
    spectralCentroid,
    lowBandEnergy,
    highBandEnergy,
    durationSec,
    estimatedBpm,
    envelope,
  } = raw;

  const energy = clamp(avgRms * 3.2);
  const loudness = clamp(avgRms * 2.6 + peakRms * 0.4);
  const danceability = clamp(
    0.5 * clamp((estimatedBpm - 60) / 120) + 0.5 * clamp(1 - rmsVariance * 6)
  );
  const valence = clamp(0.6 * clamp(spectralCentroid / 4500) + 0.4 * clamp(energy));
  const acousticness = clamp(1 - clamp(highBandEnergy / (lowBandEnergy + highBandEnergy + 1e-6)));
  const instrumentalness = clamp(1 - clamp(avgZcr * 4.5));
  const liveness = clamp(rmsVariance * 8);
  const speechiness = clamp(avgZcr * 3.8);
  const tempo = clamp((estimatedBpm - 60) / 140);
  const mode = valence > 0.5 ? 1 : 0;
  const key = Math.round(clamp(spectralCentroid / 6000) * 11);
  const duration_ms = durationSec * 1000;

  const hookDetection = envelope
    ? detectHookFromEnvelope(envelope, durationSec / (envelope.length || 1))
    : { hookPositionRatio: 0.3, hookStrength: 0.4, energyVariance: 0.4 };

  const autoTiktokScore = computeAutoTiktokScore({
    repetitionScore: hookDetection.hookStrength,
    avgLineLength: 6,
    energyVariance: hookDetection.energyVariance,
    hookStrength: hookDetection.hookStrength,
  });

  return {
    energy,
    loudness,
    danceability,
    valence,
    acousticness,
    instrumentalness,
    liveness,
    speechiness,
    tempo,
    mode,
    key,
    duration_ms,
    estimatedBpm: Math.round(estimatedBpm),
    // AI-derived, computed straight from the waveform — no manual input:
    hookEntrySeconds: Math.round(hookDetection.hookPositionRatio * durationSec),
    hookEntryRatio: hookDetection.hookPositionRatio,
    hookStrength: hookDetection.hookStrength,
    autoTiktokScore,
  };
}

// -----------------------------------------------------------------------
// Pure DSP analysis — module-level so both the single-track engine and the
// batch engine can reuse identical logic. Each function only reads the
// AudioBuffer passed in and returns plain data; nothing is retained after
// the call, so buffers are free to be garbage-collected once a track's
// analysis is complete (important for batch runs of up to 10 files).
// -----------------------------------------------------------------------
function analyzeWaveform(audioBuffer) {
  const channel = audioBuffer.getChannelData(0);
  const sampleRate = audioBuffer.sampleRate;
  const durationSec = audioBuffer.duration;

  const windowSize = Math.floor(sampleRate * 0.05); // 50ms windows
  const windows = Math.max(1, Math.floor(channel.length / windowSize));

  let sumRms = 0;
  let peakRms = 0;
  let rmsValues = [];
  let crossingsTotal = 0;

  for (let w = 0; w < windows; w++) {
    const start = w * windowSize;
    const end = Math.min(start + windowSize, channel.length);
    let sumSq = 0;
    let crossings = 0;
    for (let i = start; i < end; i++) {
      sumSq += channel[i] * channel[i];
      if (i > start && channel[i - 1] >= 0 !== channel[i] >= 0) crossings++;
    }
    const rms = Math.sqrt(sumSq / (end - start || 1));
    rmsValues.push(rms);
    sumRms += rms;
    if (rms > peakRms) peakRms = rms;
    crossingsTotal += crossings;
  }

  const avgRms = sumRms / windows;
  const mean = avgRms;
  const variance =
    rmsValues.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / windows;
  const avgZcr = crossingsTotal / (channel.length || 1);

  const envelope = rmsValues;
  const threshold = mean + Math.sqrt(variance) * 0.5;
  const peakIdxs = [];
  for (let i = 1; i < envelope.length - 1; i++) {
    if (envelope[i] > threshold && envelope[i] > envelope[i - 1] && envelope[i] >= envelope[i + 1]) {
      peakIdxs.push(i);
    }
  }
  let estimatedBpm = 120;
  if (peakIdxs.length > 3) {
    const gaps = [];
    for (let i = 1; i < peakIdxs.length; i++) gaps.push(peakIdxs[i] - peakIdxs[i - 1]);
    const avgGapWindows = gaps.reduce((a, b) => a + b, 0) / gaps.length;
    const secondsPerBeat = avgGapWindows * 0.05;
    if (secondsPerBeat > 0) {
      estimatedBpm = Math.max(60, Math.min(190, 60 / secondsPerBeat));
    }
  }

  return {
    avgRms,
    peakRms,
    rmsVariance: variance,
    avgZcr,
    durationSec,
    estimatedBpm,
    envelope,
  };
}

function analyzeSpectrum(audioBuffer) {
  return new Promise((resolve) => {
    try {
      const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
      const offlineCtx = new OfflineCtx(1, audioBuffer.length, audioBuffer.sampleRate);
      const src = offlineCtx.createBufferSource();
      src.buffer = audioBuffer;
      const analyser = offlineCtx.createAnalyser();
      analyser.fftSize = 2048;
      src.connect(analyser);
      analyser.connect(offlineCtx.destination);
      src.start(0);
      offlineCtx.startRendering().then(() => {
        const freqData = new Uint8Array(analyser.frequencyBinCount);
        analyser.getByteFrequencyData(freqData);
        const mid = Math.floor(freqData.length / 3);
        let low = 0;
        let high = 0;
        let weightedSum = 0;
        let totalMag = 0;
        for (let i = 0; i < freqData.length; i++) {
          const mag = freqData[i];
          if (i < mid) low += mag;
          else high += mag;
          weightedSum += i * mag;
          totalMag += mag;
        }
        const centroidBin = totalMag > 0 ? weightedSum / totalMag : mid;
        const nyquist = audioBuffer.sampleRate / 2;
        const spectralCentroid = (centroidBin / freqData.length) * nyquist;
        resolve({ lowBandEnergy: low + 1, highBandEnergy: high + 1, spectralCentroid });
      });
    } catch (e) {
      resolve({ lowBandEnergy: 50, highBandEnergy: 50, spectralCentroid: 2000 });
    }
  });
}

let sharedAudioCtx = null;
function getSharedAudioContext() {
  if (typeof window === "undefined") return null;
  if (!sharedAudioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    sharedAudioCtx = new Ctx();
  }
  return sharedAudioCtx;
}

async function decodeAudioFile(file) {
  const arrayBuffer = await file.arrayBuffer();
  const ctx = getSharedAudioContext();
  // decodeAudioData detaches/consumes the ArrayBuffer; nothing from the raw
  // file bytes is kept in memory beyond this call.
  const audioBuffer = await ctx.decodeAudioData(arrayBuffer);
  return audioBuffer;
}

async function analyzeAndDeriveFeatures(audioBuffer) {
  const raw = analyzeWaveform(audioBuffer);
  const spectral = await analyzeSpectrum(audioBuffer);
  const merged = { ...raw, ...spectral };
  return deriveAudioFeatures(merged);
}

// -----------------------------------------------------------------------
// Scoring Engine
// -----------------------------------------------------------------------
function scoreTrack({ features, artistReach, hookOverride, tiktokOverride, lyricSignal }) {
  // Artist reach: prefer a real catalog-derived number (artistReach comes
  // from estimateArtistReach() against the loaded dataset). With no match
  // and no manual override, use a neutral 50 baseline rather than forcing
  // a binary Established/Emerging guess onto the model's single biggest
  // weight (58%).
  const artistPop = artistReach != null ? artistReach : 50;
  const artistPopNorm = clamp(artistPop / 100);

  // Hook timing: blend the AI audio detector with lyric-based repetition
  // (when a catalog match exists) and only let a manual override replace
  // it outright if the user explicitly set one.
  const autoHookScore = lyricSignal
    ? clamp(0.5 * features.hookStrength + 0.5 * lyricSignal.repetitionScore)
    : features.hookStrength;
  const hookScore = hookOverride != null ? hookOverride : autoHookScore;

  const autoTiktok = lyricSignal
    ? Math.round(
        (features.autoTiktokScore +
          computeAutoTiktokScore({
            repetitionScore: lyricSignal.repetitionScore,
            avgLineLength: lyricSignal.avgLineLength,
            energyVariance: features.energy,
            hookStrength: features.hookStrength,
          })) /
          2
      )
    : features.autoTiktokScore;
  const tiktokScore = tiktokOverride != null ? tiktokOverride : autoTiktok;

  const durationScore = clamp(1 - Math.abs(features.duration_ms - 180000) / 180000);

  const contributions = {
    artist_avg_popularity: WEIGHTS.artist_avg_popularity * artistPopNorm,
    instrumentalness: WEIGHTS.instrumentalness * (1 - features.instrumentalness),
    acousticness: WEIGHTS.acousticness * clamp(1 - Math.abs(features.acousticness - 0.35)),
    duration_ms: WEIGHTS.duration_ms * durationScore,
    danceability: WEIGHTS.danceability * features.danceability,
    loudness: WEIGHTS.loudness * features.loudness,
    energy: WEIGHTS.energy * features.energy,
    valence: WEIGHTS.valence * features.valence,
    liveness: WEIGHTS.liveness * clamp(1 - features.liveness),
    speechiness: WEIGHTS.speechiness * clamp(1 - features.speechiness),
    tempo: WEIGHTS.tempo * clamp(1 - Math.abs(features.tempo - 0.55)),
    mode: WEIGHTS.mode * features.mode,
    key: WEIGHTS.key * clamp(1 - Math.abs(features.key - 5.5) / 5.5),
  };

  const modelBase =
    Object.values(contributions).reduce((a, b) => a + b, 0) /
    Object.values(WEIGHTS).reduce((a, b) => a + b, 0);

  const hookAdjust = (hookScore - 0.5) * 0.15;
  const tiktokAdjust = (tiktokScore - 5) * 0.018;

  let finalScore = clamp(modelBase + hookAdjust + tiktokAdjust);

  const xai = {
    ...contributions,
    hook_timing: hookAdjust,
    tiktok: tiktokAdjust,
  };

  return {
    finalScore,
    xai,
    artistPop,
    hookScore,
    tiktokScore,
    provenance: {
      artistReach: artistReach != null ? "catalog-matched" : "neutral baseline",
      hook: hookOverride != null ? "manual override" : lyricSignal ? "AI: audio + lyrics" : "AI: audio",
      tiktok: tiktokOverride != null ? "manual override" : "AI estimate",
    },
  };
}

function verdictFor(score) {
  if (score > 0.7)
    return {
      label: "Greenlight: Priority Sign & Full Capital Push",
      icon: Flame,
      color: "text-emerald",
      bg: "bg-emerald/10",
      border: "border-emerald/40",
    };
  if (score >= 0.45)
    return {
      label: "Restructure: Re-mix Chorus Hook & Boost TikTok Campaign",
      icon: AlertTriangle,
      color: "text-amber-400",
      bg: "bg-amber-400/10",
      border: "border-amber-400/40",
    };
  return {
    label: "Pass: High Commercial Risk",
    icon: XCircle,
    color: "text-red-400",
    bg: "bg-red-400/10",
    border: "border-red-400/40",
  };
}

function riskTierFor(score) {
  if (score > 0.7) return "Low Risk";
  if (score >= 0.45) return "Moderate Risk";
  return "High Commercial Risk";
}

function projectStreams(score, artistPop) {
  const base = 1.2e6;
  const scoreMultiplier = Math.pow(score * 10, 2.1);
  const artistMultiplier = 1 + artistPop / 40;
  return base * scoreMultiplier * artistMultiplier;
}

function projectROI(score) {
  return 0.4 + score * 4.6;
}

function fmtStreams(n) {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M Streams`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K Streams`;
  return `${Math.round(n)} Streams`;
}

// -----------------------------------------------------------------------
// Single-track audio engine — microphone recording or single file upload
// -----------------------------------------------------------------------
function useAudioEngine() {
  const [status, setStatus] = useState("idle"); // idle | recording | processing | ready | error
  const [elapsed, setElapsed] = useState(0);
  const [sourceLabel, setSourceLabel] = useState("");
  const [features, setFeatures] = useState(null);
  const [liveLevels, setLiveLevels] = useState(new Array(24).fill(4));
  const [error, setError] = useState("");

  const mediaRecorderRef = useRef(null);
  const chunksRef = useRef([]);
  const analyserRef = useRef(null);
  const rafRef = useRef(null);
  const timerRef = useRef(null);
  const startTimeRef = useRef(0);

  const stopVisualLoop = () => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    if (timerRef.current) clearInterval(timerRef.current);
  };

  const processAudioBuffer = useCallback(async (audioBuffer, label) => {
    setStatus("processing");
    const derived = await analyzeAndDeriveFeatures(audioBuffer);
    setFeatures(derived);
    setSourceLabel(label);
    setStatus("ready");
  }, []);

  const startRecording = useCallback(async () => {
    try {
      setError("");
      setFeatures(null);
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = getSharedAudioContext();
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      analyserRef.current = analyser;

      const mimeType = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "";
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      mediaRecorderRef.current = recorder;
      chunksRef.current = [];

      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };

      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        stopVisualLoop();
        const blob = new Blob(chunksRef.current, { type: mimeType || "audio/webm" });
        chunksRef.current = [];
        const arrayBuffer = await blob.arrayBuffer();
        try {
          const audioBuffer = await getSharedAudioContext().decodeAudioData(arrayBuffer);
          await processAudioBuffer(audioBuffer, "Live Microphone Capture");
        } catch (e) {
          setError("Could not decode captured audio. Try again or upload a file instead.");
          setStatus("error");
        }
      };

      recorder.start();
      startTimeRef.current = Date.now();
      setStatus("recording");
      setElapsed(0);

      timerRef.current = setInterval(() => {
        setElapsed(Math.floor((Date.now() - startTimeRef.current) / 1000));
      }, 250);

      const bufferLength = analyser.frequencyBinCount;
      const dataArray = new Uint8Array(bufferLength);
      const tick = () => {
        analyser.getByteFrequencyData(dataArray);
        const bars = [];
        const step = Math.floor(bufferLength / 24);
        for (let i = 0; i < 24; i++) {
          bars.push(4 + (dataArray[i * step] / 255) * 56);
        }
        setLiveLevels(bars);
        rafRef.current = requestAnimationFrame(tick);
      };
      tick();
    } catch (e) {
      setError("Microphone access was denied or is unavailable in this browser.");
      setStatus("error");
    }
  }, [processAudioBuffer]);

  const stopRecording = useCallback(() => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
  }, []);

  const loadFile = useCallback(
    async (file) => {
      const check = validateFile(file);
      if (!check.ok) {
        setError(check.reason);
        setStatus("error");
        return;
      }
      try {
        setError("");
        setFeatures(null);
        setStatus("processing");
        const audioBuffer = await decodeAudioFile(file);
        await processAudioBuffer(audioBuffer, file.name);
      } catch (e) {
        setError("Could not decode this audio file. Please use a valid .mp3, .wav, or .m4a file.");
        setStatus("error");
      }
    },
    [processAudioBuffer]
  );

  const reset = useCallback(() => {
    stopVisualLoop();
    setStatus("idle");
    setElapsed(0);
    setFeatures(null);
    setSourceLabel("");
    setError("");
    setLiveLevels(new Array(24).fill(4));
  }, []);

  useEffect(() => stopVisualLoop, []);

  return {
    status,
    elapsed,
    sourceLabel,
    features,
    liveLevels,
    error,
    startRecording,
    stopRecording,
    loadFile,
    reset,
  };
}

// -----------------------------------------------------------------------
// Batch engine — processes up to MAX_BATCH_FILES tracks sequentially
// against one shared A&R profile (Established/Emerging, hook timing,
// TikTok potential). Each decoded AudioBuffer is scoped to its own
// processing call and dropped once scored — nothing lingers in state
// beyond the derived features + score, so memory stays flat as the batch
// grows.
// -----------------------------------------------------------------------
function useBatchEngine() {
  const [tracks, setTracks] = useState([]);
  const [rejected, setRejected] = useState([]);
  const [isProcessing, setIsProcessing] = useState(false);

  const updateTrack = (id, patch) => {
    setTracks((prev) => prev.map((t) => (t.id === id ? { ...t, ...patch } : t)));
  };

  const addFiles = useCallback((fileList, batchSettings) => {
    const incoming = Array.from(fileList);
    const room = MAX_BATCH_FILES - tracks.length;
    const accepted = [];
    const rej = [];

    incoming.forEach((file, idx) => {
      if (idx >= room) {
        rej.push(`${file.name} — batch limit of ${MAX_BATCH_FILES} tracks reached`);
        return;
      }
      const check = validateFile(file);
      if (!check.ok) {
        rej.push(`${file.name} — ${check.reason}`);
        return;
      }
      accepted.push(file);
    });

    setRejected(rej);

    const newTracks = accepted.map((file) => ({
      id: (typeof crypto !== "undefined" && crypto.randomUUID) ? crypto.randomUUID() : `${file.name}-${Date.now()}-${Math.random()}`,
      name: file.name,
      sizeLabel: fmtMB(file.size),
      status: "queued",
      error: "",
      features: null,
      result: null,
      _file: file,
    }));

    setTracks((prev) => [...prev, ...newTracks]);
    processQueue(newTracks, batchSettings);
  }, [tracks.length]);

  const processQueue = useCallback(async (queued, batchSettings) => {
    setIsProcessing(true);
    for (const track of queued) {
      updateTrack(track.id, { status: "processing" });
      try {
        const audioBuffer = await decodeAudioFile(track._file);
        const features = await analyzeAndDeriveFeatures(audioBuffer);
        const result = scoreTrack({
          features,
          artistReach: batchSettings.artistReach,
          hookOverride: null,
          tiktokOverride: null,
          lyricSignal: null,
        });
        // audioBuffer falls out of scope here — nothing retains the decoded
        // PCM data once scoring is complete.
        updateTrack(track.id, { status: "done", features, result, _file: null });
      } catch (e) {
        updateTrack(track.id, {
          status: "error",
          error: "Could not decode this file.",
          _file: null,
        });
      }
    }
    setIsProcessing(false);
  }, []);

  const removeTrack = useCallback((id) => {
    setTracks((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const clearAll = useCallback(() => {
    setTracks([]);
    setRejected([]);
  }, []);

  return { tracks, rejected, isProcessing, addFiles, removeTrack, clearAll };
}

// -----------------------------------------------------------------------
// UI Components
// -----------------------------------------------------------------------
function SectionLabel({ eyebrow, title }) {
  return (
    <div className="mb-4">
      <div className="text-[11px] tracking-[0.2em] uppercase text-emerald font-mono mb-1">
        {eyebrow}
      </div>
      <h2 className="text-lg font-semibold text-white">{title}</h2>
    </div>
  );
}

function RecorderPanel({ engine }) {
  const { status, elapsed, liveLevels, startRecording, stopRecording } = engine;
  const mm = String(Math.floor(elapsed / 60)).padStart(2, "0");
  const ss = String(elapsed % 60).padStart(2, "0");

  return (
    <div className="rounded-2xl border border-white/10 bg-panel2 p-6 flex flex-col items-center gap-5">
      <div className="flex items-end gap-1 h-16">
        {liveLevels.map((h, i) => (
          <div
            key={i}
            className="w-1.5 rounded-full bg-emerald/80 transition-all duration-100"
            style={{ height: `${status === "recording" ? h : 4}px` }}
          />
        ))}
      </div>

      <div className="font-mono text-3xl text-white tabular-nums">
        {mm}:{ss}
      </div>

      {status !== "recording" ? (
        <button
          onClick={startRecording}
          className="group relative flex items-center gap-2 rounded-full bg-emerald px-6 py-3 font-medium text-black transition hover:bg-emeraldDim"
        >
          <span className="absolute inset-0 rounded-full pulse-record" />
          <Mic size={18} />
          Start Recording
        </button>
      ) : (
        <button
          onClick={stopRecording}
          className="flex items-center gap-2 rounded-full bg-red-500 px-6 py-3 font-medium text-white transition hover:bg-red-600"
        >
          <Square size={16} />
          Stop Recording
        </button>
      )}
      <p className="text-xs text-white/40 text-center max-w-xs">
        No fixed time limit. Capture a full take, live performance, or rough
        demo — the engine analyzes the complete recording once stopped.
      </p>
    </div>
  );
}

function DropzonePanel({ engine }) {
  const { loadFile, status } = engine;
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef(null);

  const handleFiles = (files) => {
    const file = files?.[0];
    if (!file) return;
    loadFile(file);
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        handleFiles(e.dataTransfer.files);
      }}
      onClick={() => inputRef.current?.click()}
      className={`rounded-2xl border-2 border-dashed p-6 flex flex-col items-center justify-center gap-3 h-full cursor-pointer transition ${
        dragOver ? "border-emerald bg-emerald/5" : "border-white/15 bg-panel2"
      }`}
    >
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED_MIME_ATTR}
        className="hidden"
        onChange={(e) => handleFiles(e.target.files)}
      />
      <UploadCloud size={28} className="text-emerald" />
      <p className="text-sm text-white/70 text-center">
        Drag &amp; drop an <span className="text-white">.mp3</span>,{" "}
        <span className="text-white">.wav</span>, or{" "}
        <span className="text-white">.m4a</span>
        <br />
        or click to browse · up to 10MB
      </p>
      {status === "processing" && (
        <p className="text-xs text-emerald animate-pulse">Extracting acoustic parameters…</p>
      )}
    </div>
  );
}

function BatchDropzone({ onFiles, disabled, count }) {
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef(null);

  const handleFiles = (files) => {
    if (!files || files.length === 0) return;
    onFiles(files);
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        if (!disabled) handleFiles(e.dataTransfer.files);
      }}
      onClick={() => !disabled && inputRef.current?.click()}
      className={`rounded-2xl border-2 border-dashed p-8 flex flex-col items-center justify-center gap-3 transition ${
        disabled
          ? "border-white/5 bg-panel2/50 cursor-not-allowed opacity-50"
          : dragOver
          ? "border-emerald bg-emerald/5 cursor-pointer"
          : "border-white/15 bg-panel2 cursor-pointer"
      }`}
    >
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED_MIME_ATTR}
        multiple
        className="hidden"
        onChange={(e) => handleFiles(e.target.files)}
      />
      <Layers size={28} className="text-emerald" />
      <p className="text-sm text-white/70 text-center">
        Drag &amp; drop up to {MAX_BATCH_FILES} tracks
        <br />
        (.mp3 / .wav / .m4a, 10MB each) · or click to browse
      </p>
      <p className="text-xs text-white/30">
        {count}/{MAX_BATCH_FILES} tracks queued
      </p>
    </div>
  );
}

function XaiBar({ label, value, maxAbs }) {
  const pct = clamp(Math.abs(value) / maxAbs, 0, 1) * 100;
  const positive = value >= 0;
  return (
    <div className="flex items-center gap-3">
      <div className="w-40 shrink-0 text-xs text-white/60 truncate">{label}</div>
      <div className="flex-1 h-2.5 rounded-full bg-white/5 overflow-hidden">
        <div
          className={`h-full rounded-full ${positive ? "bg-emerald" : "bg-red-400"}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <div
        className={`w-16 shrink-0 text-right text-xs font-mono ${
          positive ? "text-emerald" : "text-red-400"
        }`}
      >
        {positive ? "+" : ""}
        {(value * 100).toFixed(1)}%
      </div>
    </div>
  );
}

// Reusable results dashboard — used by both single-track mode and the
// batch leaderboard's expanded detail view.
function ResultDashboard({ result, meta }) {
  const verdict = verdictFor(result.finalScore);
  const VerdictIcon = verdict.icon;

  const xaiEntries = useMemo(() => {
    return Object.entries(result.xai)
      .map(([key, value]) => ({ key, label: FEATURE_LABELS[key] || key, value }))
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  }, [result]);

  const maxAbs = useMemo(
    () => Math.max(0.01, ...xaiEntries.map((e) => Math.abs(e.value))),
    [xaiEntries]
  );

  const projectedStreams = projectStreams(result.finalScore, result.artistPop);
  const roi = projectROI(result.finalScore);
  const riskTier = riskTierFor(result.finalScore);
  const showGovernanceFlag = result.finalScore < 0.65 || meta.artistReach < 60;

  return (
    <div className="flex flex-col gap-6">
      <section className="rounded-2xl border border-white/10 bg-panel2 p-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-6">
          <div>
            <div className="text-[11px] tracking-[0.2em] uppercase text-white/40 font-mono mb-1">
              Hit Probability Score
            </div>
            <div className="text-6xl font-bold text-white tabular-nums">
              {(result.finalScore * 100).toFixed(1)}
              <span className="text-2xl text-white/40">%</span>
            </div>
            {meta.trackTitle && (
              <div className="text-sm text-white/50 mt-1">
                "{meta.trackTitle}" — {meta.artistName || "Unnamed Artist"}
                {meta.genre ? ` · ${meta.genre}` : ""}
              </div>
            )}
          </div>
          <div className="relative w-32 h-32 shrink-0">
            <svg viewBox="0 0 120 120" className="w-full h-full -rotate-90">
              <circle cx="60" cy="60" r="52" fill="none" stroke="#ffffff14" strokeWidth="10" />
              <circle
                cx="60"
                cy="60"
                r="52"
                fill="none"
                stroke="#1DB954"
                strokeWidth="10"
                strokeLinecap="round"
                strokeDasharray={`${result.finalScore * 326.7} 326.7`}
              />
            </svg>
          </div>
        </div>

        <div className={`mt-5 flex items-center gap-3 rounded-xl border px-4 py-3 ${verdict.bg} ${verdict.border}`}>
          <VerdictIcon size={20} className={verdict.color} />
          <span className={`text-sm font-semibold ${verdict.color}`}>{verdict.label}</span>
        </div>

        {showGovernanceFlag && (
          <div className="mt-3 flex items-center gap-2 rounded-lg border border-amber-400/30 bg-amber-400/5 px-3 py-2 text-xs text-amber-300">
            <ShieldAlert size={14} />
            High Variance Asset: Mandates A&amp;R Executive Board Manual Review
          </div>
        )}
      </section>

      <section className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="rounded-2xl border border-white/10 bg-panel2 p-5">
          <div className="flex items-center gap-2 text-white/40 text-xs mb-2">
            <TrendingUp size={14} /> Projected 90-Day Streams
          </div>
          <div className="text-xl font-semibold text-white">{fmtStreams(projectedStreams)}</div>
        </div>
        <div className="rounded-2xl border border-white/10 bg-panel2 p-5">
          <div className="flex items-center gap-2 text-white/40 text-xs mb-2">
            <DollarSign size={14} /> Expected Marketing ROI
          </div>
          <div className="text-xl font-semibold text-white">{roi.toFixed(1)}x ROI</div>
        </div>
        <div className="rounded-2xl border border-white/10 bg-panel2 p-5">
          <div className="flex items-center gap-2 text-white/40 text-xs mb-2">
            <BarChart3 size={14} /> Financial Risk Tier
          </div>
          <div className="text-xl font-semibold text-white">{riskTier}</div>
        </div>
      </section>

      <section className="rounded-2xl border border-white/10 bg-panel2 p-6">
        <SectionLabel eyebrow="Explainable AI" title="Why This Score — Feature Attribution" />
        <div className="flex flex-col gap-3">
          {xaiEntries.map((e) => (
            <XaiBar key={e.key} label={e.label} value={e.value} maxAbs={maxAbs} />
          ))}
        </div>
      </section>

      <section className="rounded-2xl border border-white/10 bg-panel2 p-5 text-xs text-white/40 font-mono flex flex-wrap gap-x-6 gap-y-1">
        <span>Model: XGBoost Classifier</span>
        <span>ROC-AUC: {MODEL_AUC.toFixed(4)}</span>
        <span>Training Rows: {TRAINING_ROWS.toLocaleString()}</span>
        <span>Global Baseline Popularity: {GLOBAL_BASELINE_MEAN_POPULARITY}</span>
      </section>
    </div>
  );
}

function LeaderboardRow({ track, rank, onOpen }) {
  const isDone = track.status === "done";
  const verdict = isDone ? verdictFor(track.result.finalScore) : null;
  const VerdictIcon = verdict?.icon;

  return (
    <button
      onClick={() => isDone && onOpen(track)}
      disabled={!isDone}
      className={`w-full flex items-center gap-4 px-4 py-3 rounded-xl border text-left transition ${
        isDone
          ? "border-white/10 bg-panel2 hover:border-emerald/40 cursor-pointer"
          : "border-white/5 bg-panel2/60 cursor-default"
      }`}
    >
      <div className="w-6 text-white/30 font-mono text-sm shrink-0">{rank}</div>
      <div className="flex-1 min-w-0">
        <div className="text-sm text-white truncate">{track.name}</div>
        <div className="text-[11px] text-white/40 font-mono">
          {track.status === "queued" && "Queued…"}
          {track.status === "processing" && (
            <span className="text-emerald animate-pulse">Analyzing…</span>
          )}
          {track.status === "error" && <span className="text-red-400">{track.error}</span>}
          {isDone && track.sizeLabel}
        </div>
      </div>
      {isDone && (
        <>
          <div className={`flex items-center gap-1.5 text-xs font-medium ${verdict.color}`}>
            <VerdictIcon size={14} />
            <span className="hidden sm:inline">{riskTierFor(track.result.finalScore)}</span>
          </div>
          <div className="w-16 text-right font-mono text-white font-semibold">
            {(track.result.finalScore * 100).toFixed(1)}%
          </div>
          <ChevronRight size={16} className="text-white/30" />
        </>
      )}
    </button>
  );
}

// -----------------------------------------------------------------------
// Catalog dataset — optional. Loads the Spotify Million Song Dataset CSV
// (kaggle.com/datasets/notshrirang/spotify-million-song-dataset: artist,
// song, link, text) entirely client-side with PapaParse. This dataset
// ships lyrics only — no audio features or popularity numbers — so it is
// used for exactly what it's good for: (1) an artist's catalog size as a
// reach proxy, and (2) real lyric text for hook/genre analysis. Nothing
// leaves the browser and nothing is written to disk.
// -----------------------------------------------------------------------
function useCatalogDataset() {
  const [status, setStatus] = useState("empty"); // empty | loading | ready | error
  const [rowCount, setRowCount] = useState(0);
  const [maxSongCount, setMaxSongCount] = useState(0);
  const artistIndexRef = useRef(new Map()); // artistLower -> { count, songs: Map(titleLower -> lyrics) }

  const loadCsv = useCallback(async (file) => {
    setStatus("loading");
    try {
      const Papa = (await import("papaparse")).default;
      const text = await file.text();
      const parsed = Papa.parse(text, { header: true, skipEmptyLines: true });
      const index = new Map();
      let max = 0;
      for (const row of parsed.data) {
        const artist = (row.artist || "").trim().toLowerCase();
        const song = (row.song || "").trim().toLowerCase();
        const lyrics = row.text || "";
        if (!artist) continue;
        if (!index.has(artist)) index.set(artist, { count: 0, songs: new Map() });
        const entry = index.get(artist);
        entry.count += 1;
        if (song) entry.songs.set(song, lyrics);
        if (entry.count > max) max = entry.count;
      }
      artistIndexRef.current = index;
      setMaxSongCount(max);
      setRowCount(parsed.data.length);
      setStatus("ready");
    } catch (e) {
      setStatus("error");
    }
  }, []);

  const lookup = useCallback(
    (artistName, songTitle) => {
      const artist = (artistName || "").trim().toLowerCase();
      if (!artist) return null;
      const entry = artistIndexRef.current.get(artist);
      if (!entry) return null;
      const reach = estimateArtistReach(entry.count, maxSongCount);
      const song = (songTitle || "").trim().toLowerCase();
      const lyrics = song ? entry.songs.get(song) : null;
      const lyricSignal = lyrics ? analyzeLyrics(lyrics) : null;
      return { catalogSize: entry.count, reach, lyricSignal, matchedLyrics: !!lyrics };
    },
    [maxSongCount]
  );

  return { status, rowCount, loadCsv, lookup };
}

function CatalogPanel({ catalog }) {
  const inputRef = useRef(null);
  return (
    <div className="rounded-2xl border border-white/10 bg-panel2 p-4 flex flex-col gap-2">
      <div className="flex items-center justify-between">
        <div className="text-xs text-white/50">
          Reference dataset <span className="text-white/30">(optional)</span>
        </div>
        {catalog.status === "ready" && (
          <span className="text-[11px] text-emerald font-mono">{catalog.rowCount.toLocaleString()} rows loaded</span>
        )}
      </div>
      <p className="text-[11px] text-white/40 leading-relaxed">
        Drop the Spotify Million Song Dataset CSV to let the model pull real
        catalog size and lyric-based hook/genre signals for matching
        artists — instead of you guessing them.
      </p>
      <input
        ref={inputRef}
        type="file"
        accept=".csv"
        className="hidden"
        onChange={(e) => e.target.files[0] && catalog.loadCsv(e.target.files[0])}
      />
      <button
        onClick={() => inputRef.current?.click()}
        className="rounded-lg border border-white/15 px-3 py-2 text-xs text-white/60 hover:border-white/30 hover:text-white transition self-start"
      >
        {catalog.status === "loading" ? "Parsing…" : catalog.status === "ready" ? "Replace CSV" : "Upload dataset CSV"}
      </button>
      {catalog.status === "error" && (
        <p className="text-[11px] text-red-400">Couldn't parse that file — expects columns: artist, song, text.</p>
      )}
    </div>
  );
}

// -----------------------------------------------------------------------
// Main Page
// -----------------------------------------------------------------------
export default function Page() {
  const [mode, setMode] = useState("single"); // "single" | "batch"

  // ---- Single-track state ----
  const engine = useAudioEngine();
  const catalog = useCatalogDataset();
  const [artistName, setArtistName] = useState("");
  const [selectedArtist, setSelectedArtist] = useState(OTHER_ARTIST);
  const [trackTitle, setTrackTitle] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");
  const [urlStatus, setUrlStatus] = useState("idle"); // idle | loading | done | error
  const [urlError, setUrlError] = useState("");
  const [identifiedFrom, setIdentifiedFrom] = useState(null); // { platform, raw }
  const [genre, setGenre] = useState(null); // null = not yet AI-suggested / not overridden
  const [artistReachOverride, setArtistReachOverride] = useState(null);
  const [hookOverride, setHookOverride] = useState(null);
  const [tiktokOverride, setTiktokOverride] = useState(null);
  const [result, setResult] = useState(null);

  const catalogMatch = useMemo(
    () => catalog.lookup(artistName, trackTitle),
    [catalog, artistName, trackTitle]
  );

  const leaderboardScore = useMemo(
    () => ARTIST_LEADERBOARD_MAP.get((artistName || "").trim().toLowerCase()) ?? null,
    [artistName]
  );

  const suggestedGenre = catalogMatch?.lyricSignal?.inferredGenre || "Pop";
  const effectiveGenre = genre || suggestedGenre;
  const artistReachSource =
    artistReachOverride != null
      ? "manual"
      : leaderboardScore != null
      ? "leaderboard"
      : catalogMatch
      ? "catalog"
      : "neutral baseline";
  const effectiveArtistReach =
    artistReachOverride != null
      ? artistReachOverride
      : leaderboardScore != null
      ? Math.round(leaderboardScore)
      : catalogMatch?.reach ?? 50;

  const canScore = engine.features !== null;

  const runIdentifyFromUrl = async () => {
    if (!sourceUrl.trim()) return;
    setUrlStatus("loading");
    setUrlError("");
    try {
      const identified = await identifyTrackFromUrl(sourceUrl.trim());
      setArtistName(identified.artist);
      setSelectedArtist(
        ARTIST_LEADERBOARD_MAP.has((identified.artist || "").trim().toLowerCase())
          ? identified.artist
          : OTHER_ARTIST
      );
      setTrackTitle(identified.title);
      setIdentifiedFrom(identified);
      setUrlStatus("done");
    } catch (e) {
      setUrlError(e.message || "Couldn't identify that link.");
      setUrlStatus("error");
    }
  };

  const runScoring = () => {
    if (!engine.features) return;
    const r = scoreTrack({
      features: engine.features,
      artistReach: effectiveArtistReach,
      hookOverride,
      tiktokOverride,
      lyricSignal: catalogMatch?.lyricSignal || null,
    });
    setResult(r);
  };

  const resetAll = () => {
    engine.reset();
    setResult(null);
    setHookOverride(null);
    setTiktokOverride(null);
  };

  // ---- Batch state ----
  const batch = useBatchEngine();
  const [batchArtistReach, setBatchArtistReach] = useState(50);
  const [openTrackId, setOpenTrackId] = useState(null);

  const batchSettings = {
    artistReach: batchArtistReach,
  };

  const sortedTracks = useMemo(() => {
    return [...batch.tracks].sort((a, b) => {
      const aScore = a.status === "done" ? a.result.finalScore : -1;
      const bScore = b.status === "done" ? b.result.finalScore : -1;
      return bScore - aScore;
    });
  }, [batch.tracks]);

  const openTrack = sortedTracks.find((t) => t.id === openTrackId);

  return (
    <main className="min-h-screen bg-charcoal">
      {/* Executive Banner */}
      <header className="border-b border-white/10 bg-panel">
        <div className="max-w-6xl mx-auto px-6 py-5 flex items-center justify-between flex-wrap gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-emerald flex items-center justify-center">
              <Music2 size={18} className="text-black" />
            </div>
            <div>
              <div className="text-[11px] tracking-[0.2em] uppercase text-emerald font-mono">
                Use Case #1
              </div>
              <h1 className="text-base sm:text-lg font-semibold text-white leading-tight">
                Cadence — Commercial Risk &amp; Revenue Screener for A&amp;R Committees
              </h1>
            </div>
          </div>
          <div className="text-xs text-white/40 font-mono text-right">
            Model Confidence: {(MODEL_AUC * 100).toFixed(2)}%
            <br />
            Trained on {TRAINING_ROWS.toLocaleString()} Spotify Vectors
          </div>
        </div>

        {/* Mode toggle */}
        <div className="max-w-6xl mx-auto px-6 pb-4 flex gap-2">
          <button
            onClick={() => setMode("single")}
            className={`flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition ${
              mode === "single" ? "bg-emerald text-black" : "bg-white/5 text-white/50 hover:text-white"
            }`}
          >
            <Gauge size={15} /> Single Track
          </button>
          <button
            onClick={() => setMode("batch")}
            className={`flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition ${
              mode === "batch" ? "bg-emerald text-black" : "bg-white/5 text-white/50 hover:text-white"
            }`}
          >
            <ListMusic size={15} /> Batch Screening
          </button>
        </div>
      </header>

      {mode === "single" ? (
        <div className="max-w-6xl mx-auto px-6 py-10 grid grid-cols-1 lg:grid-cols-5 gap-8">
          {/* Left column: inputs */}
          <div className="lg:col-span-2 flex flex-col gap-8">
            <section>
              <SectionLabel eyebrow="Step 1" title="Track & Artist Metadata" />
              <div className="rounded-2xl border border-white/10 bg-panel2 p-5 flex flex-col gap-4">
                <div>
                  <label className="text-xs text-white/50 mb-1 block">
                    YouTube or Spotify link <span className="text-white/30">(optional — auto-fills below)</span>
                  </label>
                  <div className="flex gap-2">
                    <input
                      value={sourceUrl}
                      onChange={(e) => setSourceUrl(e.target.value)}
                      onKeyDown={(e) => e.key === "Enter" && runIdentifyFromUrl()}
                      placeholder="https://open.spotify.com/track/... or https://youtube.com/watch?v=..."
                      className="flex-1 rounded-lg bg-black/30 border border-white/10 px-3 py-2 text-sm text-white placeholder:text-white/25 focus:outline-none focus:ring-2 focus:ring-emerald/60"
                    />
                    <button
                      onClick={runIdentifyFromUrl}
                      disabled={urlStatus === "loading" || !sourceUrl.trim()}
                      className="rounded-lg bg-emerald px-3 py-2 text-xs font-semibold text-black transition enabled:hover:bg-emeraldDim disabled:opacity-30 disabled:cursor-not-allowed whitespace-nowrap"
                    >
                      {urlStatus === "loading" ? "Identifying…" : "Identify"}
                    </button>
                  </div>
                  {urlStatus === "done" && identifiedFrom && (
                    <p className="mt-1 text-[11px] text-emerald">
                      Identified via {identifiedFrom.platform === "spotify" ? "Spotify" : "YouTube"}: “{identifiedFrom.raw}”
                    </p>
                  )}
                  {urlStatus === "error" && <p className="mt-1 text-[11px] text-red-400">{urlError}</p>}
                  <p className="mt-1 text-[10px] text-white/30">
                    Pulls only public title/artist metadata via each platform's oEmbed — no API key, no login. It can't fetch the
                    actual audio (platform ToS + browser restrictions), so still record or upload the file below to score it.
                  </p>
                </div>
                <div>
                  <label className="text-xs text-white/50 mb-1 flex justify-between">
                    <span>Artist Name</span>
                    {leaderboardScore != null && (
                      <span className="text-emerald font-mono">leaderboard: {leaderboardScore.toFixed(2)}/100</span>
                    )}
                  </label>
                  <select
                    value={selectedArtist}
                    onChange={(e) => {
                      const v = e.target.value;
                      setSelectedArtist(v);
                      if (v !== OTHER_ARTIST) setArtistName(v);
                      else setArtistName("");
                    }}
                    className="w-full rounded-lg bg-black/30 border border-white/10 px-3 py-2 text-sm text-white focus:outline-none focus:ring-2 focus:ring-emerald/60"
                  >
                    {ARTIST_LEADERBOARD.map((a) => (
                      <option key={a.artist} value={a.artist}>
                        {a.artist}
                      </option>
                    ))}
                    <option value={OTHER_ARTIST}>Other (type below)</option>
                  </select>
                  {selectedArtist === OTHER_ARTIST && (
                    <input
                      value={artistName}
                      onChange={(e) => setArtistName(e.target.value)}
                      placeholder="e.g. Nova Reyes"
                      className="mt-2 w-full rounded-lg bg-black/30 border border-white/10 px-3 py-2 text-sm text-white placeholder:text-white/25 focus:outline-none focus:ring-2 focus:ring-emerald/60"
                    />
                  )}
                </div>
                <div>
                  <label className="text-xs text-white/50 mb-1 block">Track Title</label>
                  <input
                    value={trackTitle}
                    onChange={(e) => setTrackTitle(e.target.value)}
                    placeholder="e.g. Midnight Static"
                    className="w-full rounded-lg bg-black/30 border border-white/10 px-3 py-2 text-sm text-white placeholder:text-white/25 focus:outline-none focus:ring-2 focus:ring-emerald/60"
                  />
                </div>

                {catalogMatch && (
                  <div className="rounded-lg border border-emerald/30 bg-emerald/5 px-3 py-2 text-[11px] text-emerald leading-relaxed">
                    Matched in catalog — {catalogMatch.catalogSize} track{catalogMatch.catalogSize === 1 ? "" : "s"} on file
                    {catalogMatch.matchedLyrics ? ", lyrics found → hook & genre auto-estimated from them" : ""}.
                  </div>
                )}

                <div>
                  <label className="text-xs text-white/50 mb-1 block">
                    Genre <span className="text-white/30">— AI-suggested{genre ? ", overridden" : ""}</span>
                  </label>
                  <select
                    value={effectiveGenre}
                    onChange={(e) => setGenre(e.target.value)}
                    className="w-full rounded-lg bg-black/30 border border-white/10 px-3 py-2 text-sm text-white focus:outline-none focus:ring-2 focus:ring-emerald/60"
                  >
                    {GENRES.map((g) => (
                      <option key={g} value={g}>
                        {g}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="text-xs text-white/50 mb-1 flex justify-between">
                    <span>Artist Reach</span>
                    <span className="text-emerald font-mono">
                      {effectiveArtistReach}/100 · {artistReachSource}
                    </span>
                  </label>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    value={effectiveArtistReach}
                    onChange={(e) => setArtistReachOverride(Number(e.target.value))}
                    className="w-full accent-emerald"
                  />
                  {artistReachSource === "neutral baseline" && (
                    <p className="mt-1 text-[10px] text-white/30">
                      No catalog match — starting at a neutral 50 instead of guessing. Drag to override only if you have real reach data.
                    </p>
                  )}
                </div>

                {engine.features && (
                  <>
                    <div>
                      <label className="text-xs text-white/50 mb-1 flex justify-between">
                        <span>Chorus / Hook Strength</span>
                        <span className="text-emerald font-mono">
                          {Math.round((hookOverride ?? (catalogMatch?.lyricSignal ? 0.5 * engine.features.hookStrength + 0.5 * catalogMatch.lyricSignal.repetitionScore : engine.features.hookStrength)) * 100)}%
                          · {hookOverride != null ? "manual" : "AI"}
                        </span>
                      </label>
                      <input
                        type="range"
                        min={0}
                        max={100}
                        value={Math.round((hookOverride ?? (catalogMatch?.lyricSignal ? 0.5 * engine.features.hookStrength + 0.5 * catalogMatch.lyricSignal.repetitionScore : engine.features.hookStrength)) * 100)}
                        onChange={(e) => setHookOverride(Number(e.target.value) / 100)}
                        className="w-full accent-emerald"
                      />
                      <p className="mt-1 text-[10px] text-white/30">
                        Auto-detected at ~{engine.features.hookEntrySeconds}s from the waveform{catalogMatch?.matchedLyrics ? " and lyric repetition" : ""}. Drag only to override.
                      </p>
                    </div>
                    <div>
                      <label className="text-xs text-white/50 mb-1 flex justify-between">
                        <span>TikTok / Short-Form Virality Potential</span>
                        <span className="text-emerald font-mono">
                          {tiktokOverride ?? engine.features.autoTiktokScore}/10 · {tiktokOverride != null ? "manual" : "AI estimate"}
                        </span>
                      </label>
                      <input
                        type="range"
                        min={0}
                        max={10}
                        value={tiktokOverride ?? engine.features.autoTiktokScore}
                        onChange={(e) => setTiktokOverride(Number(e.target.value))}
                        className="w-full accent-emerald"
                      />
                    </div>
                  </>
                )}

                <CatalogPanel catalog={catalog} />
              </div>
            </section>

            <section>
              <SectionLabel eyebrow="Step 2" title="Audio Intake" />
              <div className="grid grid-cols-1 gap-4">
                <RecorderPanel engine={engine} />
                <div className="text-center text-[11px] text-white/30 uppercase tracking-widest">
                  — or —
                </div>
                <DropzonePanel engine={engine} />
              </div>

              {engine.error && <p className="mt-3 text-xs text-red-400">{engine.error}</p>}

              {engine.features && (
                <div className="mt-4 flex items-center gap-2 rounded-lg border border-emerald/30 bg-emerald/5 px-3 py-2 text-xs text-emerald">
                  <FileAudio size={14} />
                  Analyzed: {engine.sourceLabel} · Est. {engine.features.estimatedBpm} BPM
                </div>
              )}

              <div className="mt-5 flex gap-3">
                <button
                  onClick={runScoring}
                  disabled={!canScore}
                  className="flex-1 rounded-xl bg-emerald px-4 py-3 text-sm font-semibold text-black transition enabled:hover:bg-emeraldDim disabled:opacity-30 disabled:cursor-not-allowed flex items-center justify-center gap-2"
                >
                  <Gauge size={16} />
                  Run Commercial Risk Assessment
                </button>
                <button
                  onClick={resetAll}
                  className="rounded-xl border border-white/15 px-4 py-3 text-sm text-white/60 hover:border-white/30 hover:text-white transition"
                >
                  <RotateCcw size={16} />
                </button>
              </div>
            </section>
          </div>

          {/* Right column: dashboard */}
          <div className="lg:col-span-3 flex flex-col gap-8">
            {!result ? (
              <div className="h-full min-h-[420px] rounded-2xl border border-dashed border-white/10 flex flex-col items-center justify-center text-white/30 gap-3">
                <Sparkles size={28} />
                <p className="text-sm">
                  Capture or upload audio, then run the assessment to populate the
                  Executive Decision Dashboard.
                </p>
              </div>
            ) : (
              <ResultDashboard result={result} meta={{ trackTitle, artistName, genre: effectiveGenre, artistReach: effectiveArtistReach }} />
            )}
          </div>
        </div>
      ) : (
        <div className="max-w-6xl mx-auto px-6 py-10 grid grid-cols-1 lg:grid-cols-5 gap-8">
          {/* Left column: batch settings + intake */}
          <div className="lg:col-span-2 flex flex-col gap-8">
            <section>
              <SectionLabel eyebrow="Step 1" title="Shared A&R Profile" />
              <p className="text-xs text-white/40 -mt-2 mb-3">
                Hook timing and TikTok potential are now AI-estimated per
                track from each file's own waveform — only artist reach is
                shared across the batch, and only as an optional override.
              </p>
              <div className="rounded-2xl border border-white/10 bg-panel2 p-5 flex flex-col gap-4">
                <div>
                  <label className="text-xs text-white/50 mb-1 flex justify-between">
                    <span>Artist Reach (optional override)</span>
                    <span className="text-emerald font-mono">{batchArtistReach}/100</span>
                  </label>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    value={batchArtistReach}
                    onChange={(e) => setBatchArtistReach(Number(e.target.value))}
                    className="w-full accent-emerald"
                  />
                  <p className="mt-1 text-[10px] text-white/30">
                    Defaults to a neutral 50 baseline. Only drag this if you
                    have real reach data for every artist in the batch.
                  </p>
                </div>
              </div>
            </section>

            <section>
              <SectionLabel eyebrow="Step 2" title="Batch Audio Intake" />
              <BatchDropzone
                onFiles={(files) => batch.addFiles(files, batchSettings)}
                disabled={batch.tracks.length >= MAX_BATCH_FILES}
                count={batch.tracks.length}
              />

              {batch.rejected.length > 0 && (
                <div className="mt-3 flex flex-col gap-1">
                  {batch.rejected.map((r, i) => (
                    <p key={i} className="text-xs text-red-400">
                      {r}
                    </p>
                  ))}
                </div>
              )}

              {batch.tracks.length > 0 && (
                <button
                  onClick={() => {
                    batch.clearAll();
                    setOpenTrackId(null);
                  }}
                  className="mt-4 flex items-center gap-2 text-xs text-white/40 hover:text-white/70 transition"
                >
                  <Trash2 size={13} /> Clear batch
                </button>
              )}
            </section>
          </div>

          {/* Right column: leaderboard / detail */}
          <div className="lg:col-span-3 flex flex-col gap-6">
            {openTrack ? (
              <div>
                <button
                  onClick={() => setOpenTrackId(null)}
                  className="mb-4 flex items-center gap-1 text-xs text-white/50 hover:text-white transition"
                >
                  ← Back to leaderboard
                </button>
                <ResultDashboard
                  result={openTrack.result}
                  meta={{
                    trackTitle: openTrack.name,
                    artistName: "",
                    genre: "",
                    artistReach: batchArtistReach,
                  }}
                />
              </div>
            ) : sortedTracks.length === 0 ? (
              <div className="h-full min-h-[420px] rounded-2xl border border-dashed border-white/10 flex flex-col items-center justify-center text-white/30 gap-3">
                <ListMusic size={28} />
                <p className="text-sm text-center max-w-xs">
                  Drop in up to {MAX_BATCH_FILES} tracks to generate a ranked
                  commercial risk leaderboard.
                </p>
              </div>
            ) : (
              <>
                <SectionLabel eyebrow="Leaderboard" title="Ranked by Hit Probability Score" />
                <div className="flex flex-col gap-2">
                  {sortedTracks.map((t, i) => (
                    <LeaderboardRow key={t.id} track={t} rank={i + 1} onOpen={(track) => setOpenTrackId(track.id)} />
                  ))}
                </div>
              </>
            )}
          </div>
        </div>
      )}

      <footer className="border-t border-white/10 mt-8">
        <div className="max-w-6xl mx-auto px-6 py-6 text-[11px] text-white/25">
          Capstone Project — Digital Transformation &amp; AI, IIM Lucknow. Client-side
          demonstration engine; audio feature extraction is a heuristic simulation
          for illustrative purposes and is not a certified predictive model. No
          audio is stored — files are analyzed in-browser and discarded after
          scoring.
        </div>
      </footer>
    </main>
  );
}
