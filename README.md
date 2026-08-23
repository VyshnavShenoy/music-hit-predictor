# Cadence — AI Hit Song Predictor & Commercial Risk Engine

**Use Case #1: Predictive Commercial Risk Assessment for A&R Executive Committees**
Capstone Project — Digital Transformation & AI, IIM Lucknow

A single-page Next.js app that scores a track's commercial hit potential using
hardcoded XGBoost feature weights (89,740-track Spotify training set,
ROC-AUC 0.9147), live microphone capture or drag-and-drop audio upload
(single track or batch), and an explainable-AI attribution breakdown — all
running 100% client-side.

## Run locally

```bash
npm install
npm run dev
```

Then open http://localhost:3000

## Deploy to Vercel

**Option A — CLI**
```bash
npm install -g vercel
vercel
vercel --prod
```

**Option B — Git**
1. Push this folder to a new GitHub repo (keep the `app/` folder structure intact).
2. Go to https://vercel.com/new and import the repo.
3. Framework preset: Next.js (auto-detected). No environment variables needed.
4. Click Deploy.

No API keys, no backend, no database — everything (audio analysis and
scoring) runs in the browser via the Web Audio API. Uploaded/recorded audio
is decoded, analyzed, and discarded in-memory — nothing is persisted or sent
to a server.

## Modes

- **Single Track** — record via mic (no time limit) or upload one file. The
  three inputs that used to require a manual guess — artist reach, chorus/
  hook timing, and TikTok virality — are now AI-estimated by default and
  only editable as an override; see below.
- **Batch Screening** — drag in up to 10 tracks at once (`.mp3`/`.wav`/`.m4a`,
  10MB max each). Hook timing and TikTok potential are computed per track
  from each file's own waveform (no shared manual guess applied to every
  file); only artist reach remains a single shared, optional override.
  Results land in a ranked leaderboard sorted by Hit Probability Score —
  click any row to expand the full per-track dashboard.

## How the scoring engine works

1. **Audio capture** — microphone recording or an uploaded `.mp3`/`.wav`/`.m4a`
   file is decoded with the Web Audio API.
2. **Signal analysis** — RMS loudness (kept as a full envelope, not just an
   average), zero-crossing rate, spectral centroid/band energy, and a
   simple envelope-based BPM estimate are computed from the raw waveform.
3. **Feature mapping** — those raw measurements are mapped into a 0–1 feature
   space (danceability, energy, valence, acousticness, etc.) using
   deterministic heuristics — see `deriveAudioFeatures()` in `app/page.jsx`.
4. **AI estimation layer (new)** — the three previously-manual inputs are
   now derived from real signal instead of a blind guess:
   - **Chorus/hook timing** — `detectHookFromEnvelope()` runs a self-
     similarity autocorrelation over the energy envelope to find the most
     repeated section (proxy for the chorus) and the first point energy
     rises well above baseline (proxy for where the hook lands). Every
     track gets this automatically, with zero metadata required.
   - **TikTok / short-form virality** — `computeAutoTiktokScore()` blends
     that hook strength with energy variance and (when available) lyric
     brevity into a 0–10 estimate, replacing the old "just pick a number"
     slider default.
   - **Artist reach** — three tiers, in priority order: (1) a **curated
     leaderboard** of ~50 known artists with real ranked platform-scale
     scores, selectable from a dropdown (`ARTIST_LEADERBOARD` in
     `app/page.jsx`, backed by an O(1) `Map` lookup) — picking a name here
     gives the most accurate reach signal available; (2) if the artist
     isn't on that list, `estimateArtistReach()` falls back to the
     lyrics-catalog log-scale estimate described below; (3) with no match
     anywhere, it starts at a neutral 50 instead of forcing a guess. An
     "Other" option in the dropdown reveals a free-text field for any
     artist not on the curated list.
5. **Optional dataset-driven boost** — drop in the CSV from
   [Kaggle: Spotify Million Song Dataset](https://www.kaggle.com/datasets/notshrirang/spotify-million-song-dataset)
   (`artist, song, link, text`) via the "Reference dataset" uploader.
   Parsing happens entirely client-side with PapaParse; nothing is
   uploaded anywhere. When the typed artist/title matches a row, the app
   also runs `analyzeLyrics()` on the real lyric text to find the most-
   repeated line (chorus proxy) and its position, and a lightweight
   keyword genre classifier — both feed into the hook and genre fields
   as AI suggestions you can still override.

   **Note on this specific dataset**: it ships lyrics only — no audio
   features and no popularity numbers — so it's used for exactly what it's
   good for (catalog size as a reach proxy, real lyric text for hook/genre
   signal). It does not and cannot supply `danceability`, `energy`, etc.;
   those still come from your uploaded/recorded audio. If you want a
   dataset that also carries real audio-feature/popularity columns to
   replace the hardcoded `WEIGHTS` table below, look at Kaggle's
   ["Spotify Tracks Dataset"](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
   instead.
6. **Weighted scoring** — features are combined with the hardcoded model
   weights, plus adjustments derived from the hook-strength and TikTok
   estimates above, to produce the final Hit Probability Score. Every
   result now also carries a `provenance` object stating whether each of
   the three inputs came from the catalog, the audio/lyrics AI estimate,
   or a manual override — shown in the dashboard so nothing pretends to be
   more "AI" than it actually is.

## Identify a track from a YouTube or Spotify link

Paste a link into the "YouTube or Spotify link" field on Step 1 and hit
Identify. This calls each platform's public **oEmbed** endpoint —
`youtube.com/oembed` / `open.spotify.com/oembed` — which needs no API key
and no login, and returns only public title/author metadata (never the
audio itself). The response is parsed to split "Artist - Track (Official
Video)"-style titles into clean `artist` / `title` fields, which then
auto-fill the form and feed straight into the catalog lookup above.

**What this can't do**: fetch the actual audio. Downloading a stream from
either platform client-side isn't technically possible under browser CORS
for the media itself, and isn't permitted under either platform's terms of
service — so the link only saves you typing the artist/title; you still
record or upload the audio file to get an actual score.

> Note: this is a demonstration/simulation engine built for a business
> strategy presentation. The audio feature extraction and the AI
> estimation layer above are heuristic DSP/NLP approximations, not
> certified, peer-reviewed predictive models — the UI and README stay
> transparent about this for anyone evaluating the deck. The
> `artist_avg_popularity` weight (58.13%) still dominates the score by
> design, mirroring the real dataset's feature importance ranking — worth
> calling out as a finding in your presentation, alongside how much less
> of that weight now rests on a manual guess.

## Tech stack

- Next.js 14 (App Router) + React 18
- Tailwind CSS
- lucide-react icons
- Web Audio API (MediaRecorder, AnalyserNode, OfflineAudioContext)
# music-hit-predictor
# music-hit-predictor
# music-hit-predictor
