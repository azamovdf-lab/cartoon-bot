# Bolt's Big Questions: free automated kids' science Shorts

Every day GitHub Actions (free) runs this pipeline:

1. **Stats**: YouTube API pulls views for past videos.
2. **Topic**: a learning algorithm (UCB1 bandit) picks the category that performs best, while still testing others (`pipeline/planner.py`).
3. **Script**: Gemini (free API) writes 5 drafts; an AI judge scores them for funny / clear / correct / safe and the best one wins (`pipeline/shorts_writer.py`).
4. **AI video clips**: the shot list is sent to **Kaggle's free GPU** (`kaggle/gpu_clips.py`). SDXL draws the background, your hero image is placed on it, and **Wan 2.2** animates it. Each clip starts from the last frame of the previous one, so motion stays smooth.
5. **Voices**: Kokoro TTS (free, open source).
6. **Render**: FFmpeg makes a 1080×1920 Short with big captions and ducked music.
7. **Upload**: YouTube Data API, Made for Kids.
8. **Dashboard data** is committed to `docs/data/` (GitHub Pages).

## Setup (once)

| Secret (GitHub → Settings → Secrets → Actions) | Where to get it |
|---|---|
| `GEMINI_API_KEY` | aistudio.google.com → Get API key (free) |
| `KAGGLE_API_TOKEN` | kaggle.com → Settings → API Tokens → Generate New Token (starts with KGAT_) |
| `YT_CLIENT_ID`, `YT_CLIENT_SECRET`, `YT_REFRESH_TOKEN` | Google Cloud: enable YouTube Data API v3 + YouTube Analytics API, create an OAuth "Desktop app" client, download `client_secret.json`, run `python get_youtube_token.py`. **Publish the OAuth app ("In production")**, otherwise the token expires after 7 days. |

Your hero: put a transparent PNG at `assets/characters/hero.png` (make it with ChatGPT/Gemini, remove the background with remove.bg). Optional music: `assets/music/*.mp3` (YouTube Audio Library).

## Run
- **Actions → Daily Shorts → Run workflow** with `mode = benchmark` first. This tests which free video model is fastest on Kaggle; put the winner in `config/settings.yaml → shorts.video_model`.
- `mode = mock`: a full offline test without GPU or upload.
- After that it runs on its own every day.

Notes: uploads from an unverified Google API project stay **private** until Google's API audit; until then, switch them to public in YouTube Studio. Kaggle's free GPU quota is about 30 h/week.
