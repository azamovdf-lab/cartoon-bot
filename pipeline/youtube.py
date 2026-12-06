"""YouTube upload + statistics (YouTube Data API v3 + YouTube Analytics API, both free)."""
import datetime as dt
import os

SCOPES = ["https://www.googleapis.com/auth/youtube.upload",
          "https://www.googleapis.com/auth/youtube.force-ssl",
          "https://www.googleapis.com/auth/yt-analytics.readonly"]


def _creds():
    from google.oauth2.credentials import Credentials
    for k in ("YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN"):
        if not os.environ.get(k):
            raise RuntimeError(f"{k} is not set (see README: YouTube setup)")
    return Credentials(None, refresh_token=os.environ["YT_REFRESH_TOKEN"],
                       token_uri="https://oauth2.googleapis.com/token",
                       client_id=os.environ["YT_CLIENT_ID"],
                       client_secret=os.environ["YT_CLIENT_SECRET"], scopes=SCOPES)


def _yt():
    from googleapiclient.discovery import build
    return build("youtube", "v3", credentials=_creds(), cache_discovery=False)


def next_publish_time(hour_utc):
    now = dt.datetime.now(dt.timezone.utc)
    t = now.replace(hour=hour_utc, minute=0, second=0, microsecond=0)
    if t < now + dt.timedelta(hours=1):
        t += dt.timedelta(days=1)
    return t


def upload(video, meta, settings, thumb=None, srt=None, log=print):
    from googleapiclient.http import MediaFileUpload
    yt = _yt()
    publish_at = next_publish_time(settings["publish_hour_utc"])
    status = {"selfDeclaredMadeForKids": settings["made_for_kids"], "privacyStatus": "private"}
    if settings["privacy"] == "public":
        status["publishAt"] = publish_at.strftime("%Y-%m-%dT%H:%M:%SZ")   # scheduled -> goes public
    body = {"snippet": {"title": meta["title"][:100], "description": meta["description"][:4900],
                        "tags": meta.get("tags", [])[:15], "categoryId": settings["category_id"],
                        "defaultLanguage": settings["default_language"],
                        "defaultAudioLanguage": settings["default_language"]},
            "status": status}
    media = MediaFileUpload(str(video), chunksize=16 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        st, resp = req.next_chunk()
        if st:
            log(f"  upload {int(st.progress() * 100)}%")
    vid = resp["id"]
    notes = []
    if thumb:
        try:   # custom thumbnails need a phone-verified channel
            yt.thumbnails().set(videoId=vid, media_body=MediaFileUpload(str(thumb))).execute()
        except Exception as e:
            notes.append(f"thumbnail skipped: {str(e)[:120]}")
    if srt:
        try:
            yt.captions().insert(part="snippet", body={"snippet": {"videoId": vid, "language": "en",
                                                                   "name": "English"}},
                                 media_body=MediaFileUpload(str(srt), mimetype="application/octet-stream")).execute()
        except Exception as e:
            notes.append(f"captions skipped: {str(e)[:120]}")
    return {"id": vid, "publish_at": status.get("publishAt") or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "notes": notes}


def fetch_stats(video_ids):
    """Views/likes/status for our videos + channel totals + watch-time analytics."""
    yt = _yt()
    stats = {}
    for i in range(0, len(video_ids), 50):
        r = yt.videos().list(part="statistics,status,snippet", id=",".join(video_ids[i:i + 50])).execute()
        for it in r.get("items", []):
            s = it.get("statistics", {})
            stats[it["id"]] = {"views": int(s.get("viewCount", 0)), "likes": int(s.get("likeCount", 0)),
                               "comments": int(s.get("commentCount", 0)),
                               "privacy": it["status"]["privacyStatus"],
                               "published_at": it["snippet"].get("publishedAt")}
    ch = yt.channels().list(part="statistics,snippet", mine=True).execute().get("items", [{}])[0]
    channel = {"title": ch.get("snippet", {}).get("title"),
               **{k: int(v) for k, v in ch.get("statistics", {}).items() if v.isdigit()}}

    try:   # watch time per video (needs yt-analytics scope)
        from googleapiclient.discovery import build
        ya = build("youtubeAnalytics", "v2", credentials=_creds(), cache_discovery=False)
        end = dt.date.today().isoformat()
        for i in range(0, len(video_ids), 200):
            r = ya.reports().query(ids="channel==MINE", startDate="2020-01-01", endDate=end,
                                   metrics="views,estimatedMinutesWatched,averageViewDuration,averageViewPercentage",
                                   dimensions="video", filters="video==" + ",".join(video_ids[i:i + 200]),
                                   maxResults=200).execute()
            for row in r.get("rows", []):
                vid = row[0]
                if vid in stats:
                    stats[vid].update({"minutes_watched": row[2], "avg_view_sec": row[3],
                                       "avg_view_pct": row[4]})
    except Exception as e:
        print("analytics API skipped:", str(e)[:150])
    return stats, channel
