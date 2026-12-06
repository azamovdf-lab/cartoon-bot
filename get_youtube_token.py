"""Run ONCE on your own computer to connect the bot to your YouTube channel.

1. pip install google-auth-oauthlib
2. Put the client_secret.json you downloaded from Google Cloud next to this file.
3. python get_youtube_token.py
4. A browser opens -> choose the account / channel -> allow.
5. Copy the 3 printed values into GitHub -> Settings -> Secrets -> Actions.
"""
import json

from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.upload",
          "https://www.googleapis.com/auth/youtube.force-ssl",
          "https://www.googleapis.com/auth/yt-analytics.readonly"]

flow = InstalledAppFlow.from_client_secrets_file("client_secret.json", SCOPES)
creds = flow.run_local_server(port=0, prompt="consent", access_type="offline")
cfg = json.load(open("client_secret.json"))
cfg = cfg.get("installed") or cfg.get("web")
print("\nAdd these as GitHub repository secrets:\n")
print("YT_CLIENT_ID     =", cfg["client_id"])
print("YT_CLIENT_SECRET =", cfg["client_secret"])
print("YT_REFRESH_TOKEN =", creds.refresh_token)
