---
name: final-srt-upload-to-youtube
description: Final SRT Upload To Youtube
---

Run weekly_upload.ps1 for today's date. If it exits 3 (SRT or m4a not ready), wait 30 minutes and retry, up to 4 times. Before uploading, check that the matched YouTube title starts with today's date as YYYY-MM-DD and contains [. Otherwise stop without uploading. When done, send me a notification with the video title and URL, the number of cuts and their positions, and the cue count. If anything failed, include the error.