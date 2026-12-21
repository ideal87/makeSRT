---
name: check-for-extra-translation-run
description: Find today's recording, locate its start in the livestream, and save it as the sermon's Timestamp Shift
---

1. Find today's recording in C:\Users\annam\Downloads. Files are named with a YYYYMMDD date prefix in local time, e.g. "20261129va.mp3" or "20261011 주일예배.m4a". Match `<today YYYYMMDD>*` (.mp3 or .m4a). Report each match's name, size and modified time (and duration if ffprobe is available). Do NOT upload, transcribe, or send the file anywhere. If no file matches today's date, say so and stop (skip step 2).

2. Find where that recording starts in today's YouTube livestream and save it as the sermon's Timestamp Shift on the Vine Translation site, using the makeSRT script (the same save the "Compile Final Outputs" ✓ button makes). In PowerShell, from C:\Projects\Transcribe\makeSRT:

   $env:PYTHONIOENCODING = 'utf-8'; python set_timestamp_shift.py --date <today YYYYMMDD>

   It picks the clip from ~/Downloads (largest <date>*.m4a, else largest <date>*.mp3), signs in to the site with VVC_EMAIL / VVC_PASSWORD from makeSRT's .env, finds the "<date> Sunday Sermon" sermon, finds the "YYYY.MM.DD - 주일예배" livestream on @nwtvmedia, downloads its audio, locates the clip (needs >= 1.5% confidence) and saves the offset. It can take several minutes; use a 10-minute timeout. Its log is in downloads\shift_<date>.log.
   Exit codes: 0 = saved (or already saved), 1 = no confident match (nothing saved), 2 = error, 3 = not ready yet (no clip, sermon or livestream).
   Report the Sermon, Clip, Video, Timestamp and Site lines from stdout (Site shows the previous value). On a non-zero exit, report the last few stderr lines. If credentials are missing, report that; do not search for keys. Do not run it more than once, do not use the browser to change the site, and do not upload captions or run weekly_live_upload.py.