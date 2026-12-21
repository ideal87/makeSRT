# Claude Desktop scheduled tasks

These are the prompts of the Claude Desktop (Code tab) scheduled tasks that drive the
weekly Sunday workflow. Claude Desktop keeps each one at
`%USERPROFILE%\.claude\scheduled-tasks\<task-id>\SKILL.md`. The copies here let
another machine recover them.

They are Claude Desktop scheduled tasks, not Windows Task Scheduler jobs. They must
run locally, because the YouTube OAuth token (`token.json`) and `.env` only exist
on this machine, and YouTube throttles or blocks cloud IPs.

| Task id | Title | When (local time) | Cron | What it runs |
|---|---|---|---|---|
| `check-for-extra-translation-run` | Get timestamp an set it vine translation | Sunday ~12:02 AM (Sat 23:58 + up to ~4 min jitter) | `58 23 * * 6` | `set_timestamp_shift.py --date <today>`: saves the clip's livestream offset as the sermon's Timestamp Shift on the VVC site |
| `final-srt-upload-to-youtube` | Final SRT Upload To Youtube | Sunday 5:00 PM (+ up to ~2 min jitter) | `0 17 * * 0` | `weekly_upload.ps1`: fetch the TTS SRT and m4a, shift them onto the short sermon video, upload English captions |

## Recreating them on a new machine

1. Clone this repo to `C:\Projects\Transcribe\makeSRT`. The prompts use that path.
   If you clone it somewhere else, edit the path in the prompts.
2. Set up the repo itself:
   - `pip install -r requirements.txt`
   - Install ffmpeg and node, both on PATH. yt-dlp uses node as its JS runtime.
   - Copy `.env` with `VVC_EMAIL` and `VVC_PASSWORD`.
   - Run `python auth.py` once to create the YouTube token.
3. In Claude Desktop, open the Code tab with this folder as the project. Ask Claude to create
   each scheduled task from the matching `SKILL.md` here, with the task id, title
   and cron from the table above. You can also make them in the app's Scheduled
   tasks UI and paste in the prompt body, without the `---` frontmatter.
   Another way is to copy each `<task-id>` folder into
   `%USERPROFILE%\.claude\scheduled-tasks\` and then set the schedule in the app.
4. `check-for-extra-translation-run` looks for the recording in
   `C:\Users\annam\Downloads`. Change that path in its prompt if the user folder
   is different.
5. Test each task once with "Run now", or run the scripts directly:
   `powershell -ExecutionPolicy Bypass -File weekly_upload.ps1 -DryRun` and
   `python set_timestamp_shift.py --date <YYYYMMDD>`.

## Keeping these copies current

If you change a prompt in the app, copy its `SKILL.md` back here and commit the change.

## weekly_upload.ps1 exit codes the task relies on

- `0`: done.
- `3`: not ready yet. The SRT or m4a isn't on the site, or the short video isn't on YouTube. The task retries every 30 minutes, up to 4 times.
- Anything else: failed. The task stops and reports the error.

If the short video is up under a title the finder doesn't recognise, run it by hand:
`weekly_upload.ps1 -Video <youtube url>`.
