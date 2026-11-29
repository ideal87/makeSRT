"""
Find where this Sunday's sermon clip starts in the livestream and save that offset as
the sermon's "Timestamp Shift" on the VVC translation site (headless).

  1. Pick the sermon date: the Sunday nearest to today (Saturday -> tomorrow,
     Sunday -> today, Wednesday -> the Sunday just past), or --date.
  2. Find the clip in the Downloads folder: a file named "<YYYYMMDD>*" ending in
     .m4a or .mp3 (an .m4a wins when both exist).
  3. Find the "YYYY.MM.DD - 주일예배" livestream on @nwtvmedia and locate where the
     clip starts in it (find_timestamp.py's search, accepting >= 1.5% confidence).
  4. Write the offset to the "<YYYYMMDD> Sunday Sermon" document as
     timestampShift {hours, minutes, seconds} -- the same update the Compile Final
     Outputs panel's check button makes.

Usage:
    python set_timestamp_shift.py                    # nearest Sunday
    python set_timestamp_shift.py --date 20261108
    python set_timestamp_shift.py --dry-run          # find the offset, don't save it
    python set_timestamp_shift.py --audio-dir D:\\clips

Progress goes to stderr and downloads/shift_YYYYMMDD.log; a summary goes to stdout.
Exit codes: 0 = saved (or already saved), 1 = no match at the required confidence,
2 = error, 3 = not ready yet (no clip file, sermon or livestream; retry later).
"""
import argparse
import datetime
import glob
import os
import re
import sys
import tempfile
import traceback

import requests

import fetch_sermon_m4a as site
import find_timestamp as ft

HERE = os.path.dirname(os.path.abspath(__file__))
DOWNLOADS = os.path.join(HERE, "downloads")
DEFAULT_AUDIO_DIR = os.path.join(os.path.expanduser("~"), "Downloads")
MIN_CONFIDENCE = 0.015
AUDIO_EXTS = (".m4a", ".mp3")   # in order of preference

_log_file = None


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)
    if _log_file:
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _log_file.write(f"[{stamp}] {msg}\n")
        _log_file.flush()


def nearest_sunday(today: datetime.date) -> datetime.date:
    """Saturday -> tomorrow, Sunday -> today, Mon-Wed -> the Sunday just past, Thu-Fri -> the next one."""
    back = (today.weekday() + 1) % 7       # days since the last Sunday (0 on Sunday)
    return today - datetime.timedelta(days=back) if back <= 3 else today + datetime.timedelta(days=7 - back)


def find_clip(audio_dir: str, date: str) -> str:
    """
    The largest "<date>*.m4a" in audio_dir, else the largest "<date>*.mp3". TTS renders
    ("... -tts.m4a") are skipped, and the largest file wins because short side clips
    (e.g. an 8 MB "20261108va.mp3" next to the 36 MB sermon) share the date prefix.
    """
    for ext in AUDIO_EXTS:
        matches = [p for p in glob.glob(os.path.join(audio_dir, f"{date}*{ext}"))
                   if os.path.isfile(p) and "-tts" not in os.path.basename(p).lower()]
        if matches:
            return max(matches, key=os.path.getsize)
    raise site.NotReady(f"No {date}*.m4a or {date}*.mp3 in {audio_dir} yet.")


def shift_fields(offset: float) -> dict:
    """Offset in seconds -> the site's {hours, minutes, seconds} (seconds keep milliseconds)."""
    ms = round(offset * 1000)
    hours, rest = divmod(ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    return {"hours": hours, "minutes": minutes, "seconds": rest / 1000}


def read_shift(token: str, sermon_id: str) -> dict | None:
    r = requests.get(f"{site.FIRESTORE}/sermons/{sermon_id}",
                     headers={"Authorization": f"Bearer {token}"}, timeout=site.TIMEOUT)
    if r.status_code != 200:
        raise site.FetchError(f"Could not read the sermon (HTTP {r.status_code}): {r.text[:300]}")
    shift = r.json().get("fields", {}).get("timestampShift", {}).get("mapValue")
    if not shift:
        return None
    fields = shift.get("fields", {})
    num = lambda k: float(next(iter(fields.get(k, {"integerValue": 0}).values())))
    return {"hours": int(num("hours")), "minutes": int(num("minutes")), "seconds": num("seconds")}


def save_shift(token: str, sermon_id: str, shift: dict) -> None:
    """Set timestampShift and updatedAt (server time), like the site's save button."""
    doc = f"{site.FIRESTORE}/sermons/{sermon_id}"
    name = doc.split("/v1/", 1)[1]
    body = {"writes": [{
        "update": {"name": name, "fields": {"timestampShift": {"mapValue": {"fields": {
            "hours": {"integerValue": str(shift["hours"])},
            "minutes": {"integerValue": str(shift["minutes"])},
            "seconds": {"doubleValue": shift["seconds"]},
        }}}}},
        "updateMask": {"fieldPaths": ["timestampShift"]},
        "updateTransforms": [{"fieldPath": "updatedAt", "setToServerValue": "REQUEST_TIME"}],
        "currentDocument": {"exists": True},
    }]}
    base = site.FIRESTORE.rsplit("/documents", 1)[0]
    r = requests.post(f"{base}/documents:commit", headers={"Authorization": f"Bearer {token}"},
                      json=body, timeout=site.TIMEOUT)
    if r.status_code != 200:
        raise site.FetchError(f"Saving the timestamp shift failed (HTTP {r.status_code}): {r.text[:300]}")


def fmt(shift: dict | None) -> str:
    if not shift:
        return "not set"
    return f"{shift['hours']:02d}:{shift['minutes']:02d}:{shift['seconds']:06.3f}"


def run(date: str, audio_dir: str, dry_run: bool) -> int:
    log(f"=== Timestamp shift for {date}{' (dry run)' if dry_run else ''}")
    clip_path = find_clip(audio_dir, date)
    log(f"🎵  Clip: {clip_path}")

    email, password = os.environ.get("VVC_EMAIL"), os.environ.get("VVC_PASSWORD")
    if not email or not password:
        raise site.FetchError("VVC_EMAIL and VVC_PASSWORD must be set (environment or .env file).")
    token = site.sign_in(email, password)
    sermon = next((s for s in site.list_sermons(token, site.DEFAULT_SERIES_ID)
                   if s["title"].strip() == f"{date} Sunday Sermon"), None)
    if not sermon:
        raise site.NotReady(f"No sermon titled '{date} Sunday Sermon' on the site yet.")
    previous = read_shift(token, sermon["id"])
    log(f"📖  Sermon: {sermon['title']} (current shift: {fmt(previous)})")

    clip = ft.load_audio(clip_path, duration=ft.CLIP_DURATION)
    if len(clip) == 0:
        raise ft.FinderError(f"Could not read any audio from {clip_path}")
    video = ft.find_full_audio_video(date)
    if not video:
        raise site.NotReady(f"No livestream with {date} in its title on {ft.CHANNEL_URL} yet.")
    log(f"📺  Livestream: {video['title']}  ({ft.watch_url(video['videoId'])})")
    with tempfile.TemporaryDirectory() as tmp:
        mp3_path = os.path.join(tmp, f"yt_full_{video['videoId']}.mp3")
        log("⬇️  Downloading the livestream's audio (a few minutes)…")
        ft.download_youtube_audio(ft.watch_url(video["videoId"]), mp3_path)
        full_audio = ft.load_audio(mp3_path)

    match, best = ft.search_windows(full_audio, clip, ft.DEFAULT_WINDOW_START, MIN_CONFIDENCE)
    if match is None:
        hint = f" Best guess {ft.seconds_to_hms(best[0], ms=True)} at {best[1]:.2%}." if best else ""
        log(f"❌  No match at {MIN_CONFIDENCE:.1%} confidence or better.{hint} Nothing saved.")
        return 1
    offset, confidence = match
    shift = shift_fields(offset)
    log(f"⏱️  Clip starts at {fmt(shift)} (confidence {confidence:.2%}).")

    if previous and abs((previous["hours"] * 3600 + previous["minutes"] * 60 + previous["seconds"]) - offset) < 0.0005:
        result = "already saved, unchanged"
    elif dry_run:
        result = f"dry run, would change {fmt(previous)} -> {fmt(shift)}"
    else:
        save_shift(token, sermon["id"], shift)
        result = f"saved (was {fmt(previous)})"
    log(f"✅  Timestamp shift {result}.")

    print(f"Sermon:     {sermon['title']}")
    print(f"Clip:       {os.path.basename(clip_path)}")
    print(f"Video:      {video['title']}  {ft.watch_url(video['videoId'], offset)}")
    print(f"Timestamp:  {fmt(shift)} (confidence {confidence:.2%})")
    print(f"Site:       {result}")
    return 0


def main(argv: list[str] | None = None) -> int:
    global _log_file
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    site.load_dotenv(os.path.join(HERE, ".env"))

    parser = argparse.ArgumentParser(description="Find the clip's start in the livestream and save it on the VVC site.")
    parser.add_argument("--date", metavar="YYYYMMDD",
                        default=nearest_sunday(datetime.date.today()).strftime("%Y%m%d"),
                        help="Sermon date (default: the Sunday nearest to today).")
    parser.add_argument("--audio-dir", default=DEFAULT_AUDIO_DIR,
                        help=f"Folder with the clip (default: {DEFAULT_AUDIO_DIR}).")
    parser.add_argument("--dry-run", action="store_true", help="Find the offset but don't save it.")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"\d{8}", args.date):
        parser.error("--date must be YYYYMMDD")

    os.makedirs(DOWNLOADS, exist_ok=True)
    _log_file = open(os.path.join(DOWNLOADS, f"shift_{args.date}.log"), "a", encoding="utf-8")
    try:
        return run(args.date, args.audio_dir, args.dry_run)
    except site.NotReady as e:
        log(f"⏳  Not ready: {e}")
        return 3
    except (site.FetchError, ft.FinderError) as e:
        log(f"error: {e}")
        return 2
    except requests.RequestException as e:
        log(f"error: network problem: {e}")
        return 2
    except Exception:
        log("error: " + traceback.format_exc())
        return 2
    finally:
        _log_file.close()


if __name__ == "__main__":
    sys.exit(main())
