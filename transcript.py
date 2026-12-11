import re
from youtube_transcript_api import YouTubeTranscriptApi

ID_PATTERNS = [
    r"youtube\.com/watch\?v=([^&]+)",
    r"youtu\.be/([^?&]+)",
    r"youtube\.com/embed/([^?&]+)",
    r"youtube\.com/shorts/([^?&]+)",
]


def extract_video_id(url):
    for pattern in ID_PATTERNS:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def fetch_transcript(video_id):
    """Return (text, error). One of them is always None."""
    try:
        snippets = YouTubeTranscriptApi().fetch(video_id)
        return " ".join(s.text for s in snippets), None
    except Exception as e:
        return None, str(e)


def load_video_transcript(url):
    video_id = extract_video_id(url)
    if not video_id:
        raise ValueError("That doesn't look like a valid YouTube URL.")

    text, error = fetch_transcript(video_id)
    if text:
        return text

    raise RuntimeError(
        f"Couldn't get the transcript automatically ({error}). "
        "Try uploading a transcript as a .txt file instead."
    )
