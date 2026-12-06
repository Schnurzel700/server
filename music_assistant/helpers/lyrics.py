"""Helpers for processing lyrics."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import NamedTuple

from music_assistant_models.media_items.metadata import (
    MediaItemLyrics,
    MediaItemLyricsLine,
    MediaItemLyricsWord,
)

# LRC ID tags such as [ar:Artist] or [ti:Title] have a key that never starts with a digit,
# which distinguishes them from the [mm:ss.xx] timestamp tags on actual lyric lines.
# Also matches colon-less comment lines like [#some comment].
_LRC_ID_TAG_RE = re.compile(r"^\[(?:[a-zA-Z#][a-zA-Z0-9_]*:[^\]]*|#[^\]]*)\]\s*$")

# a single [mm:ss.xx] timestamp tag (the fraction separator may be . or :)
_LRC_TIMESTAMP_RE = re.compile(r"\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]")

# one or more (optionally whitespace separated) timestamp tags at the start of a lyric line
_LRC_TIMESTAMP_BLOCK_RE = re.compile(r"^((?:\[\d{1,3}:\d{1,2}(?:[.:]\d{1,3})?\]\s*)+)(.*)$")

# enhanced LRC word timing tags such as <00:22.00>, which would render as literal text
# when the file is reduced to line-synced lyrics
_LRC_WORD_TIMING_RE = re.compile(r"<\d{1,3}:\d{1,2}(?:[.:]\d{1,3})?>\s?")

# enhanced LRC word timing tag with its timestamp captured
_LRC_WORD_TAG_RE = re.compile(r"<(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)>")

# LRC offset tag, applied once to every timestamp in the file
_LRC_OFFSET_RE = re.compile(r"^\[offset:([+-]?\d+)\]$")


class TrackLyrics(NamedTuple):
    """The lyrics of one track, in the forms a provider can deliver."""

    plain: str | None = None
    lrc: str | None = None
    word: list[MediaItemLyrics] | None = None

    @property
    def has_timed(self) -> bool:
        """Whether any timed lyrics are present."""
        return bool(self.lrc or self.word)


def normalize_lrc_lyrics(lrc_lyrics: str | None) -> str | None:
    """
    Normalize LRC formatted lyrics into simple, chronologically sorted LRC.

    Strips ID/metadata tag lines (e.g. [ar:...], [ti:...]) and word timing tags,
    and expands lines with multiple timestamps (repeating lyrics such as a chorus)
    into one line per timestamp, so clients only need a minimal LRC parser.

    :param lrc_lyrics: The LRC formatted lyrics to normalize, may be None.
    """
    if not lrc_lyrics:
        return lrc_lyrics
    entries: list[tuple[float, str]] = []
    # untimed lines inherit the previous timestamp so the (stable) sort keeps them in place
    last_time = 0.0
    for line in lrc_lyrics.splitlines():
        if _LRC_ID_TAG_RE.match(line.strip()):
            continue
        for time, lyric_line in _expand_line(_LRC_WORD_TIMING_RE.sub("", line)):
            last_time = time if time is not None else last_time
            entries.append((last_time, lyric_line))
    entries.sort(key=lambda entry: entry[0])
    return "\n".join(entry[1] for entry in entries).strip("\n") or None


def extract_lrc_lyrics(lyrics: str | None) -> str | None:
    """
    Return the given plain lyrics text if it is LRC formatted, None otherwise.

    :param lyrics: The plain lyrics text to inspect, may be None.
    """
    if not lyrics:
        return None
    stripped_lines = (line.strip() for line in lyrics.splitlines())
    content_lines = [line for line in stripped_lines if line and not _LRC_ID_TAG_RE.match(line)]
    if not content_lines:
        return None
    timestamped = sum(1 for line in content_lines if _LRC_TIMESTAMP_BLOCK_RE.match(line))
    # require most lines to carry a leading timestamp to avoid false positives on
    # plain lyrics that merely mention something like [2:30] somewhere in the text
    if timestamped * 2 < len(content_lines):
        return None
    return lyrics


def parse_enhanced_lrc(lyrics: str | None) -> MediaItemLyrics | None:
    """
    Parse enhanced LRC into a word-level lyrics document.

    Only lines with at least one ``<mm:ss.xx>`` word timing are returned, so a
    plain LRC file yields None and keeps using the line-level representation.
    The ``[offset:]`` tag is applied to every timestamp. A line with several
    line timestamps keeps the first one, since the word timings are absolute.

    :param lyrics: The LRC text to parse, may be None.
    """
    if not lyrics:
        return None
    # [offset:] is file-wide metadata and may appear anywhere, including after
    # the lines it corrects.
    offset_ms = _lrc_offset_ms(lyrics)
    lines: list[MediaItemLyricsLine] = []
    for raw_line in lyrics.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _LRC_OFFSET_RE.match(line):
            continue
        if _LRC_ID_TAG_RE.match(line):
            continue
        block_match = _LRC_TIMESTAMP_BLOCK_RE.match(line)
        if not block_match:
            continue
        timestamp = _LRC_TIMESTAMP_RE.search(block_match.group(1))
        if timestamp is None:
            continue
        words = _parse_lrc_words(block_match.group(2), offset_ms)
        if not words:
            continue
        lines.append(
            MediaItemLyricsLine(
                text="".join(word.text for word in words),
                start=_timestamp_to_seconds(timestamp) + offset_ms / 1000,
                words=words,
            )
        )
    if not lines:
        return None
    lines.sort(key=lambda item: item.start)
    return MediaItemLyrics(lines=lines)


def _expand_line(line: str) -> list[tuple[float | None, str]]:
    """Expand a lyric line into (time, line) entries, one per leading timestamp."""
    block_match = _LRC_TIMESTAMP_BLOCK_RE.match(line)
    if not block_match:
        return [(None, line)]
    timestamps = list(_LRC_TIMESTAMP_RE.finditer(block_match.group(1)))
    if len(timestamps) == 1:
        return [(_timestamp_to_seconds(timestamps[0]), line)]
    text = block_match.group(2)
    return [
        (_timestamp_to_seconds(ts), f"{ts.group(0)}{text}")
        for ts in sorted(timestamps, key=_timestamp_to_seconds)
    ]


def _timestamp_to_seconds(timestamp: re.Match[str]) -> float:
    """Return the time in seconds represented by a matched timestamp tag."""
    minutes = int(timestamp.group(1))
    seconds = float(timestamp.group(2).replace(":", "."))
    return minutes * 60 + seconds


def _lrc_offset_ms(lyrics: str) -> int:
    """Return the file-wide offset tag of an LRC document, in milliseconds."""
    offset = 0
    for raw_line in lyrics.splitlines():
        if match := _LRC_OFFSET_RE.match(raw_line.strip()):
            offset = int(match.group(1))
    return offset


def _parse_lrc_words(body: str, offset_ms: int) -> list[MediaItemLyricsWord]:
    """Return the timed word slices of one enhanced LRC line."""
    tags = list(_LRC_WORD_TAG_RE.finditer(body))
    if not tags:
        return []
    words: list[MediaItemLyricsWord] = []
    for index, tag in enumerate(tags):
        end = tags[index + 1].start() if index + 1 < len(tags) else len(body)
        text = body[tag.end() : end]
        if index == 0:
            text = body[: tag.start()] + text
        words.append(
            MediaItemLyricsWord(
                text=text,
                start=_lrc_word_seconds(tag) + offset_ms / 1000,
            )
        )
    # trim the line ends while keeping the word texts a concatenation of the line
    words[0] = replace(words[0], text=words[0].text.lstrip())
    words[-1] = replace(words[-1], text=words[-1].text.rstrip())
    return [word for word in words if word.text]


def _lrc_word_seconds(tag: re.Match[str]) -> float:
    """Return the time in seconds of a matched enhanced LRC word tag."""
    return int(tag.group(1)) * 60 + float(tag.group(2).replace(":", "."))


def convert_to_lrc_lyrics(lyrics: list[tuple[str, int]]) -> str:
    """
    Convert lyrics to LRC format.

    :param lyrics: A list of (text, timestamp in ms) pairs.
    """

    def format_line(text: str, ms: int) -> str | None:
        if ms < 0:
            return None

        mins, ms = divmod(ms, 60_000)
        secs, ms = divmod(ms, 1_000)

        if mins > 99:
            return None

        # Replace newline and carriage return and strip leading/trailing whitespace
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ").strip()

        return f"[{mins:02d}:{secs:02d}.{ms // 10:02d}]{text}"

    return "\n".join(line for text, ms in lyrics if (line := format_line(text, ms)) is not None)
