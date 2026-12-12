import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby, pairwise
from math import isclose

from pydantic import BaseModel, Field

from speaker_diarization import SpeakerInterval

UNKNOWN_SPEAKER = "Говорящий не определён"
NON_WORD = re.compile(r"[^\w]+|_", re.UNICODE)
# ASR and diarization estimate speech boundaries independently.
WORD_BOUNDARY_TOLERANCE = 0.15
SHORT_SWITCH_DURATION = 0.85
PHRASE_PAUSE = 0.55
SHORT_REPLIES = {"ага", "аха", "да", "жок", "нет", "ооба", "рахмат", "спасибо", "ээ"}
SAME_SPEAKER_PAUSE = 3.0
INTRODUCTION_WINDOW = 90
SENTENCE_END = re.compile(r"[.!?…](?:[»”\"')\]]*)$")
NAME_WORD = r"[A-ZА-ЯЁҢҮӨ][a-zа-яёңүө]+(?:[-’'][A-ZА-ЯЁҢҮӨ]?[a-zа-яёңүө]+)*"
PERSON_NAME = rf"(?P<name>{NAME_WORD}(?:\s+{NAME_WORD})?)"
SELF_INTRODUCTION = re.compile(
    rf"(?:^|[.!?…]\s+)(?i:меня зовут|мо[её] имя|(?:менин\s+)?(?:атым|ысымым)|my name is)"
    rf"\s*[,–—-]?\s+{PERSON_NAME}\b"
)
INTRODUCTION_PROMPT = re.compile(
    r"таанышып\s+(?:алалы|алсак)|атыңыз(?:дарды|ды)|ысымыңыз(?:дарды|ды)|"
    r"представьтесь|назовите\s+(?:сво[её]\s+)?имя|please introduce yourselves",
    re.IGNORECASE,
)
INTRODUCTION_RESPONSE = re.compile(
    rf"(?i:менби|я)[?,.!\s]+(?:(?i:ооба|да)[?,.!\s]+)?{PERSON_NAME}[.!…]?"
)
NAME_AND_AGE = re.compile(
    rf"{PERSON_NAME}\s*,?\s+(?:(?:мне|мага)\s+)?(?P<age>\d{{1,3}})"
    r"(?:те|та|де|да|тө|то|дө|до|\s+(?:жаш(?:та(?:мын)?)?|год(?:а)?|лет|years? old))?[.!…]?"
)
NAME_ONLY = re.compile(rf"{PERSON_NAME}[.!…]?")
FIRST_PERSON_AGE = re.compile(
    r"(?i:(?:жашым|мне|мага)\s+\d{1,3}(?:те|та|де|да|тө|то|дө|до|\s+лет)?|"
    r"\d{1,3}\s+жаштамын)[.!…]?"
)
NON_NAMES = {
    "аз", "да", "давайте", "жаш", "жашым", "мага", "мне", "нет", "ооба",
    "рахмат", "сиз", "спасибо", "эже", "эжеке",
}


class TimedText(BaseModel):
    text: str
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)


class SourceSegment(TimedText):
    words: list[TimedText] | None = None


@dataclass
class TranscriptTurn:
    start: float
    text: str
    speaker: str


def apply_speaker_names(turns: Sequence[TranscriptTurn]) -> None:
    candidates = defaultdict(Counter)
    names_by_turn = {}
    spelling = {}
    introduction_until = -1.0
    for index, turn in enumerate(turns):
        text = turn.text.lstrip('«"“')
        if INTRODUCTION_PROMPT.search(text):
            introduction_until = turn.start + INTRODUCTION_WINDOW
        if turn.speaker == UNKNOWN_SPEAKER:
            continue

        matches = list(SELF_INTRODUCTION.finditer(text))
        if not matches and turn.start <= introduction_until:
            match = INTRODUCTION_RESPONSE.fullmatch(text)
            if match is None:
                age_match = NAME_AND_AGE.fullmatch(text)
                if age_match is not None and 1 <= int(age_match["age"]) <= 120:
                    match = age_match
            if match is None and index + 1 < len(turns):
                following = turns[index + 1]
                if (following.speaker == turn.speaker
                        and following.start - turn.start <= SAME_SPEAKER_PAUSE
                        and FIRST_PERSON_AGE.fullmatch(following.text)):
                    match = NAME_ONLY.fullmatch(text)
            if match is not None:
                matches.append(match)

        keys = set()
        for match in matches:
            name = " ".join(match["name"].split())
            if all(part.casefold() not in NON_NAMES for part in name.split()):
                key = name.casefold()
                keys.add(key)
                spelling.setdefault(key, name)
        if keys:
            candidates[turn.speaker].update(keys)
            if len(keys) == 1:
                names_by_turn[index] = spelling[next(iter(keys))]

    # A single short introduction can fall into a cluster with a different voice.
    # Keep that name on the introduction until a separate turn corroborates it.
    voices_per_name = Counter(key for names in candidates.values() for key in names)
    names_by_speaker = {
        speaker: spelling[key]
        for speaker, names in candidates.items()
        if len(names) == 1
        for key, count in names.items()
        if count >= 2 and voices_per_name[key] == 1
    }
    for index, turn in enumerate(turns):
        turn.speaker = names_by_turn.get(index, names_by_speaker.get(turn.speaker, turn.speaker))


def aligned_tokens(segment: SourceSegment):
    tokens = list(re.finditer(r"\S+", segment.text))
    token_texts = [NON_WORD.sub("", token[0].casefold()) for token in tokens]
    words = []
    word_ends = []
    word_texts = []
    for word in segment.words or []:
        if text := NON_WORD.sub("", word.text.casefold()):
            words.append(word)
            word_texts.append(text)
            word_ends.append((word_ends[-1] if word_ends else 0) + len(text))

    if not words or "".join(word_texts) != "".join(token_texts):
        return

    offset = 0
    for token, text in zip(tokens, token_texts):
        if text:
            first = words[bisect_right(word_ends, offset)]
            offset += len(text)
            last = words[bisect_left(word_ends, offset)]
            yield token.start(), first.start, last.end


def stabilize_speakers(
    text: str, tokens: Sequence[tuple[int, float, float]], speakers: Sequence[str],
) -> list[str]:
    offsets = [offset for offset, _, _ in tokens] + [len(text)]
    words = [text[start:stop].rstrip() for start, stop in pairwise(offsets)]
    boundaries = [0]
    for index in range(1, len(tokens)):
        pause = tokens[index][1] - tokens[index - 1][2]
        if pause > PHRASE_PAUSE or SENTENCE_END.search(words[index - 1]):
            boundaries.append(index)
    boundaries.append(len(tokens))

    stabilized = list(speakers)
    for first, last in pairwise(boundaries):
        runs = []
        for speaker, group in groupby(range(first, last), key=speakers.__getitem__):
            start = next(group)
            stop = max(group, default=start) + 1
            duration = tokens[stop - 1][2] - tokens[start][1]
            runs.append((start, stop, speaker, duration))

        for index, (start, stop, speaker, duration) in enumerate(runs):
            if stop - start > 2 or duration > SHORT_SWITCH_DURATION:
                continue
            normalized = [NON_WORD.sub("", word.casefold()) for word in words[start:stop]]
            if any(word in SHORT_REPLIES or word.isnumeric() for word in normalized):
                continue

            left = runs[index - 1] if index > 0 else None
            right = runs[index + 1] if index + 1 < len(runs) else None
            if left and right:
                if left[2] != right[2]:
                    continue
                replacement = left[2]
            else:
                neighbor = left or right
                if neighbor is None or neighbor[1] - neighbor[0] < 3 or neighbor[3] < 0.9:
                    continue
                # Preserve a voice that continues on the other side of punctuation.
                if (left is None and start > 0 and speakers[start - 1] == speaker
                        and tokens[start][1] - tokens[start - 1][2] <= PHRASE_PAUSE):
                    continue
                if (right is None and stop < len(tokens) and speakers[stop] == speaker
                        and tokens[stop][1] - tokens[stop - 1][2] <= PHRASE_PAUSE):
                    continue
                replacement = neighbor[2]
            if replacement != UNKNOWN_SPEAKER:
                stabilized[start:stop] = [replacement] * (stop - start)
    return stabilized


def format_transcript(
    segments: Sequence[SourceSegment], intervals: Sequence[SpeakerInterval] = (),
) -> tuple[list[TranscriptTurn], str]:
    timeline = sorted(
        (interval for interval in intervals if interval.end > interval.start),
        key=lambda interval: (interval.start, interval.speaker),
    )
    starts = []
    max_ends = []
    for interval in timeline:
        starts.append(interval.start)
        max_ends.append(max(interval.end, max_ends[-1]) if max_ends else interval.end)

    labels = {}

    def speaker_at(start: float, end: float, tolerance: float = 0.0) -> str:
        end = max(start, end)
        first = bisect_left(max_ends, start - tolerance)
        last = bisect_right(starts, end + tolerance)
        overlaps = {}
        distances = {}
        for interval in timeline[first:last]:
            if end == start:
                overlap = float(interval.start <= start < interval.end)
            else:
                overlap = min(end, interval.end) - max(start, interval.start)
            if overlap > 0:
                overlaps[interval.speaker] = overlaps.get(interval.speaker, 0) + overlap
            elif tolerance:
                distance = max(start - interval.end, interval.start - end, 0.0)
                distances[interval.speaker] = min(distances.get(interval.speaker, tolerance), distance)

        scores = overlaps or {speaker: -distance for speaker, distance in distances.items()}
        if not scores:
            return UNKNOWN_SPEAKER
        speaker = max(scores, key=scores.__getitem__)
        if sum(isclose(score, scores[speaker], abs_tol=1e-6) for score in scores.values()) > 1:
            return UNKNOWN_SPEAKER
        if speaker not in labels:
            labels[speaker] = f"Говорящий {len(labels) + 1}"
        return labels[speaker]

    turns = []
    ends = []
    for segment in segments:
        if not segment.text.strip():
            continue

        tokens = list(aligned_tokens(segment)) if timeline else []
        if not tokens:
            speaker = speaker_at(segment.start, segment.end)
            turns.append(TranscriptTurn(segment.start, segment.text.strip(), speaker))
            ends.append(segment.end)
            continue

        speakers = stabilize_speakers(
            segment.text, tokens,
            [speaker_at(start, end, WORD_BOUNDARY_TOLERANCE) for _, start, end in tokens],
        )

        _, start, end = tokens[0]
        previous = speakers[0]
        offset = 0
        for (boundary, token_start, token_end), speaker in zip(tokens[1:], speakers[1:]):
            if speaker != previous:
                turns.append(TranscriptTurn(start, segment.text[offset:boundary].strip(), previous))
                ends.append(end)
                offset, start, previous = boundary, token_start, speaker
            end = token_end
        turns.append(TranscriptTurn(start, segment.text[offset:].strip(), previous))
        ends.append(end)

    if not turns:
        return [], "empty"
    if not any(turn.speaker != UNKNOWN_SPEAKER for turn in turns):
        return turns, "unavailable"
    apply_speaker_names(turns)

    merged = []
    previous_end = 0.0
    for turn, end in zip(turns, ends):
        if (merged and turn.speaker != UNKNOWN_SPEAKER and turn.speaker == merged[-1].speaker
                and turn.start - previous_end <= SAME_SPEAKER_PAUSE):
            merged[-1].text += " " + turn.text
        else:
            merged.append(turn)
        previous_end = end

    if any(turn.speaker == UNKNOWN_SPEAKER for turn in turns):
        return merged, "partial"
    return merged, "ok"
