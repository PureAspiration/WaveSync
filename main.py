import os
import subprocess
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import maximum_filter1d
from scipy.signal import oaconvolve, butter, filtfilt


# ── Configuration ─────────────────────────────────────────────────────────────

AUDIO_FILE = "audio.m4a"
# AUDIO_START_TIME = None
AUDIO_START_TIME = "2026:11:27 04:27:00Z"

VIDEO_FOLDER = "videos"

AUDIO_WINDOW = 600  # seconds either side to attempt match
# Seconds of audio to match with, from the start of each video. None uses the whole video, which is the most
# reliable. A number such as 60 is faster, but a wrong match is then more likely to pass without a warning
SHOW_SECS = None
PIECE_SECS = 10  # that audio is matched in pieces of about this length
LEEWAY_SECS = 0.01  # how far a piece may sit from its expected place
MIN_CONFIDENCE = 5  # warn if the best place scores less than this many times the average place
SPLIT_SECS = 0.1  # warn about part of a video that fits at least this far from the rest
# shortcut: a part further than this from the rest goes unreported; widen it if bigger gaps turn up
SPLIT_REACH_SECS = 5

# DETERMINED AUTOMATICALLY
# rough_offset = 2770  # best guess of video offset in seconds

"""
Actual video start time = /

FULL AUDIO FILE          |-----------------------------------------------------------------|            
FULL VIDEO FILE                              /-------------------------------|
                         <-- Actual offset -->
                                             <---> Offset discrepancy

                         <---- Rough offset ---->|          This will vary the audio extract position. 
AUDIO EXTRACT                       |--------/---|-------------------|------------|
                                    |<- Window ->|<-- Video used --->|<- Window ->|

VIDEO EXTRACT                                /-------------------|
                                             0       whole video, or SHOW_SECS
                                             (always from start of video file)
Ideally the video extract should be within the audio extract range.
"""


# ── Extract ───────────────────────────────────────────────────────────────────
def extract_audio(input_path, output_path, start_sec=None, duration_sec=None):
    cmd = ["ffmpeg", "-y"]
    if start_sec is not None:
        cmd += ["-ss", str(start_sec)]
    cmd += ["-i", input_path]
    if duration_sec is not None:
        cmd += ["-t", str(duration_sec)]
    cmd += ["-ac", "1", "-ar", "16000", "-vn", output_path]
    subprocess.run(cmd, check=True, capture_output=True)


def load_wav(path):
    rate, data = wavfile.read(path)
    audio = data.astype(np.float32) / np.iinfo(data.dtype).max
    return rate, audio


def get_audio_segments(video_path, rough_offset):
    os.makedirs("processing_output", exist_ok=True)
    extract_audio(video_path, "processing_output/video_audio.wav", duration_sec=SHOW_SECS)
    rate_v, v_raw = load_wav("processing_output/video_audio.wav")

    # Sized by the audio actually there, so a limit longer than the video does not widen the search
    audio_window_min = rough_offset - AUDIO_WINDOW
    audio_window_max = rough_offset + len(v_raw) / rate_v + AUDIO_WINDOW
    audio_extract_duration = audio_window_max - audio_window_min
    extract_start = max(0, audio_window_min)
    if audio_window_max <= 0:
        raise ValueError("Video is outside the recording, check AUDIO_START_TIME")

    extract_audio(AUDIO_FILE, "processing_output/headset_audio.wav",
                  start_sec=extract_start,
                  duration_sec=audio_window_max - extract_start)

    rate_h, h_raw = load_wav("processing_output/headset_audio.wav")
    if h_raw.size == 0:
        raise ValueError("Video is outside the recording, check AUDIO_START_TIME")

    # Pad with silence wherever the window falls outside the recording, so sample 0 is always audio_window_min
    lead = int(round((extract_start - audio_window_min) * rate_h))
    real = h_raw.size
    tail = max(0, int(round(audio_extract_duration * rate_h)) - lead - real)
    h_raw = np.pad(h_raw, (lead, tail))

    # High-pass both waves
    v_clean = normalize(highpass(v_raw, rate_v, cutoff=300))
    h_filtered = highpass(h_raw, rate_h, cutoff=300)
    # The filter rings into the padding. Keep it silent, or matching would judge that faint ringing as real sound
    h_filtered[:lead] = 0
    h_filtered[lead + real:] = 0
    h_clean = normalize(h_filtered)

    return rate_v, rate_h, v_clean, h_clean, audio_window_min, audio_extract_duration


def get_creation_date(filepath):
    return subprocess.run(
        ["exiftool", "-s3", "-CreationDate", filepath],
        capture_output=True,
        text=True
    ).stdout.strip()


def parse_date(value, source):
    """Parse an exiftool date ending in Z or a UTC offset like +13:00."""
    if not value:
        raise ValueError(f"No CreationDate found in '{source}'")
    return datetime.strptime(value, "%Y:%m:%d %H:%M:%S%z")


def parse_duration(s):
    """Parse a duration string like 30s, 2m, 1m30s into seconds."""
    import re
    s = s.strip().lower()
    match = re.fullmatch(r'(?:(\d+)m)?(?:(\d+)s?)?', s)
    if not match or not any(match.groups()):
        raise ValueError(f"Unrecognised duration format: '{s}'. Use e.g. 30s, 2m, 1m30s")
    minutes = int(match.group(1) or 0)
    seconds = int(match.group(2) or 0)
    return minutes * 60 + seconds


def clock(seconds):
    """A place in the video as m:ss."""
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}:{rest:02d}"


# ── Audio Clean up ────────────────────────────────────────────────────────────
def highpass(data, rate, cutoff=300):
    """Remove low-frequency rumble (engine drone)"""
    coef = butter(4, cutoff / (rate / 2), btype="high")
    b, a = coef[0], coef[1]
    return filtfilt(b, a, data)


def normalize(data):
    """Scale to ±1.0 based on peak"""
    peak = np.max(np.abs(data))
    return data / peak if peak > 0 else data


# ── Processing ────────────────────────────────────────────────────────────────
def similarity(recording, piece, energy):
    """How alike the piece and the recording are at each position: 0 unrelated, 1 identical.

    Dividing by the recording's energy there stops a loud stretch from winning just by being loud."""
    piece_energy = np.sum(np.square(piece, dtype=np.float64))
    if piece_energy == 0:
        return np.zeros(energy.size)
    return np.abs(oaconvolve(recording, piece[::-1], mode="valid")) / np.sqrt(energy * piece_energy)


def find_offset_filtered(v_clean, h_clean, rate, rough_offset, window):
    """Find where the video starts in the recording, using the filtered arrays you already have.

    The video audio is matched in pieces of about PIECE_SECS, and a position's score is the pieces' average
    similarity there. Each piece may sit LEEWAY_SECS early or late, because the camera and the recorder drift
    by a few milliseconds, which would cancel out one long match.

    The last value returned lists the parts of the video that fit somewhere else than the rest, as
    (from, to, offset): seconds into the video, and the offset that would suit them. It means the video or the
    recording has a gap or a jump."""

    # All the video audio, unless SHOW_SECS limits it
    # shortcut: camera and recorder drift about 10 ms in 3 minutes, so on videos much longer than that the later
    # pieces miss the leeway and add noise; allow for a drift rate if long videos match badly
    v_seg = v_clean[:rate * SHOW_SECS] if SHOW_SECS else v_clean
    count = max(1, int(len(v_seg) / (PIECE_SECS * rate) + 0.5))
    size = len(v_seg) // count
    pieces = [v_seg[i * size:(i + 1) * size] for i in range(count)]
    slack = round(LEEWAY_SECS * rate)
    lags = len(h_clean) - len(v_seg) + 1

    # Recording energy under a piece, at every position. Silence (and padding) scores 0
    energy = np.concatenate([[0.0], np.cumsum(np.square(h_clean, dtype=np.float64))])
    energy = energy[size:] - energy[:-size]
    energy[energy <= energy.mean() * 1e-6] = np.inf

    scores = np.zeros(lags)
    for i, piece in enumerate(pieces):
        nearby = maximum_filter1d(similarity(h_clean, piece, energy), 2 * slack + 1)
        scores += nearby[i * size:i * size + lags]
    scores /= count
    lag = int(np.argmax(scores))
    peak = scores[lag]

    # Best score over the average one. Skip silence, it would drag the average down and inflate confidence
    heard = scores[scores > 0]
    confidence = peak / heard.mean() if heard.size else 0.0

    # The leeway flattens the top of the peak, so take the exact position from the pieces themselves:
    # their median, counting the ones that match well for more. Each is also compared SPLIT_REACH_SECS either
    # side, to see whether it fits somewhere else
    reach = round(SPLIT_REACH_SECS * rate)
    places, weights, elsewhere = [], [], []
    for i, piece in enumerate(pieces):
        expected = lag + i * size
        low = max(0, expected - reach)
        high = min(energy.size - 1, expected + reach)
        around = similarity(h_clean[low:high + size], piece, energy[low:high + 1])
        first = max(0, expected - slack)
        near = around[first - low:expected + slack + 1 - low]
        places.append(first + int(np.argmax(near)) - i * size)
        weights.append(near.max())
        # How far its best place stands above the others nearby: chance matches reach about 7
        heard_around = around[around > 0]
        standout = around.max() / heard_around.mean() if heard_around.size else 0.0
        elsewhere.append((low + int(np.argmax(around)) - i * size, around.max(), standout))
    order = np.argsort(places)
    running = np.cumsum(np.array(weights)[order])
    exact = places[order[np.searchsorted(running, running[-1] / 2)]]
    offset_seconds = (rough_offset - window) + (exact / rate)

    # A piece is apart when its best place is a clear one, far from the rest, and much better than here
    min_shift = SPLIT_SECS * rate
    apart = []  # [first sample, end sample, place]
    for i, (away, strength, standout) in enumerate(elsewhere):
        if not (standout >= 9 and strength > 2.5 * weights[i] and abs(away - exact) >= min_shift):
            continue
        if apart and apart[-1][1] == i * size and abs(apart[-1][2] - away) < min_shift:
            apart[-1][1] = (i + 1) * size
        else:
            apart.append([i * size, (i + 1) * size, away])
    apart = [(start / rate, end / rate, (rough_offset - window) + away / rate) for start, end, away in apart]

    return offset_seconds, confidence, scores, lag, rate, peak, apart


# ── Plot ──────────────────────────────────────────────────────────────────────
def plot_waveforms(v_clean, h_clean, rate_h, audio_window_min, audio_extract_duration):
    # Clip audio to ±0.5, so it doesn't visually dominate
    h_display = np.clip(h_clean, -0.5, 0.5)

    time_v = np.arange(len(v_clean)) / rate_h
    time_h = np.linspace(0, audio_extract_duration, len(h_clean))

    fig, axes = plt.subplots(3, 1, figsize=(14, 8))
    fig.suptitle("Cleaned Waveform Comparison", fontsize=13)

    # Video waveform
    axes[0].plot(time_v, v_clean, linewidth=0.3, color="#e05c3a")
    axes[0].set_title("Video audio — high-pass filtered")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_ylim(-1, 1)

    # Recording waveform
    axes[1].plot(time_h, h_display, linewidth=0.3, color="#3a7ee0")
    axes[1].set_title(f"Recording audio — high-pass filtered (starting ~{audio_window_min}s)")
    axes[1].set_ylabel("Amplitude")
    axes[1].set_ylim(-0.5, 0.5)

    # Overlay
    h_offset_samples = AUDIO_WINDOW * rate_h
    h_overlay = h_display[h_offset_samples:h_offset_samples + len(v_clean)]
    axes[2].plot(time_v, v_clean, linewidth=0.4, color="#e05c3a", alpha=0.7, label="Video")
    axes[2].plot(time_v, h_overlay, linewidth=0.4, color="#3a7ee0", alpha=0.7, label="Recording")
    axes[2].set_title("Overlaid waveforms — align peaks to determine offset")
    axes[2].set_ylabel("Amplitude")
    axes[2].set_ylim(-1, 1)
    axes[2].legend()

    for ax in axes:
        ax.set_xlabel("Time (seconds)")
        ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig("processing_output/waveform_comparison.png", dpi=150)
    plt.show()


def plot_correlation(corr, lag, rate, offset, peak, rough_offset):
    fig, ax = plt.subplots(figsize=(12, 3))
    times = (np.arange(len(corr)) / rate) - AUDIO_WINDOW

    ax.plot(times, np.abs(corr), linewidth=0.5, color="#3a7ee0")
    ax.axvline(lag / rate - AUDIO_WINDOW, color="#e05c3a", linewidth=1.5,
               label=f"Peak of {peak:.3f} at {offset:.3f}s")
    ax.set_title("Match score", fontweight="bold", pad=15)
    ax.set_xlabel("Time relative to rough offset (seconds)")
    ax.set_ylabel("Match score")
    ax.legend()

    sec_ax = ax.secondary_xaxis("top", functions=(
        lambda x: x + rough_offset,
        lambda x: x - rough_offset
    ))
    sec_ax.set_xlabel("Time relative to recording (seconds)")

    plt.tight_layout()
    plt.savefig("processing_output/correlation_peak.png", dpi=150)
    plt.show()


# ── Main ──────────────────────────────────────────────────────────────────────
def process_video(video_path, audio_start_datetime):
    print("==============================")
    print(f"Processing: {video_path}")

    video_start_time = get_creation_date(video_path)
    video_start_datetime = parse_date(video_start_time, video_path)
    rough_offset = (video_start_datetime - audio_start_datetime).total_seconds()
    print(f"Rough offset: {rough_offset:.3f} seconds, {video_start_time} - {audio_start_datetime}")

    rate_v, rate_h, v_clean, h_clean, audio_window_min, audio_extract_duration = get_audio_segments(video_path, rough_offset)
    # plot_waveforms(v_clean, h_clean, rate_h, audio_window_min, audio_extract_duration)

    offset, confidence, corr, lag, rate, peak, apart = find_offset_filtered(
        v_clean, h_clean, rate_v, rough_offset, AUDIO_WINDOW
    )
    print(f"Exact offset : {offset:.3f} seconds")
    print(f"Confidence   : {confidence:.1f}x")
    if not confidence >= MIN_CONFIDENCE:
        print("WARNING: low confidence, the recording is probably out of sync in this video")
    if apart:
        print(f"WARNING: most of this video fits at {offset:.3f} seconds, but not all of it, so expect an echo. "
              "The video or the recording has a gap or a jump.")
        for start, end, other in apart:
            print(f"  {clock(start)} to {clock(end)} of the video fits at {other:.3f} seconds")
    # plot_correlation(corr, lag, rate_v, offset, peak, rough_offset)
    merge_audio_video(video_path, AUDIO_FILE, offset)


# Left to itself, ffmpeg makes a mono track 3 dB quieter when mixing it with a stereo one. This copies mono to
# both sides at full volume and leaves stereo unchanged.
# shortcut: only FL, FR and FC are kept, so use a real downmix if a camera ever records surround sound.
TO_STEREO = "pan=stereo|FL=FL+FC|FR=FR+FC"


def merge_audio_video(video_path, audio_file, offset):
    os.makedirs("output", exist_ok=True)
    filename = os.path.splitext(os.path.basename(video_path))[0]
    output_path = f"output/{filename}_merged.mp4"

    while True:
        padding_input = input("Padding before/after video (e.g. 30s, 2m, 1m30s) [default: 0]: ").strip()
        try:
            padding_secs = parse_duration(padding_input) if padding_input else 0
            break
        except ValueError as e:
            print(e)
    print(f"Padding: {padding_secs}s")

    # Recording audio starts padding_secs before the video. If that is before the recording began,
    # ffmpeg cannot seek backwards, so delay the recording by the missing amount instead
    audio_start = offset - padding_secs
    audio_input = ["-ss", str(max(0, audio_start)), "-i", audio_file]
    rec_delay = f"adelay={max(0, round(-audio_start * 1000))}:all=1"

    if padding_secs != 0:
        duration = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            capture_output=True, text=True
        ).stdout.strip())
        padded_duration = duration + padding_secs * 2

        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,  # input 0: video (with its own audio)
            *audio_input,  # input 1: recording, starting early
            "-filter_complex",
            # Pad video stream with black before/after
            f"[0:v]tpad=start_duration={padding_secs}:stop_duration={padding_secs}:color=black[v_out];"
            # Pad video audio with silence before/after to match black screen
            f"[0:a]{TO_STEREO},adelay={padding_secs * 1000}:all=1,apad=whole_dur={padded_duration}[a_video];"
            # Recording is only delayed if it started after the padded video does
            f"[1:a]{TO_STEREO},{rec_delay},volume=1.0,apad=whole_dur={padded_duration}[a_rec];"
            # Mix: video audio at 30%, recording at full
            "[a_video]volume=0.3[a_video_quiet];"
            "[a_video_quiet][a_rec]amix=inputs=2:duration=longest:normalize=0[a_out]",
            "-map", "[v_out]",
            "-map", "[a_out]",
            "-t", str(padded_duration),
            "-c:v", "libx264",
            "-progress", "pipe:1",
            output_path
        ]

    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            *audio_input,
            "-filter_complex",
            f"[0:a]{TO_STEREO},volume=0.3[a_video];[1:a]{TO_STEREO},{rec_delay}[a_rec];"
            "[a_video][a_rec]amix=inputs=2:duration=first:normalize=0[a_out]",
            "-map", "0:v",
            "-map", "[a_out]",
            "-c:v", "copy",
            output_path
        ]

    subprocess.run(cmd, check=True)
    print(f"Saved: {output_path}")

    copy_metadata(video_path, output_path)
    print(f"Video processed: {output_path}")


def copy_metadata(input_path, output_path):
    input_full_path = os.path.abspath(input_path)
    output_full_path = os.path.abspath(output_path)

    print("Copying all exif data")
    subprocess.run(
        ["exiftool", f"-TagsFromFile={input_full_path}", "-all:all>all:all", output_full_path, "-overwrite_original"],
        check=True
    )

    for prop in ["CreationTime", "LastWriteTime", "LastAccessTime"]:
        print(f"Changing value {prop}")
        subprocess.run(
            ["powershell", "-Command",
             f"Set-ItemProperty -LiteralPath $env:WS_OUTPUT -Name {prop} "
             f"-Value (Get-Item -LiteralPath $env:WS_INPUT).{prop}"],
            # Paths go through the environment so quotes in filenames cannot break the command
            env={**os.environ, "WS_INPUT": input_full_path, "WS_OUTPUT": output_full_path},
            check=True
        )


def main():
    assert os.path.exists(VIDEO_FOLDER), f"Folder '{VIDEO_FOLDER}' does not exist"

    audio_start_time = AUDIO_START_TIME or get_creation_date(AUDIO_FILE)
    audio_start_datetime = parse_date(audio_start_time, AUDIO_FILE)

    VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}
    failed = []
    for filename in os.listdir(VIDEO_FOLDER):
        ext = os.path.splitext(filename)[1].lower()
        if ext not in VIDEO_EXTENSIONS:
            continue
        try:
            process_video(os.path.join(VIDEO_FOLDER, filename), audio_start_datetime)
        except (ValueError, OSError, subprocess.CalledProcessError) as e:
            stderr = getattr(e, "stderr", None)
            print(f"FAILED: {filename}: {e}")
            if stderr:
                print(stderr.decode(errors="replace")[-500:] if isinstance(stderr, bytes) else stderr[-500:])
            failed.append(filename)

    if failed:
        raise SystemExit(f"Failed videos: {', '.join(failed)}")


if __name__ == "__main__":
    main()
