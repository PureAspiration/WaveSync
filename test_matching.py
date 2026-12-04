"""Offset matching on made-up noise. Run: python -m unittest"""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from scipy.io import wavfile

import main

RATE = 2000


def noise(seconds, seed):
    return np.random.default_rng(seed).standard_normal(int(seconds * RATE))


def find(recording, camera):
    """Offset in seconds of the camera audio inside the recording, and the match strength."""
    offset, confidence, *_ = main.find_offset_filtered(camera, recording, RATE, 0, 0)
    return offset, confidence


class Matching(unittest.TestCase):
    def setUp(self):
        self.shared = noise(60, 1)  # what both devices hear
        self.camera = self.shared + noise(60, 2)
        self.recording = noise(400, 3)  # the recorder's own noise

    def add(self, at, sound, gain):
        self.recording[int(at * RATE):int(at * RATE) + len(sound)] += gain * sound

    def test_loud_unrelated_stretch_does_not_win(self):
        self.add(100, self.shared, 0.15)
        self.recording[250 * RATE:370 * RATE] *= 20
        offset, confidence = find(self.recording, self.camera)
        self.assertAlmostEqual(offset, 100, delta=0.01)
        self.assertGreaterEqual(confidence, main.MIN_CONFIDENCE)

    def test_small_timing_differences_between_pieces_do_not_lose_the_match(self):
        for piece in range(6):  # each 10 s sits half a millisecond later than the one before
            self.add(100 + 10 * piece + piece / RATE, self.shared[10 * RATE * piece:10 * RATE * (piece + 1)], 0.5)
        self.add(250, self.camera, 0.12)  # a weaker copy that has no timing difference
        offset, _ = find(self.recording, self.camera)
        self.assertAlmostEqual(offset, 100, delta=0.01)

    def test_clip_starting_before_the_recording(self):
        self.recording = np.concatenate([np.zeros(25 * RATE), self.shared[:35 * RATE] + noise(35, 4), noise(100, 5)])
        # The camera started 25 s before this stretch of the recording did, so its start is at 0 s of the search
        camera = np.concatenate([noise(25, 6), self.shared[:35 * RATE]])
        offset, _ = find(self.recording, camera)
        self.assertAlmostEqual(offset, 0, delta=0.01)

    def test_short_clip_starting_before_the_recording(self):
        self.recording = np.concatenate([np.zeros(52 * RATE), self.shared[2 * RATE:] + noise(58, 4)])
        offset, _ = find(self.recording, self.shared[:6 * RATE])
        self.assertAlmostEqual(offset, 50, delta=0.01)

    def test_unrelated_and_silent_audio_are_reported_as_weak(self):
        for camera in (self.camera, np.zeros(60 * RATE)):
            _, confidence = find(self.recording, camera)
            self.assertFalse(confidence >= main.MIN_CONFIDENCE, confidence)


class VideoAudioUsed(unittest.TestCase):
    """How much of the video's audio is matched, and so how much of the recording is read. Needs ffmpeg."""

    def lengths(self, show_secs, clip_secs=75):
        with tempfile.TemporaryDirectory() as folder:
            before = os.getcwd()
            os.chdir(folder)
            try:
                for name, seconds in (("clip.wav", clip_secs), ("recording.wav", 300)):
                    wavfile.write(name, 16000, (noise(seconds * 8, 1) * 3000).astype(np.int16))
                with mock.patch.multiple(main, SHOW_SECS=show_secs, AUDIO_WINDOW=20, AUDIO_FILE="recording.wav"):
                    rate, _, video, recording, _, _ = main.get_audio_segments("clip.wav", 100)
            finally:
                os.chdir(before)
        return len(video) / rate, len(recording) / rate

    def test_the_whole_clip_is_used_by_default(self):
        self.assertIsNone(main.SHOW_SECS)
        self.assertEqual(self.lengths(None), (75, 75 + 2 * 20))

    def test_a_limit_shortens_the_audio_used(self):
        self.assertEqual(self.lengths(30), (30, 30 + 2 * 20))

    def test_a_limit_longer_than_the_clip_does_not_widen_the_search(self):
        self.assertEqual(self.lengths(600), (75, 75 + 2 * 20))

    def test_matching_takes_all_the_audio_it_is_given(self):
        recording = noise(400, 3)
        camera = noise(90, 1)
        recording[200 * RATE:230 * RATE] += camera[60 * RATE:]  # only the last 30 s can be heard in both
        with mock.patch.object(main, "SHOW_SECS", None):
            offset, _ = find(recording, camera)
        self.assertAlmostEqual(offset, 140, delta=0.01)


if __name__ == "__main__":
    unittest.main()
