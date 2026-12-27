"""Which keys did the robot press? Scores a rollout of a piano case against the demonstration and adds its sound.

    python tools/piano.py <rollout directory> [--video preview.mp4 --output with_sound.mp4]

A key counts as pressed when it is more than half way down. A press is correct if the same key is pressed in the
demonstration within 0.1 s. The sound is synthesized from the keys that the robot pressed. This is a diagnostic of this
gallery, not a score of h2r-bench. Runs with the Python of h2r-bench.
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_bench.evaluation.recording import Recording

DOWN, TOLERANCE, RATE = np.pi / 45 / 2, .1, 44100


def angles(base, key):
    relative = Rotation.from_quat(base[:, 3:], scalar_first=True).inv() * Rotation.from_quat(key[:, 3:], scalar_first=True)
    return relative.as_rotvec()[:, 1]


def presses(angle, time):
    """(start, end, peak speed) of every press of one key."""
    down = angle > DOWN
    edges = np.diff(np.r_[0, down.astype(int), 0])
    speed = np.gradient(angle, time)
    return [(time[a], time[min(b, len(time) - 1)], float(speed[max(0, a - 3):a + 2].max()))
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def compare(robot, human):
    """Correct presses, matched one to one per key."""
    correct = 0
    for name, expected in human.items():
        free = [p[0] for p in robot[name]]
        for start, *_ in expected:
            near = [t for t in free if abs(t - start) <= TOLERANCE]
            if near:
                free.remove(min(near, key=lambda t: abs(t - start)))
                correct += 1
    return correct


def sound(notes, duration):
    """A plucked-string tone for each press; louder for faster presses, damped at the release."""
    signal = np.zeros(int((duration + 1.5) * RATE))
    for name, items in notes.items():
        pitch = 27.5 * 2 ** (int(name.split("_")[1]) / 12)
        for start, end, speed in items:
            length = int(min(end - start + .35, duration + 1.4 - start) * RATE)
            t = np.arange(length) / RATE
            tone = sum(np.exp(-t * (1.2 + .8 * k) * (pitch / 260) ** .5) * np.sin(2 * np.pi * pitch * k * t * (1 + 4e-4 * k * k) ** .5) / k ** 1.4
                       for k in range(1, 9) if pitch * k < RATE / 2)
            release = np.clip((end - start + .3 - t) / .3, 0, 1)
            first = int(start * RATE)
            signal[first:first + length] += (.35 + .65 * min(speed / 2., 1.)) * tone * release * np.minimum(t / .004, 1)
    return signal / max(abs(signal).max(), 1e-9) * .8


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--video")
    parser.add_argument("--output")
    args = parser.parse_args()
    recording = Recording(args.run)
    keys = [part for part in recording.parts if part != "piano"]
    column = recording.part_columns
    reference, time = recording.reference, recording.reference["time_s"]
    pose = lambda part: np.c_[reference["part_pos_m"][:, column[part]], reference["part_quat_wxyz"][:, column[part]]]  # noqa: E731
    human = {key: presses(angles(pose("piano"), pose(key)), time) for key in keys}
    expected = sum(map(len, human.values()))
    precision, recall = [], []
    for seed in recording.seeds:
        arrays, _, _ = recording.load_seed(seed)
        robot = {key: presses(angles(arrays["object_piano_pose"], arrays[f"object_{key}_pose"]), arrays["time_s"]) for key in keys}
        correct, played = compare(robot, human), sum(map(len, robot.values()))
        precision.append(correct / max(played, 1))
        recall.append(correct / expected)
        if seed == recording.seeds[0] and args.video:
            samples = (sound(robot, float(arrays["time_s"][-1])) * 32767).astype("<i2")
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "sound.wav"
                with wave.open(str(path), "wb") as file:
                    file.setparams((1, 2, RATE, 0, "NONE", ""))
                    file.writeframes(samples.tobytes())
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", args.video, "-i", str(path), "-c:v", "copy",
                                "-c:a", "aac", "-b:a", "160k", "-shortest", args.output], check=True)
    result = {"presses": expected, "correct_presses_pct": round(100 * np.mean(recall), 1),
              "wrong_or_mistimed_pct": round(100 * (1 - np.mean(precision)), 1)}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
