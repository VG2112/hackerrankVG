#!/usr/bin/env python3
"""Narrow unit tests for local media inspection helpers."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from campaign_agent.media import (  # noqa: E402
    extract_frames,
    find_ffmpeg,
    inspect_ad,
    inspect_image_file,
    probe_video_duration,
    redact_secrets,
    resolve_opencode_config,
    run_opencode_multimodal,
    sanitized_subprocess_env,
    split_media_paths,
)
from campaign_agent.model import JsonCache  # noqa: E402


class _StubRuntime:
    def __init__(self, responses: dict[str, dict] | None = None):
        self.model = "opencode/nemotron-3.5-super-vl-free"
        self.calls: list[tuple[str, list[str], dict]] = []
        self.responses = responses or {}

    def run(self, prompt: str, files, *, namespace: str = "model", metadata=None):
        file_list = [str(f) for f in files]
        self.calls.append((prompt, file_list, dict(metadata or {})))
        key = Path(file_list[0]).name if file_list else ""
        payload = self.responses.get(
            key,
            {
                "summary": f"Observed {len(file_list)} attached file(s).",
                "opening": "Product close-up",
                "on_screen_text": ["Shop now"],
                "details": [{"timestamp": None, "description": f"Inspected {key}"}],
                "cta": "Shop now",
                "recommendation": "Keep focal product shot",
            },
        )
        return {
            "status": "ok",
            "error": None,
            "model": self.model,
            "provider": "opencode",
            "text": json.dumps(payload),
            "usage": [{"input_tokens": 100, "output_tokens": 20, "cost_usd": 0.0}],
        }


class MediaInspectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_image(self, rel_path: str, color: tuple[int, int, int]) -> Path:
        target = self.tmp / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), color).save(target)
        return target

    def _make_video(self, rel_path: str, duration_sec: float = 1.5) -> Path:
        ffmpeg, _ = find_ffmpeg()
        if not ffmpeg:
            self.skipTest("ffmpeg binary not available to generate fixture video")
        target = self.tmp / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc=duration={duration_sec}:size=128x96:rate=10",
                "-pix_fmt",
                "yuv420p",
                str(target),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if completed.returncode != 0 or not target.is_file():
            self.fail(f"failed to create synthetic mp4 fixture: {completed.stderr}")
        return target

    def test_split_media_paths_newline_and_traversal_guard(self) -> None:
        self._make_image("media/a.jpg", (255, 0, 0))
        self._make_image("media/b.png", (0, 0, 255))
        cell = " media/a.jpg \r\n\n ../../etc/passwd \n media/b.png \n media/a.jpg "
        paths = split_media_paths(cell, dataset_root=self.tmp)
        self.assertEqual(
            paths,
            [(self.tmp / "media/a.jpg").resolve(), (self.tmp / "media/b.png").resolve()],
        )

    def test_inspect_ad_newline_images_records_source_paths(self) -> None:
        self._make_image("media/slide_01.jpg", (255, 0, 0))
        self._make_image("media/slide_02.png", (0, 255, 0))
        corpus = SimpleNamespace(dataset=self.tmp)
        ad = {"ad_id": "ad_gen_carousel", "media_path": "media/slide_01.jpg\nmedia/slide_02.png", "cta": "Shop Now"}
        runtime = _StubRuntime(
            responses={
                "slide_01.jpg": {
                    "summary": "Red product card.",
                    "opening": None,
                    "on_screen_text": ["Slide 1"],
                    "details": [{"timestamp": None, "description": "Solid red background"}],
                    "cta": "Shop Now",
                    "recommendation": None,
                },
                "slide_02.png": {
                    "summary": "Green product card.",
                    "opening": None,
                    "on_screen_text": ["Slide 2"],
                    "details": [{"timestamp": None, "description": "Solid green background"}],
                    "cta": "Shop Now",
                    "recommendation": None,
                },
            }
        )
        result = inspect_ad(
            corpus,
            ad,
            runtime=runtime,
            cache=JsonCache(self.tmp / "cache"),
            frame_root=self.tmp / "frames",
        )
        self.assertEqual(result["status"], "inspected")
        self.assertEqual(result["files"], ["media/slide_01.jpg", "media/slide_02.png"])
        self.assertEqual(len(runtime.calls), 2)
        self.assertEqual([d["source_path"] for d in result["details"]], ["media/slide_01.jpg", "media/slide_02.png"])
        self.assertTrue(all(d["timestamp"] is None for d in result["details"]))
        self.assertEqual(result["inspected"][0]["metadata"]["width"], 64)

    def test_video_frame_extraction_without_ffprobe_and_segment_timestamps(self) -> None:
        ffmpeg, _ = find_ffmpeg()
        if not ffmpeg:
            self.skipTest("ffmpeg binary not available")
        video = self._make_video("media/demo.mp4", duration_sec=2.0)

        # Explicitly verify duration probing and frame extraction work with ffprobe=None.
        duration = probe_video_duration(video, ffmpeg=ffmpeg, ffprobe=None)
        self.assertIsNotNone(duration)
        self.assertGreater(duration, 1.5)

        frames = extract_frames(
            ffmpeg,
            None,
            video,
            self.tmp / "extracted",
            segments=[{"segment_start_ms": 800, "segment_end_ms": 1400}],
        )
        timestamps = [f["timestamp_sec"] for f in frames]
        self.assertIn(0.8, timestamps)
        self.assertIn(1.1, timestamps)
        for frame in frames:
            self.assertTrue(inspect_image_file(frame["path"])["ok"])

        corpus = SimpleNamespace(dataset=self.tmp)
        ad = {"ad_id": "ad_gen_video", "media_path": "media/demo.mp4", "cta": "Install"}
        runtime = _StubRuntime()
        first_frame_name = Path(frames[0]["path"]).name
        runtime.responses[first_frame_name] = {
            "summary": "Video demo frames show test pattern.",
            "opening": "Opening frame at 0.00s",
            "on_screen_text": [],
            "details": [{"timestamp": "0.80s", "description": "Segment start frame"}],
            "cta": "Install",
            "recommendation": "Lead with 0.80s segment",
        }
        with mock.patch("campaign_agent.media.find_ffmpeg", return_value=(ffmpeg, None)):
            result = inspect_ad(
                corpus,
                ad,
                runtime=runtime,
                cache=JsonCache(self.tmp / "cache"),
                frame_root=self.tmp / "frames",
                segments=[{"segment_start_ms": 800, "segment_end_ms": 1400}],
            )
        self.assertEqual(result["status"], "inspected")
        self.assertTrue(len(result["frames"]) >= 4)
        self.assertEqual(result["details"][0]["source_path"], "media/demo.mp4")
        self.assertEqual(result["details"][0]["timestamp"], "0.80s")

    def test_safe_opencode_invocation_strips_secrets_and_isolates_cwd(self) -> None:
        img = self._make_image("media/safe.png", (10, 20, 30))
        captured: dict[str, object] = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["cwd"] = kwargs.get("cwd")
            captured["env"] = kwargs.get("env")
            events = "\n".join(
                [
                    json.dumps({"type": "text", "part": {"text": '{"summary":"Blue frame","details":[]}'}}),
                    json.dumps({"type": "step_finish", "part": {"cost": 0, "tokens": {"input": 10, "output": 5}}}),
                ]
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=events, stderr="")

        with mock.patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-proj-supersecret1234567890",
                "GITHUB_TOKEN": "ghp_supersecrettoken1234567890",
                "AWS_SECRET_ACCESS_KEY": "top-secret-aws",
                "CAMPAIGN_OPENCODE": sys.executable,
            },
            clear=False,
        ):
            env = sanitized_subprocess_env()
            self.assertNotIn("OPENAI_API_KEY", env)
            self.assertNotIn("GITHUB_TOKEN", env)
            self.assertNotIn("AWS_SECRET_ACCESS_KEY", env)
            self.assertEqual(env["NO_COLOR"], "1")

            with mock.patch("campaign_agent.media.subprocess.run", side_effect=fake_run):
                result = run_opencode_multimodal("Describe image", [img], model="opencode/nemotron-3.5-super-vl-free")

        self.assertEqual(result["status"], "ok")
        cmd = captured["cmd"]
        self.assertIn("--archived", cmd)
        self.assertIn("--format", cmd)
        self.assertIn("json", cmd)
        self.assertNotEqual(Path(str(captured["cwd"])).resolve(), ROOT.resolve())
        self.assertNotIn("OPENAI_API_KEY", captured["env"])
        self.assertNotIn("GITHUB_TOKEN", captured["env"])

    def test_redact_secrets_and_error_redaction(self) -> None:
        raw = "Authorization: Bearer abcdefghijklmnop token=my_secret_tok sk-proj-1234567890abcdef"
        redacted = redact_secrets(raw)
        self.assertNotIn("abcdefghijklmnop", redacted)
        self.assertNotIn("my_secret_tok", redacted)
        self.assertNotIn("sk-proj-1234567890abcdef", redacted)

        img = self._make_image("media/err.png", (0, 0, 0))
        with mock.patch.dict(os.environ, {"CAMPAIGN_OPENCODE": sys.executable}, clear=False), mock.patch(
            "campaign_agent.media.subprocess.run",
            return_value=subprocess.CompletedProcess(["opencode"], 1, stdout="", stderr="Bearer verysecretvalue12345"),
        ):
            result = run_opencode_multimodal("Describe", [img])
        self.assertEqual(result["status"], "error")
        self.assertNotIn("verysecretvalue12345", result["error"])

    def test_graceful_failures_unsupported_corrupt_missing_and_offline(self) -> None:
        bad_txt = self.tmp / "media/notes.txt"
        bad_txt.parent.mkdir(parents=True, exist_ok=True)
        bad_txt.write_text("not an image", encoding="utf-8")

        corrupt_jpg = self.tmp / "media/corrupt.jpg"
        corrupt_jpg.write_bytes(b"not-actually-jpeg-bytes")

        good_img = self._make_image("media/good.png", (120, 120, 120))
        corpus = SimpleNamespace(dataset=self.tmp)
        runtime = _StubRuntime()

        # All invalid/missing -> unavailable, no runtime calls.
        ad_bad = {
            "ad_id": "ad_bad",
            "media_path": "media/notes.txt\nmedia/corrupt.jpg\nmedia/missing.jpg",
            "cta": "Learn More",
        }
        res_bad = inspect_ad(corpus, ad_bad, runtime=runtime, frame_root=self.tmp / "frames")
        self.assertEqual(res_bad["status"], "unavailable")
        self.assertEqual(len(runtime.calls), 0)
        self.assertEqual([x["status"] for x in res_bad["inspected"]], ["unavailable", "unavailable", "missing"])

        # Missing ffmpeg -> graceful unavailable for video.
        vid = self.tmp / "media/fake.mp4"
        vid.write_bytes(b"0000")
        with mock.patch("campaign_agent.media.find_ffmpeg", return_value=(None, None)):
            res_no_ff = inspect_ad(
                corpus,
                {"ad_id": "ad_vid", "media_path": "media/fake.mp4"},
                runtime=runtime,
                frame_root=self.tmp / "frames",
            )
        self.assertEqual(res_no_ff["status"], "unavailable")
        self.assertIn("ffmpeg not available", res_no_ff["reason"])

        # Disabled OpenCode -> graceful unavailable without fabricating visual text.
        with mock.patch.dict(os.environ, {"CAMPAIGN_DISABLE_OPENCODE": "1"}, clear=False):
            exe, _, reason = resolve_opencode_config()
            self.assertIsNone(exe)
            self.assertIn("disabled", reason)
            res_offline = inspect_ad(
                corpus,
                {"ad_id": "ad_img", "media_path": "media/good.png"},
                runtime=None,
                frame_root=self.tmp / "frames",
            )
        self.assertEqual(res_offline["status"], "unavailable")
        self.assertEqual(res_offline["summary"], "Visual inspection unavailable; no claim is made about unseen media.")

        # Partial success when one slide is real and another is missing.
        res_partial = inspect_ad(
            corpus,
            {"ad_id": "ad_partial", "media_path": f"{good_img.relative_to(self.tmp)}\nmedia/missing2.jpg"},
            runtime=runtime,
            frame_root=self.tmp / "frames",
        )
        self.assertEqual(res_partial["status"], "partial")
        self.assertEqual(len(res_partial["details"]), 1)
        self.assertEqual(res_partial["details"][0]["source_path"], "media/good.png")


if __name__ == "__main__":
    unittest.main()
