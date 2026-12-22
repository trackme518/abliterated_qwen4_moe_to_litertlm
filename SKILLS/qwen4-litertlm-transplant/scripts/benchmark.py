#!/usr/bin/env python3
"""
Resumable OpenAI-API benchmark for LiteRT-LM (Q3, Q4) and LM Studio (IQ3_S, IQ4_XS).
Measures prompt processing speed (prefill tok/s), generation speed (decode tok/s),
peak VRAM (MiB), peak RAM (MiB), and max passing context size across 64k, 96k, 128k, 256k.

Usage:
  ./.venv/bin/python benchmark.py
  ./.venv/bin/python benchmark.py --reset   # start fresh
"""

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE_FILE = ROOT / "benchmark_state.json"
REPORT_FILE = ROOT / "benchmark.md"

LMS_BIN = Path.home() / ".lmstudio" / "bin" / "lms"
LMS_BASE_URL = "http://127.0.0.1:1234"
LITERT_HOST = "127.0.0.1"
LITERT_PORT = 9379
LITERT_BASE_URL = f"http://{LITERT_HOST}:{LITERT_PORT}"
LITERT_BIN = ROOT / ".venv" / "bin" / "litert-lm"

CONTEXT_TIERS = [
    ("64k", 65536),
    ("96k", 98304),
    ("128k", 131072),
    ("256k", 262144),
]

MODELS = [
    {
        "id": "litert-q3",
        "label": "LiteRT-LM Q3",
        "engine": "litert",
        "model_ref": str(ROOT / "qwen4-35b-a3b-q3.litertlm"),
    },
    {
        "id": "litert-q4",
        "label": "LiteRT-LM Q4",
        "engine": "litert",
        "model_ref": "qwen4",
    },
    {
        "id": "lmstudio-iq3_s",
        "label": "LM Studio GGUF IQ3_S",
        "engine": "lmstudio",
        "model_ref": "qwen4-35b-a3b-uncensored@iq3_s",
    },
    {
        "id": "lmstudio-iq4_xs",
        "label": "LM Studio GGUF IQ4_XS",
        "engine": "lmstudio",
        "model_ref": "qwen4-35b-a3b-uncensored@iq4_xs",
    },
]

DECODE_MAX_TOKENS = 128
PROMPT_RESERVE_TOKENS = 2048
REQUEST_TIMEOUT_S = 900


def get_vram_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


def get_ram_used_mib() -> int:
    total = avail = 0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1])
        return max(0, (total - avail) // 1024)
    except Exception:
        return 0


class MemoryMonitor:
    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.peak_vram_mib = 0
        self.peak_ram_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            v = get_vram_used_mib()
            r = get_ram_used_mib()
            if v > self.peak_vram_mib:
                self.peak_vram_mib = v
            if r > self.peak_ram_mib:
                self.peak_ram_mib = r
            self._stop.wait(self.interval)

    def start(self):
        self.peak_vram_mib = get_vram_used_mib()
        self.peak_ram_mib = get_ram_used_mib()
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)


def http_json(url: str, payload: dict | None = None, timeout: int = 30) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data is not None else "GET",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_prompt(target_tokens: int) -> str:
    # Actual Qwen4 tokenization for this line is ~15 tokens; using 16 keeps prompt safely under context limit
    line = "The quick brown fox jumps over the lazy dog near the river bank.\n"
    approx_tokens_per_line = 16
    repeats = max(1, target_tokens // approx_tokens_per_line)
    body = line * repeats
    return (
        "Read the text below and then write a 100-word summary of what a fox is.\n\n"
        + body
        + "\nNow write the summary:"
    )


def unload_all(litert_proc: subprocess.Popen | None = None):
    if litert_proc is not None and litert_proc.poll() is None:
        try:
            os.killpg(os.getpgid(litert_proc.pid), signal.SIGTERM)
            litert_proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(litert_proc.pid), signal.SIGKILL)
            except Exception:
                pass

    subprocess.run(
        ["systemctl", "--user", "stop", "litert-qwen4"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )

    if LMS_BIN.exists():
        subprocess.run(
            [str(LMS_BIN), "unload", "--all"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )

    time.sleep(2)


def start_litert_server(model_ref: str, ctx_len: int) -> tuple[subprocess.Popen, str]:
    cfg = {
        "default": {
            "backend": "npu",
            "max_num_tokens": ctx_len,
        }
    }
    tmp = tempfile.NamedTemporaryFile("w", suffix=".json", prefix="litert_bench_", delete=False)
    json.dump(cfg, tmp)
    tmp.close()

    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)

    proc = subprocess.Popen(
        [
            str(LITERT_BIN),
            "serve",
            "--config",
            tmp.name,
            "--host",
            LITERT_HOST,
            "--port",
            str(LITERT_PORT),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=env,
        preexec_fn=os.setsid,
    )

    deadline = time.time() + 60
    while time.time() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read().decode("utf-8", errors="ignore")[-500:] if proc.stderr else ""
            os.unlink(tmp.name)
            raise RuntimeError(f"litert-lm serve exited early: {err}")
        try:
            http_json(f"{LITERT_BASE_URL}/v1/models", timeout=3)
            return proc, tmp.name
        except Exception:
            time.sleep(0.5)

    unload_all(proc)
    os.unlink(tmp.name)
    raise RuntimeError("Timed out waiting for litert-lm serve")


def load_lmstudio_model(model_ref: str, ctx_len: int):
    # Use lms CLI with --gpu max so all active layers stay in VRAM (only n-gram/overflow in RAM)
    res = subprocess.run(
        [str(LMS_BIN), "load", model_ref, "-c", str(ctx_len), "--gpu", "max", "-y"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()[-400:]
        raise RuntimeError(f"lms load failed ({res.returncode}): {err}")


def run_openai_stream(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    extra_body: dict | None = None,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        payload.update(extra_body)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    t_start = time.perf_counter()
    t_first = None
    t_last = None
    chunk_tokens = 0
    prompt_tokens = 0
    completion_tokens = 0

    with opener.open(req, timeout=REQUEST_TIMEOUT_S) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("error"):
                raise RuntimeError(str(obj["error"]))
            usage = obj.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                text = delta.get("content") or delta.get("reasoning_content") or ""
                if text:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunk_tokens += 1

    t_end = time.perf_counter()
    if t_first is None:
        raise RuntimeError("No tokens received in stream")

    ttft = max(1e-6, t_first - t_start)
    decode_elapsed = max(1e-6, (t_last or t_end) - t_first)
    out_tokens = completion_tokens if completion_tokens > 0 else chunk_tokens
    in_tokens = prompt_tokens

    prefill_tps = (in_tokens / ttft) if in_tokens > 0 else 0.0
    decode_tps = ((out_tokens - 1) / decode_elapsed) if out_tokens > 1 else (out_tokens / decode_elapsed)

    return {
        "prompt_tokens": in_tokens,
        "completion_tokens": out_tokens,
        "ttft_s": round(ttft, 3),
        "decode_s": round(decode_elapsed, 3),
        "prefill_tps": round(prefill_tps, 2),
        "decode_tps": round(decode_tps, 2),
    }


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"started_at": datetime.datetime.now().isoformat(timespec="seconds"), "results": {}}


def save_state(state: dict):
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def write_markdown(state: dict):
    lines = [
        "# Benchmark Results",
        "",
        f"- Started: `{state['started_at']}`",
        f"- Updated: `{datetime.datetime.now().isoformat(timespec='seconds')}`",
        f"- API: OpenAI-compatible `/v1/chat/completions` (streaming, `max_tokens={DECODE_MAX_TOKENS}`)",
        "",
        "## Summary by Model & Context",
        "",
        "| Model | Context | Status | Prompt Tok | Gen Tok | Prefill (tok/s) | Decode (tok/s) | TTFT (s) | Peak VRAM (MiB) | Peak RAM (MiB) | Note |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for m in MODELS:
        for ctx_label, _ in CONTEXT_TIERS:
            key = f"{m['id']}:{ctx_label}"
            r = state["results"].get(key)
            if not r:
                lines.append(f"| {m['label']} | {ctx_label} | pending | - | - | - | - | - | - | - | |")
            elif r["status"] == "ok":
                lines.append(
                    f"| {m['label']} | {ctx_label} | OK | {r['prompt_tokens']} | {r['completion_tokens']} "
                    f"| {r['prefill_tps']:.2f} | {r['decode_tps']:.2f} | {r['ttft_s']:.2f} "
                    f"| {r['peak_vram_mib']} | {r['peak_ram_mib']} | |"
                )
            elif r["status"] == "skipped":
                lines.append(
                    f"| {m['label']} | {ctx_label} | SKIPPED | - | - | - | - | - | - | - | {r.get('error', '')} |"
                )
            else:
                err = r.get("error", "").replace("|", "/").replace("\n", " ")[:120]
                lines.append(
                    f"| {m['label']} | {ctx_label} | FAIL | - | - | - | - | - "
                    f"| {r.get('peak_vram_mib', '-')} | {r.get('peak_ram_mib', '-')} | {err} |"
                )

    lines.append("")
    lines.append("## Max Passing Context")
    lines.append("")
    lines.append("| Model | Max Passing Context |")
    lines.append("|---|---|")
    for m in MODELS:
        passed = [
            ctx_label
            for ctx_label, _ in CONTEXT_TIERS
            if state["results"].get(f"{m['id']}:{ctx_label}", {}).get("status") == "ok"
        ]
        lines.append(f"| {m['label']} | {passed[-1] if passed else 'None yet'} |")

    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_case(model: dict, ctx_label: str, ctx_len: int) -> dict:
    unload_all()
    monitor = MemoryMonitor()
    monitor.start()
    litert_proc = None
    tmp_cfg = None

    try:
        prompt = build_prompt(ctx_len - PROMPT_RESERVE_TOKENS)
        if model["engine"] == "litert":
            litert_proc, tmp_cfg = start_litert_server(model["model_ref"], ctx_len)
            model_param = f"{model['model_ref']},npu,{ctx_len}"
            # Warmup 1-token request so engine load time is excluded from prefill TTFT
            run_openai_stream(
                LITERT_BASE_URL,
                model_param,
                "Hi",
                1,
                extra_body={"reasoning_effort": "none"},
            )
            metrics = run_openai_stream(
                LITERT_BASE_URL,
                model_param,
                prompt,
                DECODE_MAX_TOKENS,
                extra_body={"reasoning_effort": "none"},
            )
        else:
            load_lmstudio_model(model["model_ref"], ctx_len)
            metrics = run_openai_stream(LMS_BASE_URL, model["model_ref"], prompt, DECODE_MAX_TOKENS)

        monitor.stop()
        return {
            "status": "ok",
            **metrics,
            "peak_vram_mib": monitor.peak_vram_mib,
            "peak_ram_mib": monitor.peak_ram_mib,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        }
    except Exception as exc:
        monitor.stop()
        return {
            "status": "fail",
            "error": str(exc),
            "peak_vram_mib": monitor.peak_vram_mib,
            "peak_ram_mib": monitor.peak_ram_mib,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        }
    finally:
        unload_all(litert_proc)
        if tmp_cfg and os.path.exists(tmp_cfg):
            os.unlink(tmp_cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Clear previous state and restart")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Re-run previously failed or skipped entries while keeping passed results",
    )
    args = parser.parse_args()

    if args.reset and STATE_FILE.exists():
        STATE_FILE.unlink()

    state = load_state()
    if args.retry_failed:
        state["results"] = {
            k: v for k, v in state["results"].items() if v.get("status") == "ok"
        }
        save_state(state)
    write_markdown(state)

    for model in MODELS:
        failed_earlier = False
        for ctx_label, ctx_len in CONTEXT_TIERS:
            key = f"{model['id']}:{ctx_label}"
            if key in state["results"]:
                if state["results"][key]["status"] == "fail":
                    failed_earlier = True
                print(f"[skip-done] {model['label']} @ {ctx_label} -> {state['results'][key]['status']}", flush=True)
                continue

            if failed_earlier:
                state["results"][key] = {
                    "status": "skipped",
                    "error": "Skipped after smaller context failed",
                }
                save_state(state)
                write_markdown(state)
                print(f"[skip-fail] {model['label']} @ {ctx_label}", flush=True)
                continue

            print(f"[running] {model['label']} @ {ctx_label} ({ctx_len})...", flush=True)
            res = run_case(model, ctx_label, ctx_len)
            state["results"][key] = res
            save_state(state)
            write_markdown(state)

            if res["status"] == "ok":
                print(
                    f"[ok] {model['label']} @ {ctx_label}: "
                    f"prefill={res['prefill_tps']} tok/s, decode={res['decode_tps']} tok/s, "
                    f"VRAM={res['peak_vram_mib']} MiB, RAM={res['peak_ram_mib']} MiB",
                    flush=True,
                )
            else:
                failed_earlier = True
                print(f"[fail] {model['label']} @ {ctx_label}: {res['error']}", flush=True)

    print(f"Done. Results written to {REPORT_FILE}", flush=True)


if __name__ == "__main__":
    main()
