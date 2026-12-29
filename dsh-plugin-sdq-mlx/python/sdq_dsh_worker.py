#!/usr/bin/env python3
"""
Headless Apple Silicon `sdq-mlx` Loopback Worker for DeepSeek Harness (`@deepseek-ai/dsh`).

Pure backend engine for `dsh-plugin-sdq-mlx`:
  - Zero custom UI bloat (uses DeepSeek Harness's native Web/TUI/Headless UI 100%).
  - Strictly bound to `127.0.0.1` with per-process Bearer token authentication.
  - Exposes:
      * `GET  /health`              -> Hardware facts, active model, live kernel telemetry
      * `GET  /catalog`             -> Dec-2026 RAM-aware MLX catalog + local HF cache + live Hub search
      * `POST /switch`              -> Safe single-allocation MLX hot-swap (with HF download fallback)
      * `POST /stream`              -> Native `dsh-llm` NDJSON chunk streamer (`DeltaPrefillSession`,
                                       `PromptLookupSpeculativeDecoder`, `Best-of-4` tool-JSON verifier,
                                       `<think>` reasoning split, `<tool_call>` schema validation)
      * `POST /bench`               -> Live on-device Metal + Pre-Log Linear-STFT Audio microbenchmarks
      * `GET  /cartridges`          -> 5-slot Continuous "Pupil" Multi-LoRA cartridge status
      * `POST /cartridges/distill`  -> `O(1)`-depth INT4 `SDQLLMTrainer` workspace `.safetensors` distiller
      * `POST /cartridges/blend`    -> Continuous 5-slot LoRA mixture weight control
      * `GET  /mesh` & `POST /mesh` -> `_alloy-mlx._tcp` Multi-Mac Bonjour / Thunderbolt Bridge RDMA mesh
"""

from __future__ import annotations

import argparse
import gc
import hmac
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

# Resolve `sdq_mlx` from CLI/env or sibling checkout without hardcoded user paths
WORKER_DIR = Path(__file__).resolve().parent
PLUGIN_ROOT = WORKER_DIR.parent
for _cand in (
    Path(os.environ["SDQ_MLX_PATH"]).expanduser() if os.environ.get("SDQ_MLX_PATH") else None,
    PLUGIN_ROOT.parent / "sdq-mlx",
    PLUGIN_ROOT / "sdq-mlx",
):
    if _cand is not None and (_cand / "sdq_mlx").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from sdq_mlx import (
    DeltaPrefillSession,
    DormantCartridgeRouter,
    PromptLookupSpeculativeDecoder,
    SDQLLMTrainer,
    SharedPrefixBranchDecoder,
    attach_multi_lora_bank,
    benchmark_pre_log_stft_canceller,
    benchmark_sdq_engram_suite,
    compile_hybrid_decoder_blocks,
    free_row_split_int8_matmul,
    generate_offline_feedback_report,
    group64_zero_skip_q4_gemv_metal,
    register_bleeding_edge_mlx_models,
    temporal_delta_mxfp4_matmul,
)

register_bleeding_edge_mlx_models()

SUPPORT_DIR = Path(
    os.environ.get("DSH_SDQ_MLX_HOME")
    or (Path.home() / ".local" / "share" / "dsh-plugin-sdq-mlx")
).expanduser()
DOWNLOADED_MODELS_DIR = SUPPORT_DIR / "models"
CARTRIDGES_DIR = SUPPORT_DIR / "cartridges"
HF_CACHE_DIR = Path(
    os.environ.get("HF_HUB_CACHE")
    or (Path.home() / ".cache" / "huggingface" / "hub")
).expanduser()

SUPPORT_DIR.mkdir(parents=True, exist_ok=True)
DOWNLOADED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
CARTRIDGES_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MODEL_ID = "mlx-community/Qwen3.5-0.8B-4bit"

IGNORED_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "target",
    "build",
    "dist",
    ".next",
    ".turbo",
}
TEXT_EXTS = {
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".mjs",
    ".rs",
    ".go",
    ".swift",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".md",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
}

# Curated December 2026 Apple Silicon MLX catalog
DEC_2026_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "mlx-community/Qwen3.5-0.8B-4bit",
        "name": "Qwen3.5 0.8B Hybrid (Instant Local)",
        "description": "0.8B GatedDeltaNet hybrid · 0.7 GB RAM · Sub-second boot & 229 tok/s on M5.",
        "ram_gb": 0.7,
        "min_mac_ram_gb": 8,
        "context_window": 32768,
        "max_tokens": 4096,
    },
    {
        "id": "mlx-community/gemma-4-E2B-it-qat-mobile",
        "name": "Gemma 4 E2B QAT (Fast Everyday)",
        "description": "H2 2026 Gemma 4 E2B QAT · 2.5 GB RAM · Ultra-low memory Apple Silicon build.",
        "ram_gb": 2.5,
        "min_mac_ram_gb": 8,
        "context_window": 32768,
        "max_tokens": 4096,
    },
    {
        "id": "mlx-community/gemma-4-e4b-it-4bit",
        "name": "Gemma 4 E4B Instruct (Balanced 16 GB)",
        "description": "H2 2026 Gemma 4 E4B 4-bit · 5.2 GB RAM · Balanced coding & review.",
        "ram_gb": 5.2,
        "min_mac_ram_gb": 16,
        "context_window": 65536,
        "max_tokens": 8192,
    },
    {
        "id": "mlx-community/MiMo-V2.6-Distill-Qwen-9B-OptiQ-4bit",
        "name": "MiMo-V2.6 9B OptiQ (16 GB Sweet Spot)",
        "description": "RL-distilled 9B coding & reasoning · OptiQ mixed-precision 4-bit (7.0 GB RAM).",
        "ram_gb": 7.0,
        "min_mac_ram_gb": 16,
        "context_window": 65536,
        "max_tokens": 8192,
    },
    {
        "id": "mlx-community/NVIDIA-Nemotron-3.5-Bolt-E4B-OptiQ-4bit",
        "name": "Nemotron-3.5 Bolt E4B OptiQ (Tool Use)",
        "description": "Oct 2026 NVIDIA Nemotron 3.5 Bolt · Tuned for fast multi-step agent tool calling.",
        "ram_gb": 7.3,
        "min_mac_ram_gb": 16,
        "context_window": 65536,
        "max_tokens": 8192,
    },
    {
        "id": "mlx-community/Qwen3.8-27B-4bit",
        "name": "Qwen3.8 27B Dense (24 GB+ / 2-Mac Mesh)",
        "description": "Top-ranked 27B dense coding model (16.0 GB RAM) · 24 GB+ Mac or 2x16 GB Mesh.",
        "ram_gb": 16.0,
        "min_mac_ram_gb": 24,
        "context_window": 65536,
        "max_tokens": 8192,
    },
    {
        "id": "mlx-community/KAT-Coder-V2.5-Dev-OptiQ-4bit",
        "name": "KAT-Coder-V2.5 Dev OptiQ (32 GB+ / Mesh)",
        "description": "Dedicated SWE-Bench MoE specialist (21.8 GB RAM) · 32 GB+ Mac or TB5 Mesh.",
        "ram_gb": 21.8,
        "min_mac_ram_gb": 32,
        "context_window": 131072,
        "max_tokens": 8192,
    },
    {
        "id": "mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit",
        "name": "Nemotron Cascade-3 30B-A3B MoE (32 GB+)",
        "description": "Fast 3B-active MoE coding & agentic model (18.5 GB RAM) · 32 GB+ Mac or Mesh.",
        "ram_gb": 18.5,
        "min_mac_ram_gb": 32,
        "context_window": 131072,
        "max_tokens": 8192,
    },
    {
        "id": "mlx-community/Qwen4-35B-A3B-4bit-text",
        "name": "Qwen4 35B-A3B MoE (Dec 2026 · 48 GB+)",
        "description": "Dec 2026 Qwen4 35B-A3B MoE (31.0 GB RAM · 262K ctx) · 48 GB+ Mac or Mesh.",
        "ram_gb": 31.0,
        "min_mac_ram_gb": 48,
        "context_window": 262144,
        "max_tokens": 16384,
    },
    {
        "id": "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
        "name": "NemoChonk-Nano 95B-A7B oQ4e-MTP (96 GB+ / Mesh)",
        "description": "Dec 2026 95B-A7B MoE with Multi-Token Prediction (58.0 GB RAM) · Studio / Mesh.",
        "ram_gb": 58.0,
        "min_mac_ram_gb": 96,
        "context_window": 131072,
        "max_tokens": 16384,
    },
    {
        "id": "mlx-community/DeepSeek-V4.1-Flash-1214-oQ2.5e-mtp",
        "name": "DeepSeek-V4.1 Flash 1214 oQ2.5e-MTP (Mac Ultra / Cluster)",
        "description": "Dec 14, 2026 DeepSeek-V4.1 Flash with MTP heads · Mac Ultra or Multi-Mac RDMA Mesh.",
        "ram_gb": 148.0,
        "min_mac_ram_gb": 192,
        "context_window": 131072,
        "max_tokens": 16384,
    },
]


def _detect_mac_ram_gb() -> int:
    try:
        out = subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True, timeout=1.5).strip()
        return max(8, int(round(int(out) / (1024**3))))
    except Exception:
        return 16


def _detect_local_transports() -> Tuple[str, str, bool]:
    tb_ip: Optional[str] = None
    lan_ip = "127.0.0.1"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.2)
        s.connect(("8.8.8.8", 80))
        lan_ip = s.getsockname()[0]
        s.close()
    except Exception:
        pass
    try:
        proc = subprocess.run(["/sbin/ifconfig"], capture_output=True, text=True, timeout=1.5)
        if proc.returncode == 0:
            cur = ""
            blocks: Dict[str, str] = {}
            for line in proc.stdout.splitlines():
                if line and not line[0].isspace() and ":" in line:
                    cur = line.split(":", 1)[0]
                    blocks[cur] = line + "\n"
                elif cur:
                    blocks[cur] += line + "\n"
            b0 = blocks.get("bridge0", "")
            if "status: active" in b0:
                m = re.search(r"\binet\s+(\d+\.\d+\.\d+\.\d+)\b", b0)
                if m and not m.group(1).startswith("127."):
                    tb_ip = m.group(1)
    except Exception:
        pass
    if tb_ip:
        return tb_ip, "Thunderbolt Bridge RDMA/IP (40-80 Gbps)", True
    if lan_ip != "127.0.0.1":
        return lan_ip, "Local Network / Wi-Fi", False
    return "127.0.0.1", "Unified Memory Loopback", False


class BonjourRDMAMesh:
    """Opt-in `_alloy-mlx._tcp` Multi-Mac Bonjour + Thunderbolt Bridge RDMA peer pool."""

    def __init__(self, chip: str, ram_gb: int, service_port: int, beacon_port: int = 18429):
        self.node_id = f"mac-{uuid.uuid4().hex[:8]}"
        self.hostname = socket.gethostname().replace(".local", "")
        self.chip = chip
        self.ram_gb = ram_gb
        self.service_port = service_port
        self.beacon_port = beacon_port
        self.enabled = False
        self._lock = threading.Lock()
        self._peers: Dict[str, Dict[str, Any]] = {}
        self._manual_targets: List[Tuple[str, int]] = []
        self._dns_sd_proc: Optional[subprocess.Popen] = None
        self._udp_sock: Optional[socket.socket] = None
        self._stop_evt = threading.Event()

    def local_node(self) -> Dict[str, Any]:
        ip, transport, has_tb = _detect_local_transports()
        return {
            "id": self.node_id,
            "name": self.hostname,
            "ip": ip,
            "port": self.service_port,
            "chip": self.chip,
            "ram_gb": self.ram_gb,
            "role": "Coordinator (Rank 0)",
            "transport": "Unified Memory (0.0 us)" if not self.enabled else transport,
            "thunderbolt": has_tb,
            "is_local": True,
        }

    def nodes(self) -> List[Dict[str, Any]]:
        now = time.time()
        out = [self.local_node()]
        with self._lock:
            stale = [k for k, v in self._peers.items() if now - v.get("last_seen", 0) > 15.0]
            for k in stale:
                del self._peers[k]
            for idx, (_, p) in enumerate(sorted(self._peers.items()), start=1):
                out.append(
                    {
                        "id": p["id"],
                        "name": p["name"],
                        "ip": p["ip"],
                        "port": p["port"],
                        "chip": p["chip"],
                        "ram_gb": int(p["ram_gb"]),
                        "role": f"Shard Worker (Rank {idx})",
                        "transport": p.get("transport", "Thunderbolt / LAN"),
                        "thunderbolt": bool(p.get("thunderbolt", False)),
                        "is_local": False,
                    }
                )
        return out

    def set_enabled(self, enable: bool) -> Dict[str, Any]:
        if enable and not self.enabled:
            self._start()
        elif not enable and self.enabled:
            self._stop()
        return self.status()

    def pair_peer(self, host: str, port: Optional[int] = None) -> Dict[str, Any]:
        if not self.enabled:
            self._start()
        target = (host.strip(), int(port or self.beacon_port))
        with self._lock:
            if target not in self._manual_targets:
                self._manual_targets.append(target)
        self._send_beacon()
        time.sleep(0.12)
        return self.status()

    def _packet(self) -> bytes:
        ip, transport, has_tb = _detect_local_transports()
        return json.dumps(
            {
                "magic": "ALLOY_MLX_MESH_V1",
                "id": self.node_id,
                "name": self.hostname,
                "ip": ip,
                "port": self.service_port,
                "beacon_port": self.beacon_port,
                "chip": self.chip,
                "ram_gb": self.ram_gb,
                "transport": transport,
                "thunderbolt": has_tb,
            }
        ).encode("utf-8")

    def _start(self) -> None:
        self._stop_evt.clear()
        self.enabled = True
        if Path("/usr/bin/dns-sd").is_file():
            try:
                self._dns_sd_proc = subprocess.Popen(
                    [
                        "/usr/bin/dns-sd",
                        "-R",
                        f"DSH-SDQ-{self.hostname}-{self.node_id[-4:]}",
                        "_alloy-mlx._tcp",
                        "local",
                        str(self.service_port),
                        f"id={self.node_id}",
                        f"chip={self.chip}",
                        f"ram_gb={self.ram_gb}",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                self._dns_sd_proc = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                except OSError:
                    pass
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.settimeout(0.5)
            sock.bind(("0.0.0.0", self.beacon_port))
            self._udp_sock = sock
            threading.Thread(target=self._listen_loop, daemon=True).start()
            threading.Thread(target=self._announce_loop, daemon=True).start()
        except Exception:
            self._udp_sock = None

    def _stop(self) -> None:
        self.enabled = False
        self._stop_evt.set()
        if self._dns_sd_proc is not None:
            try:
                self._dns_sd_proc.terminate()
                self._dns_sd_proc.wait(timeout=1.0)
            except Exception:
                pass
            self._dns_sd_proc = None
        if self._udp_sock is not None:
            try:
                self._udp_sock.close()
            except Exception:
                pass
            self._udp_sock = None
        with self._lock:
            self._peers.clear()

    def _send_beacon(self) -> None:
        sock = self._udp_sock
        if sock is None or not self.enabled:
            return
        pkt = self._packet()
        targets = [("255.255.255.255", self.beacon_port), ("127.0.0.1", self.beacon_port)]
        with self._lock:
            targets.extend(self._manual_targets)
        for addr in targets:
            try:
                sock.sendto(pkt, addr)
            except Exception:
                pass

    def _announce_loop(self) -> None:
        while not self._stop_evt.is_set():
            self._send_beacon()
            self._stop_evt.wait(2.0)

    def _listen_loop(self) -> None:
        while not self._stop_evt.is_set():
            sock = self._udp_sock
            if sock is None:
                break
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                msg = json.loads(data.decode("utf-8"))
                if msg.get("magic") != "ALLOY_MLX_MESH_V1":
                    continue
                pid = str(msg.get("id", ""))
                if not pid or pid == self.node_id:
                    continue
                peer_ip = addr[0] if addr[0] not in ("0.0.0.0", "") else str(msg.get("ip", "127.0.0.1"))
                with self._lock:
                    is_new = pid not in self._peers
                    self._peers[pid] = {
                        "id": pid,
                        "name": str(msg.get("name", "Mac-Peer")),
                        "ip": peer_ip,
                        "port": int(msg.get("port", self.service_port)),
                        "beacon_port": int(msg.get("beacon_port", self.beacon_port)),
                        "chip": str(msg.get("chip", "Apple Silicon")),
                        "ram_gb": int(msg.get("ram_gb", 16)),
                        "transport": str(msg.get("transport", "Thunderbolt / LAN")),
                        "thunderbolt": bool(msg.get("thunderbolt", False)),
                        "last_seen": time.time(),
                    }
                if is_new and self._udp_sock is not None:
                    try:
                        self._udp_sock.sendto(self._packet(), (peer_ip, int(msg.get("beacon_port", self.beacon_port))))
                    except Exception:
                        pass
            except Exception:
                continue

    def status(self) -> Dict[str, Any]:
        ns = self.nodes()
        hostfile_path: Optional[str] = None
        if self.enabled:
            hf = SUPPORT_DIR / "mlx_mesh_hosts.json"
            hf.write_text(
                json.dumps(
                    [{"ssh": n["ip"], "ips": [n["ip"]], "name": n["name"], "ram_gb": n["ram_gb"]} for n in ns],
                    indent=2,
                ),
                encoding="utf-8",
            )
            hostfile_path = str(hf)
        return {
            "enabled": self.enabled,
            "bonjour_service": "_alloy-mlx._tcp.local." if self.enabled else "off",
            "node_count": len(ns),
            "pooled_ram_gb": sum(int(n["ram_gb"]) for n in ns),
            "nodes": ns,
            "hostfile_path": hostfile_path,
        }


class SdqDshWorker:
    """Thread-safe `sdq-mlx` Apple Silicon inference & distillation engine for DeepSeek Harness."""

    def __init__(self, initial_model: str, service_port: int):
        dev = mx.device_info()
        self.chip = str(dev.get("device_name", "Apple Silicon"))
        self.arch = str(dev.get("architecture", "applegpu"))
        self.ram_gb = _detect_mac_ram_gb()
        self.macos_version = platform.mac_ver()[0] or "macOS"
        self.mlx_version = mx.__version__

        self.gpu_lock = threading.Lock()
        self.gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sdq-metal-gpu")
        self.model_id = initial_model or DEFAULT_MODEL_ID
        self.model: Any = None
        self.tokenizer: Any = None
        self.lora_ctrl: Any = None
        self.router: Any = None
        self.branch_decoder: Optional[SharedPrefixBranchDecoder] = None
        self.spec_decoder: Optional[PromptLookupSpeculativeDecoder] = None
        self.compiled_blocks = 0
        self.delta_sessions: "OrderedDict[str, DeltaPrefillSession]" = OrderedDict()
        self.engine_ready = False
        self.load_error: Optional[str] = None

        self.mesh = BonjourRDMAMesh(chip=self.chip, ram_gb=self.ram_gb, service_port=service_port)
        self.cartridges: List[Dict[str, Any]] = [
            {
                "slot": idx,
                "name": "Base Domain Slot" if idx == 0 else f"Dormant Spare #{idx}",
                "trained": False,
                "active": idx == 0,
                "weight": 1.0 if idx == 0 else 0.0,
                "size_kb": 0.0,
                "loss": None,
                "path": None,
            }
            for idx in range(5)
        ]

        self.telemetry: Dict[str, Any] = {
            "requests_served": 0,
            "last_ttft_ms": 0.0,
            "delta_skip_pct": 0.0,
            "cached_prefix_tokens": 0,
            "uncached_input_tokens": 0,
            "tok_per_s": 0.0,
            "speculative_used": False,
            "mean_tokens_per_pass": 1.0,
            "sharpness": 0.0,
            "best_of_4_repairs": 0,
            "active_mem_mb": 0.0,
        }

    @staticmethod
    def cached_snapshot_path(model_id: str) -> Optional[str]:
        p = Path(model_id).expanduser()
        if p.is_dir() and (p / "config.json").is_file():
            return str(p)
        managed = DOWNLOADED_MODELS_DIR / model_id.replace("/", "--")
        if managed.is_dir() and (managed / "config.json").is_file():
            if any(managed.glob("*.safetensors")) or (managed / "model.safetensors.index.json").exists():
                return str(managed)
        if "/" not in model_id or not HF_CACHE_DIR.is_dir():
            return None
        repo_dir = HF_CACHE_DIR / ("models--" + model_id.replace("/", "--")) / "snapshots"
        if not repo_dir.is_dir():
            return None
        for snap in sorted(repo_dir.iterdir(), reverse=True):
            if snap.is_dir() and (snap / "config.json").exists():
                if any(snap.glob("*.safetensors")) or (snap / "model.safetensors.index.json").exists():
                    return str(snap)
        return None

    @classmethod
    def is_cached(cls, model_id: str) -> bool:
        return cls.cached_snapshot_path(model_id) is not None

    def _discover_extra_cached_models(self, known_ids: set[str]) -> List[Dict[str, Any]]:
        extras: List[Dict[str, Any]] = []
        if not HF_CACHE_DIR.is_dir():
            return extras
        for entry in sorted(HF_CACHE_DIR.glob("models--*")):
            parts = entry.name.split("--")
            if len(parts) < 3:
                continue
            repo_id = f"{parts[1]}/{'--'.join(parts[2:])}"
            if repo_id in known_ids:
                continue
            snaps = entry / "snapshots"
            if not snaps.is_dir():
                continue
            for snap in snaps.iterdir():
                cfg_file = snap / "config.json"
                if snap.is_dir() and cfg_file.exists() and any(snap.glob("*.safetensors")):
                    try:
                        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                        mtype = str(cfg.get("model_type", "")).lower()
                        if mtype in ("whisper", "clip", "bert", "xlm-roberta"):
                            continue
                        size_b = sum(wf.stat().st_size for wf in snap.glob("*.safetensors"))
                        est_gb = max(0.3, round(size_b / (1024**3) * 1.15, 1))
                        short = repo_id.split("/")[-1]
                        extras.append(
                            {
                                "id": repo_id,
                                "name": f"{short} (Local Cache)",
                                "description": f"Cached locally in Hugging Face Hub (~{est_gb} GB RAM).",
                                "ram_gb": est_gb,
                                "min_mac_ram_gb": 8 if est_gb <= 4.0 else (16 if est_gb <= 8.0 else 24),
                                "context_window": int(cfg.get("max_position_embeddings", 32768) or 32768),
                                "max_tokens": 4096,
                            }
                        )
                        break
                    except Exception:
                        continue
        return extras

    def get_catalog(self, mode: str = "guided", query: str = "") -> Dict[str, Any]:
        mesh_st = self.mesh.status()
        pooled_ram = int(mesh_st["pooled_ram_gb"]) or self.ram_gb
        safe_single_gb = round(self.ram_gb * 0.48, 1)  # ~7.7 GB swap-free ceiling on a 16 GB Mac
        tight_single_gb = round(self.ram_gb * 0.75, 1)

        known = {m["id"] for m in DEC_2026_CATALOG}
        entries = [dict(m) for m in DEC_2026_CATALOG] + self._discover_extra_cached_models(known)
        if self.model_id not in {m["id"] for m in entries}:
            entries.insert(
                0,
                {
                    "id": self.model_id,
                    "name": self.model_id.split("/")[-1],
                    "description": f"Active MLX model ({self.model_id})",
                    "ram_gb": 2.0,
                    "min_mac_ram_gb": 8,
                    "context_window": 32768,
                    "max_tokens": 4096,
                },
            )

        out_models: List[Dict[str, Any]] = []
        norm_mode = "studio" if mode.lower().strip() in ("studio", "pro", "all", "experienced") else "guided"
        q_low = query.strip().lower()

        for item in entries:
            est_gb = float(item.get("ram_gb", 2.0))
            cached = self.is_cached(item["id"])
            is_active = item["id"] == self.model_id and self.engine_ready
            fits_single = est_gb <= safe_single_gb or int(item.get("min_mac_ram_gb", 8)) <= self.ram_gb
            fits_mesh = est_gb <= pooled_ram * 0.68

            if cached and fits_single:
                badge_text = f"Cached • {est_gb:.1f} GB"
                badge_tone = "success"
                guided_ok = True
            elif fits_single:
                badge_text = f"Fits {self.ram_gb} GB • {est_gb:.1f} GB"
                badge_tone = "info"
                guided_ok = True
            elif est_gb <= tight_single_gb:
                badge_text = f"Tight • {est_gb:.1f} GB"
                badge_tone = "warning"
                guided_ok = False
            elif fits_mesh and mesh_st["node_count"] > 1:
                badge_text = f"Mesh Ready • {est_gb:.1f} GB"
                badge_tone = "info"
                guided_ok = True
            else:
                badge_text = f"Mesh / {item.get('min_mac_ram_gb', 32)} GB+"
                badge_tone = "warning"
                guided_ok = False

            if norm_mode == "guided" and not (guided_ok or cached or is_active):
                continue
            if q_low and q_low not in item["id"].lower() and q_low not in item["name"].lower():
                continue

            out_models.append(
                {
                    **item,
                    "cached": cached,
                    "active": is_active,
                    "fits_single_mac": fits_single,
                    "badge_text": badge_text,
                    "badge_tone": badge_tone,
                }
            )

        hub_results: List[Dict[str, Any]] = []
        if query.strip():
            try:
                from huggingface_hub import HfApi

                api = HfApi()
                for m in api.list_models(author="mlx-community", search=query.strip(), sort="created_at", limit=10):
                    hub_results.append(
                        {
                            "id": m.id,
                            "created_at": str(getattr(m, "created_at", ""))[:10],
                            "downloads": int(getattr(m, "downloads", 0) or 0),
                            "cached": self.is_cached(m.id),
                        }
                    )
            except Exception as exc:
                hub_results = [{"error": str(exc)}]

        return {
            "mode": norm_mode,
            "chip": self.chip,
            "ram_gb": self.ram_gb,
            "pooled_ram_gb": pooled_ram,
            "active_model": self.model_id,
            "models": out_models,
            "hub_search": hub_results,
        }

    def _resolve_or_download(self, model_id: str) -> str:
        cached = self.cached_snapshot_path(model_id)
        if cached is not None:
            return cached
        from huggingface_hub import snapshot_download

        return snapshot_download(repo_id=model_id)

    def _attach_accelerators_unlocked(self, model: Any) -> None:
        self.compiled_blocks = compile_hybrid_decoder_blocks(model)
        self.lora_ctrl = attach_multi_lora_bank(model, num_slots=5, rank=4, alpha=8.0)
        self.router = DormantCartridgeRouter(model, self.lora_ctrl)
        self.branch_decoder = SharedPrefixBranchDecoder(model)
        self.spec_decoder = PromptLookupSpeculativeDecoder(model, draft_k=10, ngram_sizes=(4, 3, 2))
        self.delta_sessions.clear()

    def _run_gpu(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Executes `fn` on the single dedicated Metal GPU thread so MLX `ThreadLocalStream` never crosses threads."""
        return self.gpu_executor.submit(fn, *args, **kwargs).result()

    def ensure_loaded(self, target_model_id: Optional[str] = None) -> Dict[str, Any]:
        return self._run_gpu(self._ensure_loaded_on_gpu, target_model_id)

    def _ensure_loaded_on_gpu(self, target_model_id: Optional[str] = None) -> Dict[str, Any]:
        desired = (target_model_id or self.model_id or DEFAULT_MODEL_ID).strip()
        if self.engine_ready and self.model is not None and desired == self.model_id:
            return {"ok": True, "model_id": self.model_id, "reused": True}

        resolved_path = self._resolve_or_download(desired)
        t0 = time.perf_counter()
        with self.gpu_lock:
            if self.engine_ready and self.model is not None and desired == self.model_id:
                return {"ok": True, "model_id": self.model_id, "reused": True}
            try:
                # Release previous weights BEFORE loading new model to prevent swap on 16 GB Macs
                self.delta_sessions.clear()
                self.branch_decoder = None
                self.spec_decoder = None
                self.router = None
                self.lora_ctrl = None
                self.model = None
                gc.collect()
                mx.clear_cache()

                new_model, new_tok = load(resolved_path)
                self._attach_accelerators_unlocked(new_model)
                self.model = new_model
                self.tokenizer = new_tok
                self.model_id = desired
                self.engine_ready = True
                self.load_error = None
                self.telemetry["active_mem_mb"] = round(mx.get_active_memory() / (1024**2), 1)
                load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return {
                    "ok": True,
                    "model_id": self.model_id,
                    "load_ms": load_ms,
                    "compiled_blocks": self.compiled_blocks,
                    "active_mem_mb": self.telemetry["active_mem_mb"],
                }
            except Exception as exc:
                self.load_error = str(exc)
                self.engine_ready = False
                raise

    def _get_delta_session_unlocked(self, session_id: str) -> DeltaPrefillSession:
        key = session_id or "default"
        if key in self.delta_sessions:
            self.delta_sessions.move_to_end(key)
            return self.delta_sessions[key]
        sess = DeltaPrefillSession(self.model)
        self.delta_sessions[key] = sess
        while len(self.delta_sessions) > 6:
            self.delta_sessions.popitem(last=False)
        return sess

    def _format_dsh_prompt(
        self,
        system: Optional[str],
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        enable_thinking: bool = False,
    ) -> str:
        chat_msgs: List[Dict[str, Any]] = []
        if system and system.strip():
            chat_msgs.append({"role": "system", "content": system.strip()})

        for m in messages:
            role = str(m.get("role", "user"))
            content = str(m.get("content", ""))
            tcs = m.get("tool_calls")
            if role == "developer":
                role = "system"
            if role == "assistant" and isinstance(tcs, list) and len(tcs) > 0:
                openai_tcs = []
                xml_fallback_parts = [content] if content else []
                for tc in tcs:
                    tc_name = str(tc.get("name", ""))
                    tc_args_raw = tc.get("arguments", "{}")
                    try:
                        tc_args_obj = json.loads(tc_args_raw) if isinstance(tc_args_raw, str) else tc_args_raw
                    except Exception:
                        tc_args_obj = {}
                    openai_tcs.append(
                        {
                            "id": str(tc.get("id", f"call_{uuid.uuid4().hex[:8]}")),
                            "type": "function",
                            "function": {
                                "name": tc_name,
                                "arguments": tc_args_obj,
                            },
                        }
                    )
                    xml_fallback_parts.append(
                        f"<tool_call>\n{json.dumps({'name': tc_name, 'arguments': tc_args_obj})}\n</tool_call>"
                    )
                chat_msgs.append(
                    {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": openai_tcs,
                        "_xml_fallback": "\n".join(xml_fallback_parts),
                    }
                )
            elif role == "tool":
                chat_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(m.get("tool_call_id", "")),
                        "name": str(m.get("name", "tool")),
                        "content": content,
                    }
                )
            else:
                chat_msgs.append({"role": role, "content": content})

        openai_tools = None
        if tools:
            openai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": str(t["name"]),
                        "description": str(t.get("description", "")),
                        "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                    },
                }
                for t in tools
                if isinstance(t, dict) and t.get("name")
            ]

        if hasattr(self.tokenizer, "apply_chat_template"):
            clean_for_template = [{k: v for k, v in cm.items() if not k.startswith("_")} for cm in chat_msgs]
            if openai_tools:
                for kw_extra in ({"enable_thinking": enable_thinking}, {}):
                    try:
                        return self.tokenizer.apply_chat_template(
                            clean_for_template,
                            tools=openai_tools,
                            tokenize=False,
                            add_generation_prompt=True,
                            **kw_extra,
                        )
                    except Exception:
                        continue

            # Fallback for tokenizers whose Jinja template lacks `tools=` parameter:
            fallback_msgs: List[Dict[str, str]] = []
            if openai_tools:
                tool_guide = (
                    "You have access to the following tools. To call a tool, emit exact XML+JSON:\n"
                    '<tool_call>{"name": "<tool_name>", "arguments": {...}}</tool_call>\n'
                    "Tools:\n" + json.dumps([t["function"] for t in openai_tools], indent=2)
                )
                if clean_for_template and clean_for_template[0]["role"] == "system":
                    clean_for_template[0] = {
                        "role": "system",
                        "content": clean_for_template[0]["content"] + "\n\n" + tool_guide,
                    }
                else:
                    clean_for_template.insert(0, {"role": "system", "content": tool_guide})

            for orig, cm in zip(chat_msgs, clean_for_template[-len(chat_msgs) :]):
                r = cm["role"]
                if r == "tool":
                    fallback_msgs.append(
                        {
                            "role": "user",
                            "content": f"<tool_response name=\"{cm.get('name', 'tool')}\">\n{cm.get('content', '')}\n</tool_response>",
                        }
                    )
                elif r == "assistant" and "_xml_fallback" in orig:
                    fallback_msgs.append({"role": "assistant", "content": str(orig["_xml_fallback"])})
                else:
                    fallback_msgs.append({"role": r, "content": str(cm.get("content", ""))})
            if len(clean_for_template) > len(chat_msgs):
                fallback_msgs.insert(0, {"role": "system", "content": str(clean_for_template[0]["content"])})

            for kw_extra in ({"enable_thinking": enable_thinking}, {}):
                try:
                    return self.tokenizer.apply_chat_template(
                        fallback_msgs, tokenize=False, add_generation_prompt=True, **kw_extra
                    )
                except Exception:
                    continue

        return "\n".join(f"{m['role']}: {m.get('content', '')}" for m in chat_msgs) + "\nassistant:"

    @staticmethod
    def _parse_tool_calls(raw_text: str, valid_tool_names: set[str]) -> Tuple[str, List[Dict[str, str]]]:
        """
        Extracts `<tool_call>...</tool_call>` invocations (Qwen/Hermes/DeepSeek/MLX standard)
        and returns `(remaining_visible_text, parsed_tool_calls)`.
        """
        calls: List[Dict[str, str]] = []

        def _repl(match: re.Match[str]) -> str:
            payload = match.group(1).strip()
            try:
                obj = json.loads(payload)
            except Exception:
                # Attempt minor trailing-comma / fenced cleanup
                cleaned = re.sub(r",\s*([}\]])", r"\1", payload)
                try:
                    obj = json.loads(cleaned)
                except Exception:
                    return match.group(0)

            if not isinstance(obj, dict):
                return match.group(0)
            fn_name = str(obj.get("name") or obj.get("tool") or "").strip()
            if not fn_name:
                return match.group(0)
            if valid_tool_names and fn_name not in valid_tool_names:
                return match.group(0)
            raw_args = obj.get("arguments") if "arguments" in obj else obj.get("args", {})
            if isinstance(raw_args, str):
                try:
                    json.loads(raw_args)
                    args_json = raw_args
                except Exception:
                    args_json = json.dumps({"value": raw_args})
            else:
                args_json = json.dumps(raw_args if raw_args is not None else {})
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "name": fn_name,
                    "arguments": args_json,
                }
            )
            return ""

        cleaned_text = re.sub(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", _repl, raw_text)
        return cleaned_text.strip(), calls

    def stream_dsh_request(
        self,
        payload: Dict[str, Any],
        emit_event: Any,
        is_aborted: Any,
    ) -> None:
        return self._run_gpu(self._stream_dsh_request_on_gpu, payload, emit_event, is_aborted)

    def _stream_dsh_request_on_gpu(
        self,
        payload: Dict[str, Any],
        emit_event: Any,
        is_aborted: Any,
    ) -> None:
        req_model = str(payload.get("model") or self.model_id or DEFAULT_MODEL_ID).strip()
        self._ensure_loaded_on_gpu(req_model)

        system = payload.get("system")
        messages = payload.get("messages") or []
        tools = payload.get("tools") or []
        valid_tools = {str(t.get("name")) for t in tools if isinstance(t, dict) and t.get("name")}
        reasoning_effort = str(payload.get("reasoning_effort") or "").strip().lower()
        enable_thinking = bool(reasoning_effort and reasoning_effort not in ("off", "none"))
        temperature = payload.get("temperature")
        temp_val = 0.0 if temperature is None else float(temperature)
        max_tokens = max(1, min(int(payload.get("max_tokens") or 2048), 16384))
        stop_seqs: List[str] = [str(s) for s in (payload.get("stop") or []) if s]
        session_id = str(payload.get("session_id") or "default")

        sdq_cfg = payload.get("sdq_config") or {}
        use_delta_prefill = bool(sdq_cfg.get("delta_prefill", True))
        use_speculative = bool(sdq_cfg.get("speculative_decode", True))
        use_best_of_4 = bool(sdq_cfg.get("best_of_4_tools", True))

        stop_markers = tuple(
            dict.fromkeys(["<|im_end|>", "<|endoftext|>", "<end_of_turn>", *stop_seqs])
        )

        with self.gpu_lock:
            if is_aborted():
                return
            prompt_str = self._format_dsh_prompt(
                system, messages, tools, enable_thinking=enable_thinking
            )
            prompt_opens_think = prompt_str.rstrip().endswith("<think>")
            prompt_ids = self.tokenizer.encode(prompt_str)
            total_in = len(prompt_ids)

            # Decide upfront if we will use Zero-RAM Prompt-Lookup Speculative Decode or Live Token Streaming
            will_use_spec = (
                use_speculative
                and temp_val <= 1e-5
                and self.spec_decoder is not None
                and total_in >= 24
                and max_tokens <= 1024
                and not prompt_opens_think
            )

            # 1. Delta-Prefill prefix & suffix reuse + Free-Lane perturbation sharpness
            ttft_ms = 0.0
            skip_pct = 0.0
            cached_tokens = 0
            sharpness = 0.0
            dsess: Optional[DeltaPrefillSession] = None
            stream_prompt_ids = prompt_ids
            stream_prompt_cache = None

            if use_delta_prefill and total_in >= 2:
                dsess = self._get_delta_session_unlocked(session_id)
                # Strip transient `<think>\n\n</think>\n\n` generation-prompt suffix when parking hybrid caches
                # so untrimmable GatedDeltaNet `ArraysCache` models still match `p == n_old` on Turn 2+!
                transient_tail = 0
                if prompt_str.endswith("<think>\n\n</think>\n\n"):
                    suffix_toks = self.tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
                    if 0 < len(suffix_toks) < total_in - 2 and prompt_ids[-len(suffix_toks) :] == suffix_toks:
                        transient_tail = len(suffix_toks)

                park_target = (
                    prompt_ids[:-transient_tail]
                    if transient_tail > 0
                    else (prompt_ids if will_use_spec else prompt_ids[:-1])
                )
                logits, dstats = dsess.update_on_edit(park_target)
                ttft_ms = round(float(dstats.elapsed_ms), 2)
                reused_count = int(dstats.prefix_reused) + int(dstats.suffix_shifted_zero_gemm)
                cached_tokens = min(total_in, max(0, reused_count))
                skip_pct = round((cached_tokens / max(total_in, 1)) * 100.0, 1)
                l_vec = logits[0, -1, :].astype(mx.float32)
                lmax = mx.max(l_vec)
                p0 = mx.exp(l_vec - lmax)
                p0 = p0 / mx.sum(p0)
                top2 = mx.topk(l_vec, k=2)
                margin = float((top2[0] - top2[1]).item())
                entropy = float(-mx.sum(p0 * mx.log(mx.maximum(p0, 1e-12))).item())
                sharpness = round((entropy * 28.0) / max(margin, 0.25), 2)
                if not will_use_spec and dsess.cache is not None and transient_tail == 0:
                    stream_prompt_ids = prompt_ids[-1:]
                    stream_prompt_cache = dsess.cache
            uncached_tokens = max(0, total_in - cached_tokens)

            # 2. Execute Zero-RAM Prompt-Lookup Speculative Decode or Live Token-Streaming MLX Generator
            used_spec = False
            mean_tpp = 1.0
            out_tokens = 0
            gen_tps = 0.0
            raw_accum = "<think>" if prompt_opens_think else ""
            hit_max_tokens = False

            if will_use_spec:
                t_g0 = time.perf_counter()
                spec_ids, spec_stats = self.spec_decoder.generate_exact_greedy(
                    prompt_ids, max_new_tokens=min(max_tokens, 512)
                )
                eos_id = getattr(self.tokenizer, "eos_token_id", None)
                if eos_id is not None and eos_id in spec_ids:
                    spec_ids = spec_ids[: spec_ids.index(eos_id)]
                else:
                    hit_max_tokens = len(spec_ids) >= min(max_tokens, 512)
                out_tokens = len(spec_ids)
                dt_s = max((time.perf_counter() - t_g0), 1e-6)
                gen_tps = round(float(spec_stats.get("tok_per_s") or (out_tokens / dt_s)), 1)
                mean_tpp = round(float(spec_stats.get("mean_tokens_per_pass", 1.0)), 2)
                used_spec = True
                raw_accum += self.tokenizer.decode(spec_ids)
                for sm in stop_markers:
                    if sm in raw_accum:
                        raw_accum = raw_accum.split(sm, 1)[0]
                        hit_max_tokens = False

                self._emit_parsed_blocks(
                    raw_accum=raw_accum,
                    valid_tools=valid_tools,
                    prompt_ids=prompt_ids,
                    use_best_of_4=use_best_of_4 and bool(valid_tools),
                    max_tokens=max_tokens,
                    emit_event=emit_event,
                    streamed_already=False,
                )
                _, final_tool_calls = self._last_parse_result
            else:
                sampler = make_sampler(temp=max(0.0, temp_val))
                t_g0 = time.perf_counter()
                state = "think" if prompt_opens_think else "normal"
                pending_buf = ""
                generated_token_ids: List[int] = []

                gen_kwargs: Dict[str, Any] = {
                    "prompt": stream_prompt_ids,
                    "max_tokens": max_tokens,
                    "sampler": sampler,
                }
                if stream_prompt_cache is not None:
                    gen_kwargs["prompt_cache"] = stream_prompt_cache

                for resp in stream_generate(
                    self.model,
                    self.tokenizer,
                    **gen_kwargs,
                ):
                    if is_aborted():
                        if dsess is not None:
                            # Reset delta session if aborted mid-generation so cache offsets stay exact
                            self.delta_sessions.pop(session_id, None)
                        return
                    piece = resp.text or ""
                    tok_id = getattr(resp, "token", None)
                    if isinstance(tok_id, int):
                        generated_token_ids.append(tok_id)
                    out_tokens += 1
                    gen_tps = float(getattr(resp, "generation_tps", gen_tps) or gen_tps)
                    raw_accum += piece

                    stopped = False
                    for sm in stop_markers:
                        if sm in raw_accum:
                            idx_sm = piece.find(sm)
                            if idx_sm >= 0:
                                piece = piece[:idx_sm]
                            stopped = True
                            break

                    pending_buf += piece
                    pending_buf, state = self._drain_stream_buffer(
                        pending_buf, state, bool(valid_tools), emit_event
                    )
                    if stopped:
                        break
                else:
                    hit_max_tokens = out_tokens >= max_tokens

                # Keep `dsess.tokens` synchronized with `dsess.cache` after in-place decode!
                if dsess is not None and stream_prompt_cache is not None:
                    full_seq = prompt_ids + generated_token_ids
                    first_c = stream_prompt_cache[0] if len(stream_prompt_cache) > 0 else None
                    c_off = getattr(first_c, "offset", None)
                    if isinstance(c_off, int) and 0 < c_off <= len(full_seq):
                        dsess.tokens = full_seq[:c_off]
                    else:
                        # Hybrid cache without `.offset` (e.g. ArraysCache): reset or sync conservatively
                        self.delta_sessions.pop(session_id, None)

                # Flush any remaining buffered text/reasoning/tool_call
                if pending_buf:
                    if state == "think":
                        cleaned_th = pending_buf.replace("</think>", "")
                        if cleaned_th:
                            emit_event({"type": "reasoning", "text": cleaned_th})
                    elif state != "tool":
                        clean_tail = pending_buf
                        for sm in stop_markers:
                            if sm in clean_tail:
                                clean_tail = clean_tail.split(sm, 1)[0]
                        if clean_tail:
                            emit_event({"type": "text", "text": clean_tail})

                for sm in stop_markers:
                    if sm in raw_accum:
                        raw_accum = raw_accum.split(sm, 1)[0]

                self._emit_parsed_blocks(
                    raw_accum=raw_accum,
                    valid_tools=valid_tools,
                    prompt_ids=prompt_ids,
                    use_best_of_4=use_best_of_4 and bool(valid_tools),
                    max_tokens=max_tokens,
                    emit_event=emit_event,
                    streamed_already=True,
                )
                _, final_tool_calls = self._last_parse_result
                if gen_tps <= 0.0:
                    gen_tps = round(out_tokens / max(time.perf_counter() - t_g0, 1e-6), 1)

            finish_reason = (
                "tool-calls"
                if final_tool_calls
                else ("max-tokens" if hit_max_tokens else "stop")
            )

            self.telemetry.update(
                {
                    "requests_served": int(self.telemetry.get("requests_served", 0)) + 1,
                    "last_ttft_ms": ttft_ms,
                    "delta_skip_pct": skip_pct,
                    "cached_prefix_tokens": cached_tokens,
                    "uncached_input_tokens": uncached_tokens,
                    "tok_per_s": round(gen_tps, 1),
                    "speculative_used": used_spec,
                    "mean_tokens_per_pass": mean_tpp,
                    "sharpness": sharpness,
                    "active_mem_mb": round(mx.get_active_memory() / (1024**2), 1),
                }
            )

            emit_event(
                {
                    "type": "done",
                    "finish_reason": finish_reason,
                    "usage": {
                        "input_tokens": uncached_tokens,
                        "cache_read_tokens": cached_tokens,
                        "output_tokens": out_tokens,
                        "total_tokens": total_in + out_tokens,
                    },
                    "telemetry": dict(self.telemetry),
                }
            )

    def _drain_stream_buffer(
        self,
        buf: str,
        state: str,
        has_tools: bool,
        emit_event: Any,
    ) -> Tuple[str, str]:
        """Incremental tag-aware stream router separating `<think>`, visible text, and `<tool_call>`."""
        while buf:
            if state == "normal":
                t_idx = buf.find("<think>")
                tc_idx = buf.find("<tool_call>") if has_tools else -1
                candidates = [i for i in (t_idx, tc_idx) if i >= 0]
                if candidates:
                    first = min(candidates)
                    if first > 0:
                        emit_event({"type": "text", "text": buf[:first]})
                    if first == t_idx:
                        buf = buf[first + len("<think>") :]
                        state = "think"
                    else:
                        buf = buf[first:]
                        state = "tool"
                    continue
                # Hold back partial `<` tag prefix (at most 12 chars)
                lt = buf.rfind("<")
                if lt >= 0 and len(buf) - lt <= 12:
                    if lt > 0:
                        emit_event({"type": "text", "text": buf[:lt]})
                    return buf[lt:], state
                emit_event({"type": "text", "text": buf})
                return "", state

            if state == "think":
                end_idx = buf.find("</think>")
                if end_idx >= 0:
                    if end_idx > 0:
                        emit_event({"type": "reasoning", "text": buf[:end_idx]})
                    buf = buf[end_idx + len("</think>") :].lstrip("\n")
                    state = "normal"
                    continue
                lt = buf.rfind("<")
                if lt >= 0 and len(buf) - lt <= 10:
                    if lt > 0:
                        emit_event({"type": "reasoning", "text": buf[:lt]})
                    return buf[lt:], state
                emit_event({"type": "reasoning", "text": buf})
                return "", state

            if state == "tool":
                # Keep tool_call buffered so JSON schema validation / Best-of-4 repair runs cleanly
                end_tc = buf.find("</tool_call>")
                if end_tc >= 0:
                    buf = buf[end_tc + len("</tool_call>") :]
                    state = "normal"
                    continue
                return buf, state
        return buf, state

    def _emit_parsed_blocks(
        self,
        raw_accum: str,
        valid_tools: set[str],
        prompt_ids: List[int],
        use_best_of_4: bool,
        max_tokens: int,
        emit_event: Any,
        streamed_already: bool,
    ) -> None:
        reasoning_parts: List[str] = []

        def _grab_think(m: re.Match[str]) -> str:
            if m.group(1).strip():
                reasoning_parts.append(m.group(1).strip())
            return ""

        without_think = re.sub(r"<think>([\s\S]*?)</think>", _grab_think, raw_accum)
        if "<think>" in without_think:
            pre, th = without_think.split("<think>", 1)
            if th.strip():
                reasoning_parts.append(th.strip())
            without_think = pre

        visible_text, tool_calls = self._parse_tool_calls(without_think, valid_tools)

        # Best-of-4 parallel branch JSON repair if model opened `<tool_call>` with broken JSON!
        if "<tool_call>" in without_think and not tool_calls and use_best_of_4 and self.branch_decoder is not None:
            gen_toks, _ = self.branch_decoder.generate_parallel_branches(
                prompt_ids,
                num_branches=4,
                max_new_tokens=min(max_tokens, 256),
                temperature=0.35,
            )
            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            for b in range(4):
                row = [int(x) for x in np.array(gen_toks[b])]
                if eos_id is not None and eos_id in row:
                    row = row[: row.index(eos_id)]
                cand_txt = self.tokenizer.decode(row)
                cand_no_think = re.sub(r"<think>[\s\S]*?</think>", "", cand_txt)
                cand_vis, cand_calls = self._parse_tool_calls(cand_no_think, valid_tools)
                if cand_calls:
                    tool_calls = cand_calls
                    if not streamed_already:
                        visible_text = cand_vis
                    self.telemetry["best_of_4_repairs"] = int(self.telemetry.get("best_of_4_repairs", 0)) + 1
                    break

        if not streamed_already:
            for rp in reasoning_parts:
                emit_event({"type": "reasoning", "text": rp})
            if visible_text:
                # Chunk into natural streaming slices for smooth UI rendering
                step = 32
                for idx in range(0, len(visible_text), step):
                    emit_event({"type": "text", "text": visible_text[idx : idx + step]})

        for tc in tool_calls:
            emit_event({"type": "tool_call", **tc})

        self._last_parse_result = (visible_text, tool_calls)

    def run_live_benchmarks(self) -> Dict[str, Any]:
        return self._run_gpu(self._run_live_benchmarks_on_gpu)

    def _run_live_benchmarks_on_gpu(self) -> Dict[str, Any]:
        """Runs live Apple Silicon Metal + Audio microbenchmarks in ~1s and returns JSON + Markdown."""
        with self.gpu_lock:
            np.random.seed(42)
            # 1. M=1..16 INT4 Matrix Crossover (`4096 x 4096`)
            K, N = 4096, 4096
            ql = nn.QuantizedLinear(K, N, bias=False, group_size=64, bits=4)
            mx.eval(ql.parameters())
            crossover: Dict[str, float] = {}
            for m in (1, 4, 16):
                xm = mx.random.normal((m, K), dtype=mx.float16)
                mx.eval(xm)
                for _ in range(4):
                    mx.eval(ql(xm))
                t0 = time.perf_counter()
                for _ in range(20):
                    mx.eval(ql(xm))
                crossover[f"M={m}_ms"] = round((time.perf_counter() - t0) / 20.0 * 1000.0, 3)

            # 2. Custom Metal Group-64 Zero-Skip Q4 GEMV (`14336 -> 4096` `down_proj`, 75% group sparse)
            K_d, N_d = 14336, 4096
            ql_d = nn.QuantizedLinear(K_d, N_d, bias=False, group_size=64, bits=4)
            mx.eval(ql_d.parameters())
            x_sp = np.random.randn(1, K_d).astype(np.float16)
            n_groups = K_d // 64
            zero_g = np.random.choice(n_groups, size=int(n_groups * 0.75), replace=False)
            x_sp_g = x_sp.reshape(1, n_groups, 64)
            x_sp_g[:, zero_g, :] = 0.0
            x_mx = mx.array(x_sp_g.reshape(1, K_d))
            mx.eval(x_mx)
            for _ in range(4):
                mx.eval(ql_d(x_mx))
                y_zs, n_act = group64_zero_skip_q4_gemv_metal(x_mx, ql_d)
                mx.eval(y_zs, n_act)
            t0 = time.perf_counter()
            for _ in range(20):
                mx.eval(ql_d(x_mx))
            dense_ms = round((time.perf_counter() - t0) / 20.0 * 1000.0, 3)
            t0 = time.perf_counter()
            for _ in range(20):
                y_zs, n_act = group64_zero_skip_q4_gemv_metal(x_mx, ql_d)
                mx.eval(y_zs)
            zskip_ms = round((time.perf_counter() - t0) / 20.0 * 1000.0, 3)
            mx.eval(n_act)
            skip_frac = max(0.0, 1.0 - float(np.asarray(n_act).ravel()[0]) / max(n_groups, 1))

            # 3. 2/3-Slice Outlier-Free INT8 (`1,800x` activation outliers)
            x_out = np.random.randn(4, 1024).astype(np.float32) * 0.5
            x_out[:, 3] = 900.0
            x_out[:, 777] = -750.0
            w_out = np.random.randn(512, 1024).astype(np.float32) * 0.03
            ws = np.max(np.abs(w_out), axis=-1, keepdims=True) / 127.0
            wq8 = np.clip(np.round(w_out / ws), -127, 127)
            w_eff = (wq8 * ws).astype(np.float64)
            x_clean = x_out.copy()
            x_clean[:, [3, 777]] = 0.0
            ref_sig = (x_clean.astype(np.float64)) @ w_eff.T
            outlier_part = (x_out - x_clean).astype(np.float64) @ w_eff.T
            s1 = np.max(np.abs(x_out), axis=-1, keepdims=True) / 127.0
            naive_sig = ((np.clip(np.round(x_out / s1), -127, 127) * s1).astype(np.float64) @ w_eff.T) - outlier_part
            s3_sig = (
                np.array(
                    free_row_split_int8_matmul(
                        mx.array(x_out), mx.array(wq8, dtype=mx.int8), mx.array(ws.squeeze(-1)), num_slices=3
                    ),
                    dtype=np.float64,
                )
                - outlier_part
            )
            denom_sig = np.linalg.norm(ref_sig) + 1e-30
            naive_err_pct = round(float(np.linalg.norm(naive_sig - ref_sig) / denom_sig) * 100.0, 2)
            slice3_err_pct = round(float(np.linalg.norm(s3_sig - ref_sig) / denom_sig) * 100.0, 5)

            # 4. Pre-Log Linear-STFT Voice Canceller (`+18 dB` HVAC rumble)
            audio_st = benchmark_pre_log_stft_canceller()

        ratio_16 = crossover["M=16_ms"] / max(crossover["M=1_ms"], 1e-6)
        zs_speedup = dense_ms / max(zskip_ms, 1e-6)
        err_gain = round(naive_err_pct / max(slice3_err_pct, 1e-9))

        md = "\n".join(
            [
                f"### Live `sdq-mlx` Hardware Benchmark — {self.chip} ({self.ram_gb} GB, macOS {self.macos_version}, MLX {self.mlx_version})",
                "",
                "| Kernel / Subsystem | Baseline | `sdq-mlx` Result | Speedup / Gain |",
                "| :--- | :--- | :--- | :--- |",
                f"| **Matrix Crossover (`4096×4096` INT4)** | `M=1`: `{crossover['M=1_ms']:.3f} ms` | `M=4`: **`{crossover['M=4_ms']:.3f} ms`** · `M=16`: **`{crossover['M=16_ms']:.3f} ms`** | **16 lanes in `{ratio_16:.2f}x` step time** |",
                f"| **Group-64 Zero-Skip Q4 GEMV (`down_proj` 75% sparse)** | `{dense_ms:.3f} ms` (Dense QMM) | **`{zskip_ms:.3f} ms`** (`{round(skip_frac*100,1)}%` W0 skipped) | **`{zs_speedup:.2f}x` faster Metal GEMV** |",
                f"| **Outlier-Free 3-Slice INT8 (`1,800x` outliers)** | `{naive_err_pct:.1f}%` normal-ch err | **`{slice3_err_pct:.5f}%` normal-ch err** | **`{err_gain:,}x` lower error** (0 calibration) |",
                f"| **Pre-Log Linear-STFT Voice Denoiser (`2.0s` 16 kHz)** | `{audio_st.post_log_snr_db:+.2f} dB` (Post-log) | **`{audio_st.pre_log_linear_snr_db:+.2f} dB`** (`{audio_st.elapsed_ms:.2f} ms`) | **`+{audio_st.snr_gain_db:.2f} dB` cleaner Mel features** |",
            ]
        )

        m1_col = f"M=1 {crossover['M=1_ms']:.3f} ms"
        m16_col = f"M=16 {crossover['M=16_ms']:.3f} ms"
        dense_col = f"{dense_ms:.3f} ms dense"
        zskip_col = f"{zskip_ms:.3f} ms"
        naive_col = f"{naive_err_pct:.1f}% ch err"
        slice3_col = f"{slice3_err_pct:.5f}% ch err"
        post_col = f"{audio_st.post_log_snr_db:+.2f} dB SNR"
        pre_col = f"{audio_st.pre_log_linear_snr_db:+.2f} dB ({audio_st.elapsed_ms:.2f}ms)"

        plain_table = "\n".join(
            [
                f"SDQ-MLX Live Metal Benchmark — {self.chip} ({self.ram_gb} GB · macOS {self.macos_version} · MLX {self.mlx_version})",
                "──────────────────────────────────────────────────────────────────────────────────────────",
                f"{'Kernel / Subsystem':<36} {'Baseline':<18} {'SDQ-MLX':<20} {'Gain'}",
                "──────────────────────────────────────────────────────────────────────────────────────────",
                f"{'INT4 Crossover (4096x4096)':<36} {m1_col:<18} {m16_col:<20} 16 lanes in {ratio_16:.2f}x",
                f"{'Group-64 Zero-Skip Q4 GEMV (75%)':<36} {dense_col:<18} {zskip_col:<20} {zs_speedup:.2f}x faster GEMV",
                f"{'Outlier-Free 3-Slice INT8 (1800x)':<36} {naive_col:<18} {slice3_col:<20} {err_gain:,}x lower error",
                f"{'Pre-Log Linear-STFT Audio (2.0s)':<36} {post_col:<18} {pre_col:<20} +{audio_st.snr_gain_db:.2f} dB Mel SNR",
                "──────────────────────────────────────────────────────────────────────────────────────────",
            ]
        )
        return {
            "ok": True,
            "chip": self.chip,
            "ram_gb": self.ram_gb,
            "mlx_version": self.mlx_version,
            "matrix_crossover": crossover,
            "zero_skip_gemv": {
                "dense_ms": dense_ms,
                "zero_skip_ms": zskip_ms,
                "speedup_x": round(zs_speedup, 2),
            },
            "outlier_free_int8": {
                "naive_err_pct": naive_err_pct,
                "slice3_err_pct": slice3_err_pct,
            },
            "pre_log_audio": audio_st.__dict__,
            "markdown": md,
            "plain_table": plain_table,
        }

    def distill_cartridge(self, workspace_path: str, steps: int = 6, name: Optional[str] = None) -> Dict[str, Any]:
        return self._run_gpu(self._distill_cartridge_on_gpu, workspace_path, steps, name)

    def _distill_cartridge_on_gpu(self, workspace_path: str, steps: int = 6, name: Optional[str] = None) -> Dict[str, Any]:
        """Distills a project directory or file into an `O(1)`-depth INT4 `.safetensors` LoRA Memory Cartridge."""
        self._ensure_loaded_on_gpu()
        target = Path(workspace_path or os.getcwd()).expanduser().resolve()
        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {target}")

        snippets: List[str] = []
        if target.is_file():
            snippets.append(f"# File: {target.name}\n{target.read_text(encoding='utf-8', errors='replace')[:16000]}")
        else:
            collected = 0
            for root, dirs, files in os.walk(target):
                dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS and not d.startswith("."))
                for fname in sorted(files):
                    fpath = Path(root) / fname
                    if fpath.suffix.lower() not in TEXT_EXTS:
                        continue
                    try:
                        if fpath.stat().st_size > 128 * 1024:
                            continue
                        rel = str(fpath.relative_to(target))
                        txt = fpath.read_text(encoding="utf-8", errors="replace")
                        snippets.append(f"# File: {rel}\n{txt[:4000]}")
                        collected += 1
                        if collected >= 24:
                            break
                    except Exception:
                        continue
                if collected >= 24:
                    break

        corpus = "\n\n".join(snippets) or f"# Workspace: {target.name}\n"
        with self.gpu_lock:
            t0 = time.perf_counter()
            ids = self.tokenizer.encode(corpus)
            if len(ids) < 32:
                ids = (ids or [1, 2, 3, 4]) * 12
            chunk = mx.array([ids[: min(len(ids), 192)]], dtype=mx.int32)

            slot, z_score, woke_new = self.router.route_or_wake_dormant_slot(chunk)
            trainer = SDQLLMTrainer(
                self.model,
                self.lora_ctrl,
                slot=slot,
                mode="sdq_split",
                sigma=1e-4,
                lr=1.5e-3,
                num_probes=6,
                antithetic=True,
            )
            n_steps = max(1, min(int(steps), 24))
            m_first = trainer.step(chunk)
            m_last = m_first
            peak_mb = m_first.peak_delta_mem_mb
            for _ in range(n_steps - 1):
                m_last = trainer.step(chunk)
                peak_mb = max(peak_mb, m_last.peak_delta_mem_mb)

            self.router.register_slot_distribution(slot, [chunk])
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or target.name).strip()) or f"slot_{slot}"
            out_file = CARTRIDGES_DIR / f"{slug}_slot{slot}.safetensors"
            nbytes = trainer.save_cartridge(str(out_file))
            size_kb = round(nbytes / 1024.0, 1)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            for idx, c in enumerate(self.cartridges):
                c["active"] = idx == slot
                c["weight"] = 1.0 if idx == slot else 0.0
            self.cartridges[slot].update(
                {
                    "name": name or f"{target.name} Cartridge",
                    "trained": True,
                    "active": True,
                    "weight": 1.0,
                    "size_kb": size_kb,
                    "loss": round(float(m_last.clean_loss), 4),
                    "path": str(out_file),
                }
            )
            return {
                "ok": True,
                "slot": slot,
                "woke_dormant_slot": woke_new,
                "mahalanobis_z": round(float(z_score), 2),
                "name": self.cartridges[slot]["name"],
                "path": str(out_file),
                "size_kb": size_kb,
                "steps": n_steps,
                "initial_loss": round(float(m_first.clean_loss), 4),
                "final_loss": round(float(m_last.clean_loss), 4),
                "peak_delta_mb": round(float(peak_mb), 1),
                "elapsed_ms": elapsed_ms,
                "cartridges": self.cartridges,
            }

    def blend_cartridges(self, weights: List[float]) -> Dict[str, Any]:
        return self._run_gpu(self._blend_cartridges_on_gpu, weights)

    def _blend_cartridges_on_gpu(self, weights: List[float]) -> Dict[str, Any]:
        self._ensure_loaded_on_gpu()
        padded = (list(weights) + [0.0, 0.0, 0.0, 0.0, 0.0])[:5]
        arr = np.maximum(np.array(padded, dtype=np.float32), 0.0)
        total = float(np.sum(arr))
        if total > 0:
            arr = arr / total
        else:
            arr[0] = 1.0
        with self.gpu_lock:
            self.lora_ctrl.set_mixture_weights(mx.array(arr, dtype=mx.float32))
            for idx in range(5):
                self.cartridges[idx]["weight"] = round(float(arr[idx]), 3)
                self.cartridges[idx]["active"] = float(arr[idx]) > 0.01
        return {"ok": True, "weights": [round(float(x), 3) for x in arr], "cartridges": self.cartridges}

    def run_engram_benchmark(self) -> Dict[str, Any]:
        return self._run_gpu(self._run_engram_benchmark_on_gpu)

    def _run_engram_benchmark_on_gpu(self) -> Dict[str, Any]:
        res = benchmark_sdq_engram_suite(num_rows=16384, n_heads=8, d_head=128)
        ov = res["overlay_sdq_step"]
        plain = "\n".join(
            [
                f"SDQ Split-Residual Engram / PLE Benchmark — {self.chip} ({self.ram_gb} GB · F_NOCACHE NVMe)",
                "──────────────────────────────────────────────────────────────────────────────────────────",
                f"Wired-RAM Footprint  : {res['ram_compression_vs_fp8_x']}x smaller than FP8 (Outlier-Split ~2.45-bit Base in RAM)",
                f"F_NOCACHE SSD Reads  : {res['ssd_reads_skipped_pct']}% skipped via in-RAM RMSNorm context-gate filter",
                f"Engram Output Cosine : {res['sdq_split_gated_delta_cosine']:.5f} (SDQ Split) vs {res['naive_2bit_delta_cosine']:.5f} (Naive 2-bit)",
                f"O(1) Repo Overlay    : MSE {ov['loss_before']:.5f} -> {ov['loss_after']:.5f} ({ov['active_buckets']} active N-gram buckets, 0 extra inference FLOPs)",
                f"Step Wall Time       : {res['elapsed_ms']} ms across 128 tokens x 8 N-gram hash heads",
                "──────────────────────────────────────────────────────────────────────────────────────────",
            ]
        )
        return {**res, "plain_table": plain}

    def build_offline_report(self, user_note: str = "") -> Dict[str, Any]:
        return self._run_gpu(
            generate_offline_feedback_report,
            user_note=user_note,
            active_model=self.model_id,
            mesh_summary=self.mesh.status(),
            last_error=self.load_error,
            run_quick_self_test=True,
        )

    def health(self) -> Dict[str, Any]:
        if self.engine_ready:
            self.telemetry["active_mem_mb"] = round(mx.get_active_memory() / (1024**2), 1)
        return {
            "ok": True,
            "chip": self.chip,
            "arch": self.arch,
            "ram_gb": self.ram_gb,
            "macos": self.macos_version,
            "mlx_version": self.mlx_version,
            "engine_ready": self.engine_ready,
            "load_error": self.load_error,
            "active_model": self.model_id,
            "compiled_blocks": self.compiled_blocks,
            "telemetry": dict(self.telemetry),
            "cartridges": self.cartridges,
            "mesh": self.mesh.status(),
        }


WORKER: Optional[SdqDshWorker] = None
AUTH_TOKEN: str = ""


class WorkerHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _authorized(self) -> bool:
        ip = self.client_address[0]
        if ip not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
            return False
        if not AUTH_TOKEN:
            return True
        hdr = self.headers.get("Authorization", "")
        if not hdr.startswith("Bearer "):
            return False
        return hmac.compare_digest(hdr[7:].strip(), AUTH_TOKEN)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _send_json(self, status: int, data: Dict[str, Any]) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self._authorized():
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Unauthorized"})
            return
        assert WORKER is not None
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        try:
            if parsed.path == "/health":
                self._send_json(HTTPStatus.OK, WORKER.health())
            elif parsed.path == "/catalog":
                mode = (qs.get("mode") or ["guided"])[0]
                query = (qs.get("query") or [""])[0]
                self._send_json(HTTPStatus.OK, WORKER.get_catalog(mode=mode, query=query))
            elif parsed.path == "/cartridges":
                self._send_json(HTTPStatus.OK, {"ok": True, "cartridges": WORKER.cartridges})
            elif parsed.path == "/mesh":
                self._send_json(HTTPStatus.OK, WORKER.mesh.status())
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown route {parsed.path}"})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

    def do_POST(self) -> None:
        if not self._authorized():
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Unauthorized"})
            return
        assert WORKER is not None
        parsed = urlparse(self.path)
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Invalid JSON: {exc}"})
            return

        if parsed.path == "/stream":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()

            aborted = False

            def _emit(evt: Dict[str, Any]) -> None:
                nonlocal aborted
                if aborted:
                    return
                try:
                    line = (json.dumps(evt, ensure_ascii=False) + "\n").encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    aborted = True

            try:
                WORKER.stream_dsh_request(body, _emit, lambda: aborted)
            except Exception as exc:
                _emit({"type": "error", "message": str(exc)})
            finally:
                self.close_connection = True
            return

        try:
            if parsed.path == "/switch":
                target_model = str(body.get("model") or "").strip()
                if not target_model:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Missing 'model' field"})
                    return
                res = WORKER.ensure_loaded(target_model)
                self._send_json(HTTPStatus.OK, res)
            elif parsed.path == "/bench":
                self._send_json(HTTPStatus.OK, WORKER.run_live_benchmarks())
            elif parsed.path == "/engram/bench":
                self._send_json(HTTPStatus.OK, WORKER.run_engram_benchmark())
            elif parsed.path == "/report":
                self._send_json(HTTPStatus.OK, WORKER.build_offline_report(str(body.get("note") or "")))
            elif parsed.path == "/cartridges/distill":
                res = WORKER.distill_cartridge(
                    workspace_path=str(body.get("path") or os.getcwd()),
                    steps=int(body.get("steps") or 6),
                    name=body.get("name"),
                )
                self._send_json(HTTPStatus.OK, res)
            elif parsed.path == "/cartridges/blend":
                weights = [float(x) for x in (body.get("weights") or [1.0, 0.0, 0.0, 0.0, 0.0])]
                self._send_json(HTTPStatus.OK, WORKER.blend_cartridges(weights))
            elif parsed.path == "/mesh":
                action = str(body.get("action") or "status").lower()
                if action in ("on", "enable", "true"):
                    self._send_json(HTTPStatus.OK, WORKER.mesh.set_enabled(True))
                elif action in ("off", "disable", "false"):
                    self._send_json(HTTPStatus.OK, WORKER.mesh.set_enabled(False))
                elif action == "pair":
                    peer = str(body.get("peer") or "").strip()
                    self._send_json(HTTPStatus.OK, WORKER.mesh.pair_peer(peer))
                else:
                    self._send_json(HTTPStatus.OK, WORKER.mesh.status())
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown route {parsed.path}"})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})


def main() -> None:
    global WORKER, AUTH_TOKEN
    parser = argparse.ArgumentParser(description="Headless sdq-mlx loopback worker for DeepSeek Harness")
    parser.add_argument("--port", type=int, default=0, help="Loopback port (0 = pick free OS port)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID, help="Initial MLX model ID")
    parser.add_argument("--preload", action="store_true", help="Preload initial model in background if cached")
    parser.add_argument("--sdq-mlx-path", type=str, default="", help="Optional path to sdq-mlx root")
    args = parser.parse_args()

    if args.sdq_mlx_path:
        p = Path(args.sdq_mlx_path).expanduser().resolve()
        if (p / "sdq_mlx").is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    AUTH_TOKEN = os.environ.get("SDQ_WORKER_TOKEN", "").strip()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), WorkerHTTPHandler)
    actual_port = int(srv.server_address[1])
    WORKER = SdqDshWorker(initial_model=args.model, service_port=actual_port)

    if args.preload and WORKER.is_cached(WORKER.model_id):
        WORKER.gpu_executor.submit(WORKER._ensure_loaded_on_gpu, WORKER.model_id)

    ready_payload = json.dumps(
        {
            "host": "127.0.0.1",
            "port": actual_port,
            "chip": WORKER.chip,
            "ram_gb": WORKER.ram_gb,
            "mlx_version": WORKER.mlx_version,
        }
    )
    print(f"SDQ_WORKER_READY {ready_payload}", flush=True)

    try:
        srv.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        WORKER.mesh.set_enabled(False)
        srv.server_close()


if __name__ == "__main__":
    main()
