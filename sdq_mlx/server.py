"""
Drop-In OpenAI-Compatible Local HTTP Server (`sdq-mlx serve <model>`).

Works out-of-the-box with Cursor, Cline, Roo Code, Continue, OpenWebUI, Claude Code,
and standard OpenAI Python/TypeScript SDKs (`http://127.0.0.1:8080/v1`) — delivering:
  1. Stateful LRU `DeltaPrefillSession` KV-Cache Surgery (~46 ms mid-file edit TTFT at 7.2k tokens
     with automatic drift-bounded refresh after 8 consecutive mid-file edits).
  2. Zero-RAM Prompt-Lookup Speculative Decoding on both pure Transformers and hybrid
     `GatedDeltaNet` (`ArraysCache`) models (with adaptive zero-overlap backoff on creative prose).
  3. Automatic `SDQSplitEngramLayer` detection & `.safetensors` LoRA Cartridge hot-loading.
  4. Dedicated single-thread MLX Metal GPU executor (`ThreadPoolExecutor(max_workers=1)`) so
     concurrent HTTP requests never collide on thread-local Metal command streams.
"""

from __future__ import annotations

import json
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
from mlx.utils import tree_flatten

from .bleeding_edge import register_bleeding_edge_mlx_models
from .engram import inspect_engram_or_ple_config
from .inference import (
    DeltaPrefillSession,
    DeltaPrefillStats,
    MultiLoRAController,
    PromptLookupSpeculativeDecoder,
    attach_multi_lora_bank,
    compile_hybrid_decoder_blocks,
)


def _normalize_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif "content" in item:
                    parts.append(str(item["content"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return "" if content is None else str(content)


class SDQOpenAIEngine:
    """Thread-safe Apple Silicon MLX inference engine backing `sdq-mlx serve`."""

    def __init__(
        self,
        model_id: str,
        adapter_path: Optional[str] = None,
        enable_delta_prefill: bool = True,
        enable_speculative: bool = True,
        max_sessions: int = 8,
        draft_k: int = 10,
    ):
        try:
            import truststore
            truststore.inject_into_ssl()
        except Exception:
            pass

        register_bleeding_edge_mlx_models()
        from mlx_lm import load

        self.model_id = model_id
        self.enable_delta_prefill = enable_delta_prefill
        self.enable_speculative = enable_speculative
        self.max_sessions = max(1, int(max_sessions))
        self.draft_k = draft_k
        self._gpu_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sdq-mlx-metal")

        def _init_on_metal_thread():
            mdl, tok = load(model_id)
            compile_hybrid_decoder_blocks(mdl)
            ctrl: Optional[MultiLoRAController] = None
            loaded_count = 0
            if adapter_path:
                # Inspect rank from safetensors first
                raw_t = mx.load(str(adapter_path))
                rank = 4
                proj_names = set()
                for k, arr in raw_t.items():
                    if k.endswith(".lora_a") and arr.ndim == 2:
                        rank = int(arr.shape[0])
                        parts = k.split(".")
                        if len(parts) >= 4:
                            proj_names.add(parts[3])
                targets = tuple(sorted(proj_names)) if proj_names else ("q_proj", "v_proj")
                ctrl = attach_multi_lora_bank(mdl, num_slots=2, rank=rank, alpha=float(rank * 2), target_proj_names=targets)
                loaded_count = ctrl.load_cartridge(str(adapter_path), slot=0, activate=True)
            dev = mx.device_info()
            return mdl, tok, ctrl, loaded_count, dev

        self.model, self.tokenizer, self.lora_ctrl, self.loaded_lora_layers, self.device_info = (
            self._gpu_exec.submit(_init_on_metal_thread).result()
        )
        self.sessions: "OrderedDict[str, DeltaPrefillSession]" = OrderedDict()
        self.spec_decoder = PromptLookupSpeculativeDecoder(
            self.model, draft_k=self.draft_k, ngram_sizes=(4, 3, 2), adaptive_backoff=True
        )
        cfg_dict = getattr(self.model, "args", None)
        self.engram_info = inspect_engram_or_ple_config(vars(cfg_dict) if cfg_dict is not None and hasattr(cfg_dict, "__dict__") else {})
        self.total_requests = 0
        self.total_cached_tokens = 0

    def _encode_messages(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> List[int]:
        clean_msgs = []
        for m in messages:
            role = str(m.get("role", "user"))
            text = _normalize_content(m.get("content", ""))
            if role == "tool" and m.get("tool_call_id"):
                role = "user"
                text = f"[Tool Result {m['tool_call_id']}]: {text}"
            clean_msgs.append({"role": role, "content": text})

        if tools:
            tool_spec = json.dumps(tools, ensure_ascii=True)
            sys_prefix = (
                "You have access to the following JSON tools. When calling a tool, respond ONLY with "
                f"a JSON object `{{\"name\": \"...\", \"arguments\": {{...}}}}`:\n{tool_spec}\n"
            )
            if clean_msgs and clean_msgs[0]["role"] == "system":
                clean_msgs[0]["content"] = sys_prefix + "\n" + clean_msgs[0]["content"]
            else:
                clean_msgs.insert(0, {"role": "system", "content": sys_prefix})

        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                rendered = self.tokenizer.apply_chat_template(
                    clean_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                rendered = self.tokenizer.apply_chat_template(
                    clean_msgs, tokenize=False, add_generation_prompt=True
                )
            return [int(t) for t in self.tokenizer.encode(rendered)]

        fallback = "\n".join(f"{m['role']}: {m['content']}" for m in clean_msgs) + "\nassistant:"
        return [int(t) for t in self.tokenizer.encode(fallback)]

    def _get_or_create_session(self, session_key: str) -> DeltaPrefillSession:
        if session_key in self.sessions:
            self.sessions.move_to_end(session_key)
            return self.sessions[session_key]
        while len(self.sessions) >= self.max_sessions:
            self.sessions.popitem(last=False)
        sess = DeltaPrefillSession(self.model)
        self.sessions[session_key] = sess
        return sess

    def _sample_token(self, logits_1d: mx.array, temperature: float) -> int:
        if temperature <= 1e-5:
            return int(mx.argmax(logits_1d).item())
        return int(mx.random.categorical(logits_1d * (1.0 / temperature)).item())

    def complete_chat(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        stop: Optional[Sequence[str]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        session_id: str = "default",
    ) -> Dict[str, Any]:
        return self._gpu_exec.submit(
            self._complete_chat_on_metal,
            messages,
            max_tokens,
            temperature,
            stop,
            tools,
            session_id,
        ).result()

    def _complete_chat_on_metal(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        stop: Optional[Sequence[str]],
        tools: Optional[List[Dict[str, Any]]],
        session_id: str,
    ) -> Dict[str, Any]:
        prompt_ids = self._encode_messages(messages, tools=tools)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        stop_strs = [s for s in (stop or []) if s]

        t0 = time.perf_counter()
        cached_tokens = 0
        prefill_stats_dict: Dict[str, Any] = {}

        # Fast path 1: Stateful Delta-Prefill session + continuation decode!
        if self.enable_delta_prefill:
            sess = self._get_or_create_session(session_id)
            # For hybrid Models (`Qwen3.5`) whose chat template appends `<think>\n\n</think>\n\n` ONLY on
            # the active generation prompt and strips it on subsequent turns, prefill up to the stable
            # pre-thinking prefix in `sess` so multi-turn follow-ups hit 100% `p == n_old` prefix reuse!
            is_hybrid_untrimmable = False
            if sess.cache is not None:
                is_hybrid_untrimmable = not all(c.is_trimmable() for c in sess.cache)
            else:
                from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache
                probe_c = make_prompt_cache(self.model)
                is_hybrid_untrimmable = not can_trim_prompt_cache(probe_c)

            stable_ids = prompt_ids
            epilogue_ids: List[int] = []
            if is_hybrid_untrimmable and len(messages) >= 1 and hasattr(self.tokenizer, "apply_chat_template"):
                try:
                    no_gen_str = self.tokenizer.apply_chat_template(
                        [{"role": str(m.get("role", "user")), "content": _normalize_content(m.get("content", ""))} for m in messages],
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                    cand_stable = [int(t) for t in self.tokenizer.encode(no_gen_str)]
                    if 0 < len(cand_stable) < len(prompt_ids) and prompt_ids[: len(cand_stable)] == cand_stable:
                        stable_ids = cand_stable
                        epilogue_ids = prompt_ids[len(cand_stable) :]
                except Exception:
                    pass

            last_logits, p_stats = sess.update_on_edit(stable_ids)
            # Clone a per-request working cache from `sess.cache` so generation tokens & `<think>` epilogue
            # never dirty the clean reusable prompt boundary in `sess`!
            from mlx.utils import tree_map
            work_cache = []
            for c in (sess.cache or []):
                wc = type(c).from_state(
                    tree_map(lambda a: mx.contiguous(mx.array(a)) if isinstance(a, mx.array) else a, c.state)
                )
                if hasattr(c, "offset"):
                    wc.offset = c.offset
                work_cache.append(wc)
            if epilogue_ids:
                lg_ep = self.model(mx.array([epilogue_ids], dtype=mx.int32), cache=work_cache)
                last_logits = lg_ep[:, -1:, :]
                arrs_ep = [v for _, v in tree_flatten([c.state for c in work_cache]) if isinstance(v, mx.array)]
                mx.eval(last_logits, *arrs_ep)

            ttft_total_ms = (time.perf_counter() - t0) * 1000.0
            cached_tokens = int(p_stats.prefix_reused + p_stats.suffix_shifted_zero_gemm)
            prefill_stats_dict = {
                "ttft_ms": round(ttft_total_ms, 2),
                "prefix_reused": p_stats.prefix_reused,
                "suffix_shifted_zero_gemm": p_stats.suffix_shifted_zero_gemm,
                "skip_fraction": round(p_stats.skip_fraction, 4),
                "consecutive_delta_edits": p_stats.consecutive_delta_edits,
                "auto_refreshed_drift": p_stats.auto_refreshed_drift,
            }

            # Decode directly from `work_cache` (keeping `sess` clean for instant next-turn reuse!)
            gen_ids: List[int] = []
            cur_tok = self._sample_token(last_logits[0, -1], temperature)

            # Build lightweight prompt-lookup n-gram table on the session tokens for greedy/low-temp decode:
            use_spec = self.enable_speculative and temperature <= 1e-5 and max_tokens >= 8
            history = list(prompt_ids)
            ngram_tbl: Dict[int, Dict[Tuple[int, ...], int]] = {4: {}, 3: {}, 2: {}}
            if use_spec:
                for n_sz in (4, 3, 2):
                    tb = ngram_tbl[n_sz]
                    for idx_h in range(0, max(0, len(history) - n_sz)):
                        tb[tuple(history[idx_h : idx_h + n_sz])] = idx_h + n_sz

            all_trimmable = len(work_cache) > 0 and all(c.is_trimmable() for c in work_cache)
            consec_zero = 0
            cooldown = 0
            t_dec0 = time.perf_counter()

            if eos_id is None or cur_tok != eos_id:
                gen_ids.append(cur_tok)
                history.append(cur_tok)

            while len(gen_ids) < max_tokens and (eos_id is None or cur_tok != eos_id):
                rem = max_tokens - len(gen_ids)
                draft: List[int] = []
                if use_spec and len(work_cache) > 0 and rem > 1:
                    if cooldown > 0:
                        cooldown -= 1
                        active_ns = (4,)
                        k_cap = min(4, self.draft_k, rem)
                    elif consec_zero >= 1:
                        active_ns = (4, 3)
                        k_cap = min(6, self.draft_k, rem)
                    else:
                        active_ns = (4, 3, 2)
                        k_cap = min(self.draft_k, rem)

                    m_idx = None
                    for n_sz in active_ns:
                        if len(history) >= n_sz:
                            cand = ngram_tbl[n_sz].get(tuple(history[-n_sz:]))
                            if cand is not None and cand < len(history):
                                m_idx = cand
                                break
                    if m_idx is not None:
                        pos = m_idx
                        while len(draft) < k_cap and pos < len(history):
                            td = history[pos]
                            draft.append(td)
                            pos += 1
                            if eos_id is not None and td == eos_id:
                                break

                if not draft:
                    lg = self.model(mx.array([[cur_tok]], dtype=mx.int32), cache=work_cache)[:, -1, :]
                    nxt = self._sample_token(lg[0], temperature)
                    cur_tok = nxt
                    if eos_id is not None and cur_tok == eos_id:
                        break
                    gen_ids.append(cur_tok)
                    prev_h = len(history)
                    history.append(cur_tok)
                    if use_spec:
                        for n_sz in (4, 3, 2):
                            for i_u in range(max(0, prev_h - n_sz), max(0, len(history) - n_sz)):
                                ngram_tbl[n_sz][tuple(history[i_u : i_u + n_sz])] = i_u + n_sz
                else:
                    verify_seq = [cur_tok] + draft
                    saved_untrim = []
                    if not all_trimmable:
                        for ic, c in enumerate(work_cache):
                            if not c.is_trimmable():
                                saved_untrim.append(
                                    (ic, tree_map(lambda a: mx.contiguous(mx.array(a)) if isinstance(a, mx.array) else a, c.state))
                                )
                    v_lg = self.model(mx.array([verify_seq], dtype=mx.int32), cache=work_cache)
                    preds = [int(x) for x in mx.argmax(v_lg[0], axis=-1).tolist()]
                    n_acc = 0
                    while n_acc < len(draft) and preds[n_acc] == draft[n_acc]:
                        n_acc += 1
                    if n_acc == 0:
                        consec_zero += 1
                        if consec_zero >= 2:
                            cooldown = 8
                    else:
                        consec_zero = 0
                        cooldown = 0

                    rej = len(draft) - n_acc
                    if rej > 0:
                        if all_trimmable:
                            for c in work_cache:
                                c.trim(rej)
                        else:
                            umap = dict(saved_untrim)
                            for ic, c in enumerate(work_cache):
                                if ic in umap:
                                    c.state = umap[ic]
                                else:
                                    c.trim(len(verify_seq))
                            _ = self.model(mx.array([verify_seq[: n_acc + 1]], dtype=mx.int32), cache=work_cache)

                    commits = draft[:n_acc] + [preds[n_acc]]
                    prev_h = len(history)
                    hit_eos = False
                    for tc in commits:
                        if len(gen_ids) >= max_tokens:
                            break
                        cur_tok = tc
                        if eos_id is not None and tc == eos_id:
                            hit_eos = True
                            break
                        gen_ids.append(tc)
                        history.append(tc)
                    if use_spec:
                        for n_sz in (4, 3, 2):
                            for i_u in range(max(0, prev_h - n_sz), max(0, len(history) - n_sz)):
                                ngram_tbl[n_sz][tuple(history[i_u : i_u + n_sz])] = i_u + n_sz
                    if hit_eos:
                        break

                if stop_strs:
                    partial_txt = self.tokenizer.decode(gen_ids)
                    if any(st in partial_txt for st in stop_strs):
                        break

            if work_cache:
                arrs = [v for _, v in tree_flatten([c.state for c in work_cache]) if isinstance(v, mx.array)]
                if arrs:
                    mx.eval(*arrs)
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        else:
            gen_ids, s_stats = self.spec_decoder.generate_exact_greedy(
                prompt_ids, max_new_tokens=max_tokens, eos_token_id=eos_id
            )
            decode_ms = float(s_stats.get("decode_ms", 1.0))
            prefill_stats_dict = {"ttft_ms": s_stats.get("prefill_ms", 0.0)}

        text_out = self.tokenizer.decode(gen_ids)
        for st in stop_strs:
            if st in text_out:
                text_out = text_out.split(st, 1)[0]

        total_ms = (time.perf_counter() - t0) * 1000.0
        dec_tok_s = round(max(len(gen_ids) - 1, 1) / max(decode_ms / 1000.0, 1e-6), 1)
        self.total_requests += 1
        self.total_cached_tokens += cached_tokens

        # Parse tool_calls cleanly if `tools` was supplied and output is a JSON tool call
        tool_calls = None
        finish_reason = "length" if len(gen_ids) >= max_tokens else "stop"
        if tools:
            stripped = text_out.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict) and "name" in parsed:
                        tool_calls = [
                            {
                                "id": f"call_{uuid.uuid4().hex[:10]}",
                                "type": "function",
                                "function": {
                                    "name": str(parsed["name"]),
                                    "arguments": json.dumps(parsed.get("arguments", {})),
                                },
                            }
                        ]
                        text_out = ""
                        finish_reason = "tool_calls"
                except Exception:
                    pass

        return {
            "text": text_out,
            "tool_calls": tool_calls,
            "finish_reason": finish_reason,
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(gen_ids),
            "cached_tokens": cached_tokens,
            "decode_tok_s": dec_tok_s,
            "total_ms": round(total_ms, 2),
            "sdq_telemetry": prefill_stats_dict,
        }


def make_openai_handler(engine: SDQOpenAIEngine):
    class SDQOpenAIRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            return

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Session-Id")

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/"):
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine": "sdq-mlx",
                        "model": engine.model_id,
                        "device": engine.device_info.get("device_name", "Apple Silicon"),
                        "delta_prefill": engine.enable_delta_prefill,
                        "speculative_decode": engine.enable_speculative,
                        "loaded_lora_layers": engine.loaded_lora_layers,
                        "engram": engine.engram_info,
                        "active_sessions": len(engine.sessions),
                        "total_requests": engine.total_requests,
                        "total_cached_tokens": engine.total_cached_tokens,
                    },
                )
                return

            if path in ("/v1/models", "/models"):
                now = int(time.time())
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_id,
                                "object": "model",
                                "created": now,
                                "owned_by": "sdq-mlx-apple-silicon",
                            }
                        ],
                    },
                )
                return

            self._send_json(404, {"error": {"message": f"Unknown endpoint {path}", "type": "invalid_request_error"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}", "type": "invalid_request_error"}})
                return

            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"Unknown POST endpoint {path}", "type": "invalid_request_error"}})
                return

            messages = req.get("messages") or []
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "`messages` must be a non-empty list", "type": "invalid_request_error"}})
                return

            max_tokens = int(req.get("max_completion_tokens") or req.get("max_tokens") or 512)
            temperature = float(req.get("temperature", 0.0) or 0.0)
            stream = bool(req.get("stream", False))
            stop = req.get("stop")
            if isinstance(stop, str):
                stop = [stop]
            tools = req.get("tools")
            session_id = str(
                req.get("user")
                or self.headers.get("X-Session-Id")
                or req.get("session_id")
                or "default"
            )

            result = engine.complete_chat(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop,
                tools=tools,
                session_id=session_id,
            )

            comp_id = f"chatcmpl-sdq-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            usage_obj = {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
                "prompt_tokens_details": {"cached_tokens": result["cached_tokens"]},
            }

            if not stream:
                msg_obj: Dict[str, Any] = {"role": "assistant", "content": result["text"]}
                if result["tool_calls"]:
                    msg_obj["content"] = None
                    msg_obj["tool_calls"] = result["tool_calls"]
                self._send_json(
                    200,
                    {
                        "id": comp_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": engine.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": msg_obj,
                                "finish_reason": result["finish_reason"],
                            }
                        ],
                        "usage": usage_obj,
                        "x_sdq_mlx": {
                            **result["sdq_telemetry"],
                            "decode_tok_s": result["decode_tok_s"],
                            "total_ms": result["total_ms"],
                        },
                    },
                )
                return

            # OpenAI Server-Sent Events (`text/event-stream`) for Cursor / Cline / Roo / OpenWebUI:
            chunks: List[bytes] = []

            def _sse(obj: Dict[str, Any]) -> bytes:
                return f"data: {json.dumps(obj)}\n\n".encode("utf-8")

            first_delta: Dict[str, Any] = {"role": "assistant", "content": ""}
            if result["tool_calls"]:
                first_delta["tool_calls"] = result["tool_calls"]
            chunks.append(
                _sse(
                    {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": engine.model_id,
                        "choices": [{"index": 0, "delta": first_delta, "finish_reason": None}],
                    }
                )
            )

            txt = result["text"]
            step_chars = 24
            for i in range(0, len(txt), step_chars):
                piece = txt[i : i + step_chars]
                chunks.append(
                    _sse(
                        {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.model_id,
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                        }
                    )
                )

            chunks.append(
                _sse(
                    {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": engine.model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": result["finish_reason"]}],
                        "usage": usage_obj,
                        "x_sdq_mlx": {
                            **result["sdq_telemetry"],
                            "decode_tok_s": result["decode_tok_s"],
                            "total_ms": result["total_ms"],
                        },
                    }
                )
            )
            chunks.append(b"data: [DONE]\n\n")
            payload_bytes = b"".join(chunks)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(payload_bytes)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(payload_bytes)

    return SDQOpenAIRequestHandler


def run_openai_server(
    model_id: str = "mlx-community/Qwen3.5-0.8B-4bit",
    host: str = "127.0.0.1",
    port: int = 8080,
    adapter_path: Optional[str] = None,
    enable_delta_prefill: bool = True,
    enable_speculative: bool = True,
) -> None:
    engine = SDQOpenAIEngine(
        model_id=model_id,
        adapter_path=adapter_path,
        enable_delta_prefill=enable_delta_prefill,
        enable_speculative=enable_speculative,
    )
    server = ThreadingHTTPServer((host, port), make_openai_handler(engine))
    dev_name = engine.device_info.get("device_name", "Apple Silicon")
    print(f"sdq-mlx OpenAI-compatible server ready on http://{host}:{port}/v1")
    print(f"  Model             : {model_id} ({dev_name})")
    print(f"  Delta-Prefill KV  : {'ON (~46ms mid-file edits + 8-edit drift refresh)' if enable_delta_prefill else 'OFF'}")
    print(f"  Prompt-Lookup Spec: {'ON (0 MB draft RAM + creative-prose backoff)' if enable_speculative else 'OFF'}")
    if adapter_path:
        print(f"  LoRA Cartridge    : {adapter_path} ({engine.loaded_lora_layers} projections active)")
    print("Point Cursor / Cline / Roo Code / OpenWebUI / OpenAI SDK Base URL to:")
    print(f"  http://{host}:{port}/v1")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down sdq-mlx server.")
    finally:
        server.server_close()
