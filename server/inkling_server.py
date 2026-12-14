#!/usr/bin/env python3
"""OpenAI-compatible server for ArcAngel, the Inkling 2 Mini engine (libinkling.so).

    inkling_server.py --model MODEL.gguf [--n-ctx 32768] [--port 8082] [--reasoning-effort low]

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (streaming and not, reasoning in
`reasoning_content`, OpenAI tool calls). One request at a time; the engine keeps the last conversation, so a
request that extends it only processes the new tokens. When a request diverges from what the engine holds
(for example the previous answer re-sent without its reasoning), the engine rolls back to the snapshot taken
at the end of the last prompt and continues from there.
"""
import argparse
import ctypes
import hashlib
import json
import os
import re
import select
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jinja2
import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
TEMPLATE_SHA256 = (HERE / "chat_template.sha256").read_text(encoding="ascii").strip()

# special tokens of the Inkling 2 vocabulary
T_MODEL = "<|message_model|>"
T_THINK = "<|content_thinking|>"
T_TEXT = "<|content_text|>"
T_TOOL = "<|content_invoke_tool_json|>"
T_END = "<|end_message|>"
T_STOP = "<|content_model_end_sampling|>"


class ClientGone(Exception):
    pass


# --------------------------------------------------------------------------------------------------
# engine

class Engine:
    SNAP_PROMPT, SNAP_PREV, SNAP_LAST, SNAP_ZERO = 0, 1, 2, 9

    def __init__(self, lib_path, model, n_ctx, chunk, kv_bits=8, stash_ram_gb=None, dspark_path=None, dflash2_dir=None):
        self.lib = ctypes.CDLL(str(lib_path))
        L = self.lib
        L.ink_open.restype = ctypes.c_void_p
        L.ink_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.ink_error.restype = ctypes.c_char_p
        L.ink_n_vocab.argtypes = [ctypes.c_void_p]
        f32p = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        L.ink_prefill.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, f32p]
        L.ink_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, f32p]
        L.ink_step_argmax.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int]
        L.ink_step_argmax.restype = ctypes.c_int
        L.ink_verify.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, f32p]
        L.ink_commit.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if hasattr(L, "ink_verify_argmax"):
            L.ink_verify_argmax.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, i32p]
        if hasattr(L, "ink_dspark_open"):
            L.ink_dspark_open.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            L.ink_dspark_inject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            L.ink_dspark_draft_greedy.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, i32p]
            L.ink_dspark_backbone.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int]
            L.ink_dspark_markov_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, f32p]
        if hasattr(L, "ink_step_sample"):
            L.ink_step_sample.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_float, ctypes.c_uint64]
            L.ink_verify_sample.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint64, i32p]
        self.gpu_sample = hasattr(L, "ink_step_sample") and os.environ.get("ARCANGEL_GPU_SAMPLE", "1") != "0"
        if hasattr(L, "ink_dflash2_open"):
            L.ink_dflash2_open.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            L.ink_dflash2_inject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            L.ink_dflash2_draft.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, i32p, ctypes.c_int, i32p, f32p]
        L.ink_save.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.ink_restore.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.ink_stash.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.ink_drop.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if dflash2_dir:  # leave room for the drafter (~0.3 GiB) while the engine picks its prompt buffers
            os.environ["INK_RESERVE_MB"] = "330"
        self.h = L.ink_open(model.encode(), n_ctx, chunk, kv_bits)
        os.environ.pop("INK_RESERVE_MB", None)
        if not self.h:
            raise RuntimeError("engine: " + L.ink_error().decode())
        self.n_ctx = n_ctx
        self.n_vocab = L.ink_n_vocab(self.h)
        L.ink_chunk.argtypes = [ctypes.c_void_p]
        self.chunk = L.ink_chunk(self.h)
        self.logits = np.zeros(self.n_vocab, dtype=np.float32)
        self.lp = self.logits.ctypes.data_as(f32p)
        self._vlogits = None
        self._dlogits = None
        self.has_dspark = False
        if dspark_path:
            if not hasattr(L, "ink_dspark_open"):
                raise RuntimeError("libinkling.so does not support --spec-dspark")
            self.check(L.ink_dspark_open(self.h, str(dspark_path).encode()))
            self.has_dspark = True
            self._dlogits = np.zeros(self.n_vocab, dtype=np.float32)
            self._dlp = self._dlogits.ctypes.data_as(f32p)
        self.has_dflash2 = False
        if dflash2_dir:
            if not hasattr(L, "ink_dflash2_open"):
                raise RuntimeError("libinkling.so does not support --spec-dflash2")
            mib = L.ink_dflash2_open(self.h, str(dflash2_dir).encode())
            if mib < 0:  # e.g. too little VRAM next to this context: serve without it
                print(f"DFlash2 drafter: not loaded ({L.ink_error().decode()}); speculative decoding without it", flush=True)
            else:
                print(f"DFlash2 drafter: {mib} MiB ({dflash2_dir})", flush=True)
                self.has_dflash2 = True
                self._d2tok = (ctypes.c_int32 * 7)()
        self.tokens = []  # what the engine has processed, in order
        # host RAM per stashed prompt token: 8 full-attention slots x K and V x 8 heads x 128 dims (+1 slot if dspark),
        # plus the f16 scale per 32 values (the sliding-window slots add a fixed ~10-20 MB per stash)
        n_full_stash = 8 + (1 if self.has_dspark else 0)
        self.stash_bpt = n_full_stash * 2 * 1024 * (kv_bits / 8 + 2 / 32)
        if stash_ram_gb is None:  # default: a quarter of the machine's RAM
            try:
                kb = int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1])
                stash_ram_gb = kb / 2**20 / 4
            except (OSError, StopIteration, ValueError):
                stash_ram_gb = 4.0
        self.stash_budget = stash_ram_gb * 2**30
        self.check(L.ink_save(self.h, self.SNAP_ZERO, 0))  # the empty state (zero convolution history)

    def check(self, rc):
        if rc < 0:
            raise RuntimeError("engine: " + self.lib.ink_error().decode())
        return rc

    def prefill(self, toks, pos0):
        arr = (ctypes.c_int32 * len(toks))(*toks)
        self.check(self.lib.ink_prefill(self.h, arr, len(toks), pos0, self.lp))

    def step(self, tok, pos):
        self.check(self.lib.ink_step(self.h, tok, pos, self.lp))

    def step_argmax(self, tok, pos):
        return self.check(self.lib.ink_step_argmax(self.h, tok, pos))

    def verify(self, toks, pos0):
        n = len(toks)
        if self._vlogits is None or self._vlogits.shape[0] < n:
            self._vlogits = np.zeros((max(n, 8), self.n_vocab), dtype=np.float32)
        arr = (ctypes.c_int32 * n)(*toks)
        vp = self._vlogits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.check(self.lib.ink_verify(self.h, arr, n, pos0, vp))
        return self._vlogits[:n]

    def verify_argmax(self, toks, pos0):
        n = len(toks)
        if hasattr(self.lib, "ink_verify_argmax"):
            arr = (ctypes.c_int32 * n)(*toks)
            out = (ctypes.c_int32 * n)()
            self.check(self.lib.ink_verify_argmax(self.h, arr, n, pos0, out))
            return [int(out[i]) for i in range(n)]
        vl = self.verify(toks, pos0)
        return [int(np.argmax(vl[i])) for i in range(n)]

    def commit(self, keep):
        self.check(self.lib.ink_commit(self.h, keep))

    def step_sample(self, tok, pos, temp, seed):
        return self.check(self.lib.ink_step_sample(self.h, tok, pos, temp, seed))

    def verify_sample(self, toks, pos0, temp, seed):
        """Check toks[1:] as drafts with sampling on the GPU: (accepted count, next token)."""
        arr = (ctypes.c_int32 * len(toks))(*toks)
        nxt = ctypes.c_int32(0)
        a = self.check(self.lib.ink_verify_sample(self.h, arr, len(toks), pos0, temp, seed, ctypes.byref(nxt)))
        return a, int(nxt.value)

    def dflash2_draft(self, last_tok, pos, max_k):
        """DFlash2 draft after last_tok and the number of its tokens worth checking (the engine's policy)."""
        rec = self.tokens[-7:]
        arr = (ctypes.c_int32 * max(1, len(rec)))(*rec)
        n = self.check(self.lib.ink_dflash2_draft(self.h, last_tok, pos, max_k, arr, len(rec), self._d2tok, None))
        return [int(self._d2tok[i]) for i in range(n)]

    def drafter_inject(self, n, pos0):
        """Give the draft model (DSpark or DFlash2) the target's hidden states of the n tokens just committed at pos0."""
        if self.has_dspark:
            self.check(self.lib.ink_dspark_inject(self.h, n, pos0))
        if self.has_dflash2:
            self.check(self.lib.ink_dflash2_inject(self.h, n, pos0))

    def dspark_draft_greedy(self, last_tok, pos0, k):
        out = (ctypes.c_int32 * k)()
        self.check(self.lib.ink_dspark_draft_greedy(self.h, last_tok, pos0, k, out))
        return [int(out[i]) for i in range(k)]

    def dspark_backbone(self, last_tok, pos0, k):
        self.check(self.lib.ink_dspark_backbone(self.h, last_tok, pos0, k))

    def dspark_markov_step(self, slot, prev_tok):
        self.check(self.lib.ink_dspark_markov_step(self.h, slot, prev_tok, self._dlp))
        return self._dlogits

    # Whole conversations stashed in host RAM (full KV up to their prompt end), so a short unrelated request
    # (opencode's titles and summaries) does not cost the main conversation a full re-read.
    STASH_MIN = 1024  # only conversations with prompts at least this long are worth stashing
    STASH_MAX = 2
    stash = None
    prompt_len = 0

    @staticmethod
    def lcp(a, b):
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def _stash_active(self):
        if self.stash is None:
            self.stash, self.next_id = [], 10
        if self.prompt_len < self.STASH_MIN:
            return
        ptoks = self.tokens[:self.prompt_len]
        if any(p == ptoks for _, p in self.stash):
            return
        sid = self.next_id
        self.next_id += 1
        self.check(self.lib.ink_stash(self.h, self.SNAP_PROMPT, sid))
        self.stash.append((sid, ptoks))
        self._trim_stash()

    def _trim_stash(self, keep=0):
        """Keep at most STASH_MAX stashes and within the host RAM budget (oldest go first); never drops the
        newest `keep` entries."""
        while len(self.stash) > keep and (len(self.stash) > self.STASH_MAX or
                              sum(len(p) for _, p in self.stash) * self.stash_bpt > self.stash_budget):
            old, _ = self.stash.pop(0)
            self.lib.ink_drop(self.h, old)

    PREFILL_SLICE = 4096  # a multiple of both engines' macro-prefill blocks, so slicing does not change the math
    on_progress = None    # on_progress(done, total, seconds): called after every slice of a long prompt

    def _prefill_sliced(self, toks, start):
        n = len(toks) - start
        if self.on_progress is None or n <= self.PREFILL_SLICE:
            self.prefill(toks[start:], start)
            return
        t0, done = time.time(), 0
        while done < n:
            k = min(self.PREFILL_SLICE, n - done)
            self.prefill(toks[start + done:start + done + k], start + done)
            done += k
            self.on_progress(done, n, time.time() - t0)

    def load_prompt(self, toks):
        """Bring the engine to the state after `toks`, reusing what it holds. Returns tokens processed."""
        if len(toks) >= self.n_ctx:
            raise ValueError(f"prompt of {len(toks)} tokens does not fit the {self.n_ctx}-token context")
        lcp = self.lcp(self.tokens, toks)
        best, best_l = None, 0
        for i, (sid, ptoks) in enumerate(self.stash or []):
            l = self.lcp(ptoks, toks)
            if l > best_l:
                best, best_l = i, l
        if best is not None and best_l > lcp and best_l >= self.STASH_MIN:
            # an earlier conversation fits better: stash the live one, bring that one back
            sid, ptoks = self.stash.pop(best)  # take it out first so stashing cannot evict it
            self._stash_active()
            self.stash.append((sid, ptoks))  # most recently used last
            self._trim_stash(keep=1)  # it is restored next
            pos = self.check(self.lib.ink_restore(self.h, sid))
            self.check(self.lib.ink_save(self.h, self.SNAP_PROMPT, pos))
            if pos > 0:
                self.check(self.lib.ink_save(self.h, self.SNAP_LAST, pos - 1))  # keep SNAP_LAST about this conversation
            self.tokens, self.prompt_len = list(ptoks), pos
            lcp = self.lcp(self.tokens, toks)
            print(f"cache: switched to a stashed conversation ({pos} tokens)", flush=True)
        elif lcp < self.STASH_MIN and self.prompt_len >= self.STASH_MIN:
            self._stash_active()  # about to overwrite a long conversation
        have = self.tokens
        if toks and len(toks) == self.prompt_len and lcp == len(toks):
            # identical to what the engine holds (a client retrying the same request): restore the state
            # before the last token and run just that token, so logits are fresh without a full re-prefill
            pos = self.lib.ink_restore(self.h, self.SNAP_LAST)  # -1: no snapshot yet
            if pos == len(toks) - 1:
                print(f"cache: identical prompt ({len(toks)} tokens), re-running the last token", flush=True)
                self.prefill(toks[-1:], pos)
                self.tokens, self.prompt_len = list(toks), len(toks)
                self.check(self.lib.ink_save(self.h, self.SNAP_PROMPT, len(toks)))
                return 0
        if lcp == len(have) and lcp < len(toks):
            start = lcp  # the prompt extends what the engine holds
        else:
            # diverged (or nothing new): roll back to a snapshot that lies inside the shared prefix
            # (strictly before the prompt end, so there is at least one token to process), else start over
            pos = self.lib.ink_restore(self.h, self.SNAP_PROMPT)  # -1: no snapshot yet
            if not (0 < pos <= lcp and pos < len(toks)):
                pos = self.lib.ink_restore(self.h, self.SNAP_LAST)  # just before the prompt's last token
            if not (0 < pos <= lcp and pos < len(toks)):
                pos = self.lib.ink_restore(self.h, self.SNAP_PREV)  # the previous request's prompt end
            if 0 < pos <= lcp and pos < len(toks):
                start = pos
            else:
                self.check(self.lib.ink_restore(self.h, self.SNAP_ZERO))
                start = 0
            print(f"cache: prompt diverged (held {len(have)}, prompt {len(toks)}, shared {lcp}): restarting from {start}", flush=True)
        self._prefill_sliced(toks, start)
        prev_len, self.tokens, self.prompt_len = self.prompt_len, list(toks), len(toks)
        self.check(self.lib.ink_save(self.h, self.SNAP_PREV, prev_len))  # for retries that diverge late
        self.check(self.lib.ink_save(self.h, self.SNAP_PROMPT, len(toks)))
        self.check(self.lib.ink_save(self.h, self.SNAP_LAST, len(toks) - 1))
        return len(toks) - start


# --------------------------------------------------------------------------------------------------
# chat template

def _tojson(value, indent=None, sort_keys=False, separators=None, ensure_ascii=False):
    return json.dumps(value, indent=indent, sort_keys=sort_keys, separators=separators, ensure_ascii=ensure_ascii)


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


def load_template(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA256:
        raise ValueError(f"SHA-256 checksum mismatch for chat template: {path}")
    # the Hugging Face {% generation %} block only marks assistant text for training; render its contents
    src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", raw.decode("utf-8"))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals = {"namespace": env.globals["namespace"], "raise_exception": _raise}
    env.filters = {name: env.filters[name] for name in ("dictsort", "float", "trim")}
    env.filters["tojson"] = _tojson
    return env.from_string(src)


def normalise_messages(messages):
    """OpenAI messages -> what the Inkling template expects (tool call arguments as objects)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function", {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        fn["arguments"] = {}
                tcs.append(tc)
            m["tool_calls"] = tcs
        if m.get("role") == "developer":
            m["role"] = "system"
        out.append(m)
    return out


# --------------------------------------------------------------------------------------------------
# sampling and output parsing

def filtered_probs(logits, temperature, top_p, top_k):
    k = top_k if top_k and top_k > 0 else 4096
    k = min(k, logits.size)
    idx = np.argpartition(logits, -k)[-k:]
    vals = logits[idx].astype(np.float64) / temperature
    order = np.argsort(-vals)
    idx, vals = idx[order], vals[order]
    p = np.exp(vals - vals[0])
    p /= p.sum()
    if 0 < top_p < 1:
        keep = int(np.searchsorted(np.cumsum(p), top_p) + 1)
        idx, p = idx[:keep], p[:keep] / p[:keep].sum()
    return idx, p


def sample(logits, temperature, top_p, top_k, rng):
    if temperature <= 0:
        return int(np.argmax(logits))
    idx, p = filtered_probs(logits, temperature, top_p, top_k)
    return int(rng.choice(idx, p=p))


def verify_accept_greedy(draft, pred):
    for a, d in enumerate(draft):
        if pred[a] != d:
            return a, int(pred[a])
    return len(draft), int(pred[len(draft)])


def verify_accept_probabilistic(draft, vlogits, temperature, top_p, top_k, rng):
    for a, d in enumerate(draft):
        idx, p = filtered_probs(vlogits[a], temperature, top_p, top_k)
        matches = np.nonzero(idx == d)[0]
        pd = float(p[matches[0]]) if matches.size else 0.0
        if pd >= 1.0 or (pd > 0.0 and rng.random() < pd):
            continue
        if matches.size:
            p = p.copy()
            p[matches[0]] = 0.0
            s = float(p.sum())
            p = p / s if s > 0.0 else np.ones_like(p) / p.size
        return a, int(rng.choice(idx, p=p))
    return len(draft), sample(vlogits[len(draft)], temperature, top_p, top_k, rng)


def verify_accept_spec_probabilistic(draft, draft_q, vlogits, temperature, top_p, top_k, rng):
    """Lossless speculative rejection sampling given draft distribution q per slot (idx, probs)."""
    for a, d in enumerate(draft):
        idx_p, p = filtered_probs(vlogits[a], temperature, top_p, top_k)
        idx_q, q = draft_q[a]
        mp = np.nonzero(idx_p == d)[0]
        p_d = float(p[mp[0]]) if mp.size else 0.0
        mq = np.nonzero(idx_q == d)[0]
        q_d = float(q[mq[0]]) if mq.size else 0.0
        if q_d > 0.0 and rng.random() < min(1.0, p_d / q_d):
            continue
        q_map = dict(zip(idx_q.tolist(), q.tolist()))
        q_on_p = np.array([q_map.get(int(tid), 0.0) for tid in idx_p], dtype=np.float64)
        res = np.maximum(0.0, p - q_on_p)
        s = float(res.sum())
        if s > 0.0:
            return a, int(rng.choice(idx_p, p=res / s))
        return a, int(rng.choice(idx_p, p=p))
    return len(draft), sample(vlogits[len(draft)], temperature, top_p, top_k, rng)


class PromptLookupDrafter:
    """N-gram suffix matcher over prompt + accepted tokens (never matches the live suffix itself)."""

    def __init__(self, seq=(), min_match=8, n_grams=(16, 8)):
        self.min_match = min_match
        self.n_grams = tuple(sorted({n for n in n_grams if n >= min_match} | {min_match}, reverse=True))
        self.seq = []
        self.idx = {}
        self.reset(seq)

    def _index_at(self, end):
        for n in self.n_grams:
            if end >= n:
                self.idx[(n, tuple(self.seq[end - n:end]))] = end

    def reset(self, seq):
        self.seq = list(seq)
        self.idx = {}
        for end in range(1, len(self.seq)):
            self._index_at(end)

    def append(self, tok):
        self.seq.append(tok)
        if len(self.seq) > 1:
            self._index_at(len(self.seq) - 1)

    def propose(self, max_k):
        if max_k <= 0:
            return []
        for n in self.n_grams:
            if len(self.seq) >= n:
                j = self.idx.get((n, tuple(self.seq[-n:])))
                if j is not None:
                    return list(self.seq[j:j + max_k])
        return []


class OutputParser:
    """Turns generated token ids into reasoning / text deltas and tool calls, as they arrive."""

    def __init__(self, tok, ids):
        self.tok = tok
        self.ids = ids
        self.mode = None  # None (between blocks), "header", "think", "text", "tool"
        self.block = []   # token ids of the current block's body
        self.sent = ""    # text of the current block already emitted
        self.anchor_ids = []
        self.anchor_text = ""
        self.pending = []
        self.header = []  # token ids of a tool header (the tool's name)
        self.tool_calls = []
        self.events = []  # (kind, value): ("reasoning", str) / ("content", str) / ("tool", dict)

    def _reset_block(self, mode, tok_list=None):
        self.mode = mode
        self.block = list(tok_list) if tok_list else []
        self.sent = ""
        self.anchor_ids = []
        self.anchor_text = ""
        self.pending = list(tok_list) if tok_list else []

    def _set_anchor(self):
        cand = self.pending[-1:]
        cand_txt = self.tok.decode(cand, skip_special_tokens=False)
        if not cand_txt.endswith("\ufffd") and not cand_txt.startswith("\ufffd"):
            self.anchor_ids, self.anchor_text = cand, cand_txt
            return
        cand = (self.anchor_ids + self.pending)[-4:]
        cand_txt = self.tok.decode(cand, skip_special_tokens=False)
        if not cand_txt.endswith("\ufffd") and not cand_txt.startswith("\ufffd"):
            self.anchor_ids, self.anchor_text = cand, cand_txt
        else:
            self.anchor_ids, self.anchor_text = [], ""

    def _flush(self, final=False):
        if not self.pending:
            return
        chunk = self.tok.decode(self.anchor_ids + self.pending, skip_special_tokens=False)
        if not final and chunk.endswith("\ufffd"):
            return  # a multi-byte character is not complete yet
        if chunk.startswith(self.anchor_text):
            new = chunk[len(self.anchor_text):]
            if new and self.mode in ("think", "text"):
                self.events.append(("reasoning" if self.mode == "think" else "content", new))
            self.sent += new
            self._set_anchor()
            self.pending = []
            return
        # Fallback if a token alters the decoded anchor boundary
        text = self.tok.decode(self.block, skip_special_tokens=False)
        if not final and text.endswith("\ufffd"):
            return
        new = text[len(self.sent):]
        if new and self.mode in ("think", "text"):
            self.events.append(("reasoning" if self.mode == "think" else "content", new))
        self.sent = text
        self._set_anchor()
        self.pending = []

    def feed(self, t):
        i = self.ids
        if t == i[T_MODEL]:
            self._reset_block("header")
            self.header = []
        elif self.mode == "header" and t == i[T_THINK]:
            self.mode = "think"
        elif self.mode == "header" and t == i[T_TEXT]:
            self.mode = "text"
        elif self.mode == "header" and t == i[T_TOOL]:
            self.mode = "tool"
        elif t == i[T_END]:
            if self.mode in ("think", "text"):
                self._flush(final=True)
            elif self.mode == "tool":
                self._close_tool()
            self._reset_block(None)
        elif self.mode == "header":
            self.header.append(t)
        elif self.mode in ("think", "text", "tool"):
            self.block.append(t)
            if self.mode != "tool":
                self.pending.append(t)
                self._flush()
        else:
            # text outside any block (should not happen): treat as content
            self._reset_block("text", [t])
            self._flush()

    def _close_tool(self):
        name = self.tok.decode(self.header, skip_special_tokens=False).strip()
        body = self.tok.decode(self.block, skip_special_tokens=False)
        try:
            obj = json.loads(body)
            args = obj.get("args", {})
            name = obj.get("name", name) or name
        except json.JSONDecodeError:
            args = {"_raw": body}
        call = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        self.tool_calls.append(call)
        self.events.append(("tool", call))

    def take(self):
        ev, self.events = self.events, []
        return ev


# --------------------------------------------------------------------------------------------------
# Qwen4 (qwen4exp): tokenizer + chat template come from the GGUF itself; reasoning in <think>...</think>,
# tool calls as <tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>.

Q4_THINK_END, Q4_TOOL, Q4_TOOL_END, Q4_THINK, Q4_IM_END = "</think>", "<tool_call>", "</tool_call>", "<think>", "<|im_end|>"


def gguf_architecture(path):
    """general.architecture of a GGUF (first shard is enough); '' when unreadable."""
    import struct
    try:
        with open(path, "rb") as f:
            magic, _ver, _nt, nkv = struct.unpack("<4sIQQ", f.read(24))
            if magic != b"GGUF":
                return ""
            fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

            def rstr():
                return f.read(struct.unpack("<Q", f.read(8))[0])

            def skip(t):
                if t in fixed:
                    f.read(fixed[t])
                elif t == 8:
                    rstr()
                elif t == 9:
                    et, ln = struct.unpack("<IQ", f.read(12))
                    if et == 8:
                        for _ in range(ln):
                            rstr()
                    else:
                        f.read(ln * fixed[et])

            for _ in range(nkv):
                k = rstr().decode()
                t = struct.unpack("<I", f.read(4))[0]
                if k == "general.architecture" and t == 8:
                    return rstr().decode()
                skip(t)
    except (OSError, struct.error, KeyError):
        pass
    return ""


def load_qwen4_assets(path):
    """(tokenizer, chat template source) built from the GGUF metadata."""
    import struct
    from tokenizers import AddedToken, decoders, models, pre_tokenizers
    want = {"tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.chat_template"}
    kinds = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    meta = {}
    with open(path, "rb") as f:
        _magic, _ver, _nt, nkv = struct.unpack("<4sIQQ", f.read(24))

        def rstr():
            return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", errors="replace")

        def val(t, keep):
            if t in kinds:
                fmt = "<" + kinds[t]
                v = struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
                return v
            if t == 8:
                return rstr()
            et, ln = struct.unpack("<IQ", f.read(12))
            if et == 8:
                items = [rstr() for _ in range(ln)]
                return items if keep else None
            fmt = "<%d%s" % (ln, kinds[et])
            items = struct.unpack(fmt, f.read(struct.calcsize(fmt)))
            return list(items) if keep else None

        for _ in range(nkv):
            k = rstr()
            t = struct.unpack("<I", f.read(4))[0]
            v = val(t, k in want)
            if k in want:
                meta[k] = v
    toks = meta["tokenizer.ggml.tokens"]
    merges = [tuple(m.split(" ", 1)) for m in meta["tokenizer.ggml.merges"]]
    tok = Tokenizer(models.BPE(vocab={t: i for i, t in enumerate(toks)}, merges=merges, byte_fallback=False))
    pat = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=pat, behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False)])
    tok.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False)
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False)
                            for t, tt in zip(toks, meta["tokenizer.ggml.token_type"]) if tt == 3])
    return tok, meta["tokenizer.chat_template"]


def compile_qwen4_template(src):
    src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", src)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = _raise
    env.filters["tojson"] = _tojson
    return env.from_string(src)


class Qwen4Parser(OutputParser):
    """Qwen4 output: reasoning until </think>, then text; <tool_call> blocks become OpenAI tool calls."""

    def __init__(self, tok, ids, start_mode):
        super().__init__(tok, ids)
        self._reset_block(start_mode)

    def feed(self, t):
        i = self.ids
        if t == i[Q4_THINK_END]:
            if self.mode in ("think", "text"):
                self._flush(final=True)
            self._reset_block("text")
        elif t == i[Q4_TOOL]:
            if self.mode in ("think", "text"):
                self._flush(final=True)
            self._reset_block("tool")
        elif t == i[Q4_TOOL_END]:
            if self.mode == "tool":
                self._close_tool()
            self._reset_block("text")
        elif t == i[Q4_THINK]:
            pass
        elif self.mode in ("think", "text"):
            self.block.append(t)
            self.pending.append(t)
            self._flush()
        elif self.mode == "tool":
            self.block.append(t)

    def _close_tool(self):
        body = self.tok.decode(self.block, skip_special_tokens=False)
        m = re.search(r"<function=([^>\n]+)>", body)
        name = m.group(1).strip() if m else ""
        args = {}
        for pm in re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", body, re.S):
            raw = pm.group(2)
            try:
                args[pm.group(1).strip()] = json.loads(raw)
            except json.JSONDecodeError:
                args[pm.group(1).strip()] = raw
        call = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        self.tool_calls.append(call)
        self.events.append(("tool", call))


# --------------------------------------------------------------------------------------------------
# HTTP

class Server:
    def __init__(self, args):
        self.args = args
        arch = getattr(args, "arch", "auto")
        if arch == "auto":
            arch = "qwen4" if gguf_architecture(args.model).startswith("qwen4") else "inkling"
        self.arch = arch
        if arch == "qwen4":
            self.tok, tmpl_src = load_qwen4_assets(args.model)
            self.tmpl = compile_qwen4_template(tmpl_src)
            self.ids = {s: self.tok.token_to_id(s) for s in (Q4_THINK, Q4_THINK_END, Q4_TOOL, Q4_TOOL_END, Q4_IM_END)}
            self.ids[T_STOP] = self.ids[Q4_IM_END]
            args.spec_copy, args.spec_dspark, args.spec_dflash2 = False, None, None
        else:
            assets = Path(args.assets) if args.assets else HERE
            self.tmpl = load_template(assets / "chat_template.jinja")
            self.tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
            self.ids = {s: self.tok.token_to_id(s) for s in (T_MODEL, T_THINK, T_TEXT, T_TOOL, T_END, T_STOP)}
        self.eos_id = self.tok.token_to_id("<|endoftext|>")
        lib = Path(args.lib) if args.lib else HERE.parent / "build" / "libinkling.so"
        dspark_path = getattr(args, "spec_dspark", None)
        dflash2_dir = None if getattr(args, "no_spec_dflash2", False) else getattr(args, "spec_dflash2", None)
        if dspark_path and bool(getattr(args, "spec_copy", False)):
            raise ValueError("--spec-dspark and --spec-copy are mutually exclusive")
        if dspark_path and dflash2_dir:
            raise ValueError("--spec-dspark and --spec-dflash2 are mutually exclusive")
        # The fast batched verify does not run with offloaded (CPU) experts, and the prompt-path fallback costs
        # more than speculation saves: turn it off rather than run slower than plain decoding.
        if (dspark_path or dflash2_dir or getattr(args, "spec_copy", False)) and os.environ.get("INK_OFFLOAD", "none") not in ("", "none"):
            print("speculative decoding: off (not supported with expert offloading, INK_OFFLOAD)", flush=True)
            dspark_path = None
            dflash2_dir = None
            args.spec_dflash2 = None
            args.spec_copy = False
            args.spec_dspark = None
        t0 = time.time()
        self.eng = Engine(lib, args.model, args.n_ctx, args.chunk, args.kv_bits, args.stash_ram_gb, dspark_path=dspark_path,
                          dflash2_dir=dflash2_dir)
        if self.arch == "qwen4":
            self.eng.STASH_MIN = 1 << 60  # no host-RAM conversation stashes: the 35B model keeps ~13 GiB of experts in RAM
        print(f"engine ready in {time.time() - t0:.1f} s: context {args.n_ctx}, {args.kv_bits}-bit KV cache, prompt chunk {self.eng.chunk}, vocab {self.eng.n_vocab}", flush=True)
        self.model_info = {
            "id": args.name,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "arcane" if self.arch == "qwen4" else "arcangel",
            "aliases": [args.name],
            "tags": [],
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "context_length": self.eng.n_ctx,
            "meta": {"n_ctx": self.eng.n_ctx, "n_vocab": self.eng.n_vocab},
        }
        self.lock = threading.Lock()
        self.rng = np.random.default_rng()

    def render(self, body):
        kw = dict(body.get("chat_template_kwargs") or {})
        effort = body.get("reasoning_effort") or kw.get("reasoning_effort") or self.args.reasoning_effort
        tools = body.get("tools") or None
        if body.get("tool_choice") == "none":
            tools = None
        prompt = self.tmpl.render(messages=normalise_messages(body.get("messages", [])), tools=tools,
                                  reasoning_effort=effort, add_generation_prompt=True)
        return prompt

    def generate(self, body, emit, gone=None, heartbeat=None):
        """Run one chat completion; emit(kind, value) for streaming. Returns the final result dict.
        gone(): True when the client has disconnected (checked every 16 tokens; generation stops).
        heartbeat(): called after every prefill slice, so long cold prefills can keep the stream alive."""
        prompt = self.render(body)
        toks = self.tok.encode(prompt, add_special_tokens=False).ids
        max_new = int(body.get("max_completion_tokens") or body.get("max_tokens") or self.args.max_tokens)
        max_new = max(1, min(max_new, self.eng.n_ctx - len(toks) - 1))
        temp = float(body.get("temperature", self.args.temperature))
        # body values win when present; otherwise the server flags (Qwen4 card thinking defaults: 0.95 / 20)
        top_p = float(body["top_p"]) if "top_p" in body else self.args.top_p
        top_k = int(body["top_k"]) if "top_k" in body else self.args.top_k
        rng = np.random.default_rng(body["seed"]) if body.get("seed") is not None else self.rng
        if self.arch == "qwen4":
            parser = Qwen4Parser(self.tok, self.ids, "text" if prompt.endswith(Q4_THINK_END) else "think")
        else:
            parser = OutputParser(self.tok, self.ids)
        t0 = time.time()
        n_prompt = len(toks)

        def on_progress(done, total, secs):
            print(f"prefill: {n_prompt - total + done}/{n_prompt} tokens ({100.0 * done / total:.1f}% of new) | "
                  f"{done / max(secs, 1e-9):.1f} tok/s | {secs:.1f} s", flush=True)

            if heartbeat is not None:
                heartbeat()
            if gone is not None and gone():
                raise ClientGone

        self.eng.on_progress = on_progress
        print(f"request: start | prompt {n_prompt} tokens | max_new {max_new} | temp {temp} | top_p {top_p} | top_k {top_k}", flush=True)
        try:
            processed = self.eng.load_prompt(toks)
        except ClientGone:
            return {"finish": "cancelled", "tool_calls": [], "timing": {"prompt_tokens": n_prompt,
                    "prompt_processed": 0, "prompt_s": round(time.time() - t0, 3), "completion_tokens": 0,
                    "gen_s": 0.0, "gen_tok_s": 0.0}}
        finally:
            self.eng.on_progress = None
        t1 = time.time()
        last_status = t1
        pos = len(toks)
        stop_id = self.ids[T_STOP]
        eos_id = self.eos_id
        spec_copy = bool(getattr(self.args, "spec_copy", False))
        spec_dspark = bool(getattr(self.args, "spec_dspark", None)) or bool(getattr(self.eng, "has_dspark", False))
        spec_dflash2 = bool(getattr(self.eng, "has_dflash2", False))
        draft_k = int(getattr(self.args, "spec_draft_k", 3))
        copy_k = 7 if spec_dflash2 else draft_k  # with DFlash2 the copy matches get a full check of 8
        min_match = int(getattr(self.args, "spec_min_match", 8))
        drafter = PromptLookupDrafter(toks, min_match=min_match) if spec_copy else None
        spec_steps = spec_drafted = spec_accepted = 0
        last_gone_check = 0
        n_gen, finish = 0, "length"
        gen = []
        next_tok = sample(self.eng.logits, temp, top_p, top_k, rng)
        # sampling on the GPU (temperature only): only token ids cross to the host
        gpu = temp > 0 and not (0 < top_p < 1) and top_k <= 0 and getattr(self.eng, "gpu_sample", False) and not spec_dspark
        while n_gen < max_new:
            t = next_tok
            n_gen += 1
            gen.append(t)
            if t == stop_id or t == eos_id:
                finish = "stop"
                break
            parser.feed(t)
            for kind, val in parser.take():
                emit(kind, val)
            now = time.time()
            if now - last_status >= 5.0:
                last_status = now
                print(f"decode: {n_gen} tokens | {n_gen / max(now - t1, 1e-9):.1f} tok/s | {now - t1:.1f} s", flush=True)
            if pos + 1 >= self.eng.n_ctx or n_gen >= max_new:
                break
            if gone is not None and n_gen - last_gone_check >= 16:
                last_gone_check = n_gen
                if gone():
                    finish = "cancelled"
                    break
            draft = []
            draft_q = None
            if drafter is not None:
                drafter.append(t)
                max_draft = min(copy_k, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                draft = drafter.propose(max_draft)
            if not draft and spec_dflash2:
                max_draft = min(7, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                if max_draft >= 1:
                    draft = self.eng.dflash2_draft(t, pos, max_draft)
            elif not draft and spec_dspark:
                max_draft = min(draft_k, 7, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                if max_draft >= 1:
                    if temp <= 0:
                        draft = self.eng.dspark_draft_greedy(t, pos, max_draft)
                    else:
                        self.eng.dspark_backbone(t, pos, max_draft)
                        draft_q = []
                        prev = t
                        for s_i in range(max_draft):
                            dlogits = self.eng.dspark_markov_step(s_i, prev)
                            idx_q, q_p = filtered_probs(dlogits, temp, top_p, top_k)
                            prev = int(rng.choice(idx_q, p=q_p))
                            draft.append(prev)
                            draft_q.append((idx_q, q_p))
            if not draft:
                if temp <= 0:
                    next_tok = self.eng.step_argmax(t, pos)
                elif gpu:
                    next_tok = self.eng.step_sample(t, pos, temp, int(rng.integers(1 << 63)))
                else:
                    self.eng.step(t, pos)
                    next_tok = sample(self.eng.logits, temp, top_p, top_k, rng)
                self.eng.drafter_inject(1, pos)
                self.eng.tokens.append(t)
                pos += 1
            else:
                batch = [t] + draft
                if temp <= 0:
                    pred = self.eng.verify_argmax(batch, pos)
                    a, next_tok = verify_accept_greedy(draft, pred)
                elif gpu:
                    a, next_tok = self.eng.verify_sample(batch, pos, temp, int(rng.integers(1 << 63)))
                else:
                    vlogits = self.eng.verify(batch, pos)
                    if spec_dspark:
                        a, next_tok = verify_accept_spec_probabilistic(draft, draft_q, vlogits, temp, top_p, top_k, rng)
                    else:
                        a, next_tok = verify_accept_probabilistic(draft, vlogits, temp, top_p, top_k, rng)
                spec_steps += 1
                spec_drafted += len(draft)
                spec_accepted += a
                stop_i = next((i for i, dt in enumerate(draft[:a]) if dt == stop_id or dt == eos_id), None)
                if stop_i is not None:
                    self.eng.commit(stop_i + 1)
                    self.eng.drafter_inject(stop_i + 1, pos)
                    self.eng.tokens.extend(batch[:stop_i + 1])
                    pos += stop_i + 1
                    for dt in draft[:stop_i]:
                        n_gen += 1
                        gen.append(dt)
                        if drafter is not None:
                            drafter.append(dt)
                        parser.feed(dt)
                        for kind, val in parser.take():
                            emit(kind, val)
                    n_gen += 1
                    gen.append(draft[stop_i])
                    finish = "stop"
                    break
                self.eng.commit(a + 1)
                self.eng.drafter_inject(a + 1, pos)
                self.eng.tokens.extend(batch[:a + 1])
                pos += a + 1
                for dt in draft[:a]:
                    n_gen += 1
                    gen.append(dt)
                    if drafter is not None:
                        drafter.append(dt)
                    parser.feed(dt)
                    for kind, val in parser.take():
                        emit(kind, val)
        t2 = time.time()
        if os.environ.get("ARCANGEL_TRACE"):  # developer aid: the token ids of every request, one JSON line each
            with open(os.environ["ARCANGEL_TRACE"], "a") as f:
                f.write(json.dumps({"prompt": toks, "gen": gen, "temp": temp}) + "\n")
        if parser.mode in ("think", "text"):
            parser._flush(final=True)
            for kind, val in parser.take():
                emit(kind, val)
        if parser.tool_calls and finish == "stop":
            finish = "tool_calls"
        timing = {"prompt_tokens": len(toks), "prompt_processed": processed, "prompt_s": round(t1 - t0, 3),
                  "completion_tokens": n_gen, "gen_s": round(t2 - t1, 3),
                  "gen_tok_s": round(n_gen / max(t2 - t1, 1e-9), 2)}
        if spec_copy or spec_dspark or spec_dflash2:
            timing["spec_steps"] = spec_steps
            timing["spec_drafted"] = spec_drafted
            timing["spec_accepted"] = spec_accepted
        spec_note = ""
        if spec_steps:
            spec_note = f", {spec_accepted} of {spec_drafted} drafted tokens kept in {spec_steps} checks"
        pe_ms, ev_ms = (t1 - t0) * 1000.0, (t2 - t1) * 1000.0
        print(f"prompt eval time = {pe_ms:10.2f} ms / {processed:6d} tokens ({pe_ms / max(processed, 1):8.2f} ms per token, "
              f"{processed / max(t1 - t0, 1e-9):9.2f} tokens per second) | cached {len(toks) - processed}", flush=True)
        print(f"       eval time = {ev_ms:10.2f} ms / {n_gen:6d} tokens ({ev_ms / max(n_gen, 1):8.2f} ms per token, "
              f"{n_gen / max(t2 - t1, 1e-9):9.2f} tokens per second)", flush=True)
        print(f"      total time = {pe_ms + ev_ms:10.2f} ms / {processed + n_gen:6d} tokens", flush=True)
        print(f"request: prompt {len(toks)} ({processed} new, {t1 - t0:.2f} s), generated {n_gen} "
              f"at {timing['gen_tok_s']} tok/s{spec_note}, finish {finish}", flush=True)
        return {"finish": finish, "tool_calls": parser.tool_calls, "timing": timing}


def make_handler(server):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            pass

        def gone(self):
            """The client closed the connection (readable with no data = EOF)."""
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except OSError:
                return True

        def _json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self._json(200, {"status": "ok"})
            if self.path.rstrip("/") == "/v1/models":
                return self._json(200, {"object": "list", "data": [server.model_info]})
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._json(404, {"error": {"message": "not found"}})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except json.JSONDecodeError as e:
                return self._json(400, {"error": {"message": f"bad JSON: {e}"}})
            cid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            stream = bool(body.get("stream"))
            with server.lock:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    n_tools = [0]

                    def send(obj):
                        data = ("data: " + (obj if isinstance(obj, str) else json.dumps(obj)) + "\n\n").encode()
                        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                        self.wfile.flush()

                    def chunk(delta, finish=None, usage=None):
                        c = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": server.args.name,
                             "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                        if usage is not None:
                            c["usage"] = usage
                        send(c)

                    def emit(kind, val):
                        if kind == "content":
                            chunk({"content": val})
                        elif kind == "reasoning":
                            chunk({"reasoning_content": val})
                        elif kind == "tool":
                            chunk({"tool_calls": [{"index": n_tools[0], **val}]})
                            n_tools[0] += 1

                    def keepalive():
                        data = b": keepalive\n\n"
                        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                        self.wfile.flush()

                    try:
                        chunk({"role": "assistant", "content": ""})
                        res = server.generate(body, emit, self.gone, keepalive)
                        if res["finish"] == "cancelled":
                            print("client went away: generation stopped", flush=True)
                            return
                        t = res["timing"]
                        usage = {"prompt_tokens": t["prompt_tokens"], "completion_tokens": t["completion_tokens"],
                                 "total_tokens": t["prompt_tokens"] + t["completion_tokens"]}
                        chunk({}, res["finish"], usage if (body.get("stream_options") or {}).get("include_usage") else None)
                        send("[DONE]")
                        self.wfile.write(b"0\r\n\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        print("client went away", flush=True)
                    except Exception as e:  # report inside the stream
                        print(f"error: {e}", flush=True)
                        try:
                            send({"error": {"message": str(e)}})
                            self.wfile.write(b"0\r\n\r\n")
                        except Exception:
                            pass
                    return
                parts = {"content": [], "reasoning": []}

                def emit(kind, val):
                    if kind in parts:
                        parts[kind].append(val)

                try:
                    res = server.generate(body, emit, self.gone)
                    if res["finish"] == "cancelled":
                        print("client went away: generation stopped", flush=True)
                        return
                except Exception as e:
                    return self._json(500, {"error": {"message": str(e)}})
                msg = {"role": "assistant", "content": "".join(parts["content"]) or None}
                if parts["reasoning"]:
                    msg["reasoning_content"] = "".join(parts["reasoning"])
                if res["tool_calls"]:
                    msg["tool_calls"] = res["tool_calls"]
                t = res["timing"]
                self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": server.args.name,
                                 "choices": [{"index": 0, "message": msg, "finish_reason": res["finish"]}],
                                 "usage": {"prompt_tokens": t["prompt_tokens"], "completion_tokens": t["completion_tokens"],
                                           "total_tokens": t["prompt_tokens"] + t["completion_tokens"]},
                                 "timings": t})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arch", default="auto", choices=("auto", "inkling", "qwen4"),
                    help="model family (auto: from the GGUF's general.architecture)")
    ap.add_argument("--lib", default=None, help="libinkling.so (default: ../build/libinkling.so)")
    ap.add_argument("--assets", default=None, help="directory with tokenizer.json and chat_template.jinja (default: next to this file)")
    ap.add_argument("--n-ctx", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=0, help="prompt chunk size (0: the largest of 1024/512/256/128 that fits the free VRAM)")
    ap.add_argument("--kv-bits", type=int, default=8, choices=(8, 4), help="K/V cache precision")
    ap.add_argument("--stash-ram-gb", type=float, default=None,
                    help="host RAM for stashed conversations (default: a quarter of the machine's RAM)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--name", default="inkling-2-mini")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95, help="default top_p when the request omits it (Qwen4 thinking card: 0.95)")
    ap.add_argument("--top-k", type=int, default=20, help="default top_k when the request omits it (Qwen4 thinking card: 20)")
    ap.add_argument("--max-tokens", type=int, default=8192)
    # speculative decoding defaults from the environment (ARCANGEL_SPEC: copy or a DSpark GGUF; ARCANGEL_DFLASH2: the
    # drafter's folder or off), so a container's env file can set them; run.sh passes them as flags
    env_spec = os.environ.get("ARCANGEL_SPEC", "")
    env_d2 = os.environ.get("ARCANGEL_DFLASH2", "")
    env_d2 = None if env_d2.lower() in ("", "off", "none", "0", "no", "false") else env_d2
    ap.add_argument("--spec-copy", action="store_true", default=env_spec == "copy",
                    help="enable prompt-lookup copy-drafting speculative decoding (default: ARCANGEL_SPEC=copy)")
    ap.add_argument("--spec-dspark", default=env_spec if env_spec.endswith(".gguf") else None,
                    help="path to dspark-Inkling-2-Mini GGUF for native speculative decoding")
    ap.add_argument("--spec-dflash2", default=env_d2,
                    help="folder with the DFlash2 drafter (config.json + model.safetensors of incoai/Inkling-2-Mini-DFlash2); "
                         "combines with --spec-copy (copy matches first); default: ARCANGEL_DFLASH2")
    ap.add_argument("--no-spec-dflash2", action="store_true", help="do not use the DFlash2 drafter (overrides --spec-dflash2)")
    ap.add_argument("--spec-draft-k", type=int, default=int(os.environ.get("ARCANGEL_SPEC_K", "3")), choices=range(1, 8), help="max draft tokens per speculative step (1..7)")
    ap.add_argument("--spec-min-match", type=int, default=8, help="minimum suffix match length for copy drafting")
    args = ap.parse_args()
    server = Server(args)
    class Quiet(ThreadingHTTPServer):
        def handle_error(self, request, client_address):
            if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
                return  # a client hung up mid-request: nothing to report
            super().handle_error(request, client_address)

    httpd = Quiet((args.host, args.port), make_handler(server))
    print(f"listening on http://{args.host}:{args.port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
