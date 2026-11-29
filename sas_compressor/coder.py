"""Deterministic integer byte-renormalizing range coder and binary bitstream framing.

All coding and decoding operations use pure integer arithmetic with 14-bit CDFs
(TOTAL_FREQ = 16384) and zero floating-point operations.
"""

from __future__ import annotations

from bisect import bisect_right
import struct
from typing import Any

import numpy as np

PROB_BITS: int = 14
TOTAL_FREQ: int = 1 << PROB_BITS  # 16384

MAGIC: bytes = b"SASP"
VERSION: int = 5
_UNIGRAM_PRIOR_LEN: int = 256
_FLAG_HAS_PRIOR: int = 0x01
_FLAG_USE_WV_WO: int = 0x10
_FLAG_USE_BIASES: int = 0x20
_FLAG_EXT_PREC: int = 0x40
_VALID_FLAGS_MASK: int = (
    _FLAG_HAS_PRIOR | _FLAG_USE_WV_WO | _FLAG_USE_BIASES | _FLAG_EXT_PREC
)

# 32-bit range with byte renormalization and carry propagation (LZMA/Schindler style).
# Invariant before every symbol: rng >= _TOP (2^24), so r = rng >> 14 >= 1024 >= 1.
_TOP: int = 1 << 24
_MASK32: int = 0xFFFFFFFF
_HIGH_BYTE_LIMIT: int = 0xFF000000

# Bitstream framing structs (little-endian):
# Header: magic(4s), version(B), original_len(I),
#         vocab_size(H), d_model(H), n_heads(B), d_ff(H),
#         n_layers(B), context_len(H), init_seed(I), num_steps(H)
_HEADER_STRUCT = struct.Struct("<4sBIHHBHBHIH")

# BatchStepRecord: master_seed(I), sign_mask(H), scale(B), group_and_mode(B)
_STEP_STRUCT = struct.Struct("<IHBB")
BATCH_STEP_RECORD_BYTES: int = _STEP_STRUCT.size
STEP_RECORD_BYTES: int = BATCH_STEP_RECORD_BYTES

# Payload length prefix: payload_len(I)
_PAYLOAD_LEN_STRUCT = struct.Struct("<I")


def _get_field(obj: Any, name: str) -> int:
    """Extract an integer field from either a dict or an attribute-bearing object."""
    if isinstance(obj, dict):
        return int(obj[name])
    return int(getattr(obj, name))


def _get_int_field(obj: Any, name: str, default: int) -> int:
    """Extract an optional integer field from a dict or object."""
    if isinstance(obj, dict):
        return int(obj.get(name, default))
    return int(getattr(obj, name, default))


def _get_bool_field(obj: Any, name: str) -> bool:
    """Extract an optional boolean field (default False) from a dict or object."""
    if isinstance(obj, dict):
        return bool(obj.get(name, False))
    return bool(getattr(obj, name, False))


class RangeEncoder:
    """32-bit integer byte-renormalizing range coder using 14-bit CDFs."""

    def __init__(self) -> None:
        self._low: int = 0
        self._rng: int = _MASK32
        self._cache: int = 0
        self._cache_size: int = 1
        self._out: bytearray = bytearray()
        self._symbols_encoded: int = 0
        self._finished: bool = False
        self._payload: bytes = b""

    def _shift_low(self) -> None:
        low = self._low
        if low < _HIGH_BYTE_LIMIT or (low >> 32) != 0:
            carry = low >> 32
            self._out.append((self._cache + carry) & 0xFF)
            if self._cache_size > 1:
                fill = b"\x00" if carry else b"\xff"
                self._out.extend(fill * (self._cache_size - 1))
            self._cache = (low >> 24) & 0xFF
            self._cache_size = 1
        else:
            self._cache_size += 1
        self._low = (low << 8) & _MASK32

    def encode_symbol(self, cdf: np.ndarray, symbol: int) -> None:
        """Encode a single symbol using a 14-bit integer CDF array."""
        if self._finished:
            raise RuntimeError("Cannot encode after finish() has been called.")

        sym = int(symbol)
        if cdf.ndim != 1 or cdf.shape[0] < 2:
            raise ValueError(f"Expected 1D CDF with length >= 2, got shape {cdf.shape}.")
        if sym < 0 or sym >= cdf.shape[0] - 1:
            raise ValueError(f"Symbol {sym} out of range for CDF of length {cdf.shape[0]}.")

        cdf_lo = int(cdf[sym])
        cdf_hi = int(cdf[sym + 1])
        if cdf_lo < 0 or cdf_hi > TOTAL_FREQ or cdf_lo >= cdf_hi:
            raise ValueError(
                f"Invalid CDF interval [{cdf_lo}, {cdf_hi}) for symbol {sym} "
                f"(TOTAL_FREQ={TOTAL_FREQ})."
            )

        rng = self._rng
        r = rng >> PROB_BITS
        self._low += r * cdf_lo
        if cdf_hi < TOTAL_FREQ:
            rng = r * (cdf_hi - cdf_lo)
        else:
            rng -= r * cdf_lo

        while rng < _TOP:
            self._shift_low()
            rng <<= 8

        self._rng = rng
        self._symbols_encoded += 1

    def encode_symbols(self, cdfs: np.ndarray, symbols: np.ndarray) -> None:
        """Encode a batch of symbols given a 2D array of 14-bit integer CDFs.

        Args:
            cdfs: Integer array of shape (N, V + 1).
            symbols: 1D integer array of shape (N,).
        """
        if self._finished:
            raise RuntimeError("Cannot encode after finish() has been called.")

        cdfs_arr = np.asarray(cdfs)
        syms_arr = np.asarray(symbols, dtype=np.int64)
        if cdfs_arr.ndim != 2 or cdfs_arr.shape[1] < 2:
            raise ValueError(f"Expected 2D CDFs with shape (N, >=2), got {cdfs_arr.shape}.")
        if syms_arr.ndim != 1 or syms_arr.shape[0] != cdfs_arr.shape[0]:
            raise ValueError(
                f"Expected 1D symbols of length {cdfs_arr.shape[0]}, got shape {syms_arr.shape}."
            )

        n = int(syms_arr.shape[0])
        if n == 0:
            return

        max_sym = cdfs_arr.shape[1] - 2
        if int(syms_arr.min()) < 0 or int(syms_arr.max()) > max_sym:
            raise ValueError("One or more symbols are out of range for the provided CDFs.")

        rows = np.arange(n)
        lo_arr = cdfs_arr[rows, syms_arr]
        hi_arr = cdfs_arr[rows, syms_arr + 1]
        if int(lo_arr.min()) < 0 or int(hi_arr.max()) > TOTAL_FREQ or bool(np.any(lo_arr >= hi_arr)):
            raise ValueError("Invalid CDF interval encountered in batch.")

        lo_list = lo_arr.tolist()
        hi_list = hi_arr.tolist()

        low = self._low
        rng = self._rng
        cache = self._cache
        cache_size = self._cache_size
        out = self._out
        out_append = out.append
        out_extend = out.extend
        prob_bits = PROB_BITS
        total_freq = TOTAL_FREQ
        top = _TOP
        mask32 = _MASK32
        high_limit = _HIGH_BYTE_LIMIT

        for cdf_lo, cdf_hi in zip(lo_list, hi_list):
            r = rng >> prob_bits
            low += r * cdf_lo
            if cdf_hi < total_freq:
                rng = r * (cdf_hi - cdf_lo)
            else:
                rng -= r * cdf_lo

            while rng < top:
                if low < high_limit or (low >> 32) != 0:
                    carry = low >> 32
                    out_append((cache + carry) & 0xFF)
                    if cache_size > 1:
                        out_extend((b"\x00" if carry else b"\xff") * (cache_size - 1))
                    cache = (low >> 24) & 0xFF
                    cache_size = 1
                else:
                    cache_size += 1
                low = (low << 8) & mask32
                rng <<= 8

        self._low = low
        self._rng = rng
        self._cache = cache
        self._cache_size = cache_size
        self._symbols_encoded += n

    def finish(self) -> bytes:
        """Flush encoder state and return the compressed payload bytes."""
        if self._finished:
            return self._payload

        self._finished = True
        if self._symbols_encoded == 0:
            self._payload = b""
            return self._payload

        for _ in range(5):
            self._shift_low()

        self._payload = bytes(self._out)
        return self._payload


class RangeDecoder:
    """32-bit integer byte-renormalizing range decoder matching RangeEncoder bit-for-bit."""

    def __init__(self, payload: bytes) -> None:
        self._payload: bytes = bytes(payload)
        self._payload_len: int = len(self._payload)
        self._pos: int = 0
        self._rng: int = _MASK32
        self._code: int = 0

        for _ in range(5):
            if self._pos < self._payload_len:
                b = self._payload[self._pos]
                self._pos += 1
            else:
                b = 0
            self._code = ((self._code << 8) | b) & _MASK32

    def decode_symbol(self, cdf: np.ndarray) -> int:
        """Decode the next symbol given a 14-bit integer CDF array."""
        if cdf.ndim != 1 or cdf.shape[0] < 2:
            raise ValueError(f"Expected 1D CDF with length >= 2, got shape {cdf.shape}.")
        if int(cdf[0]) != 0 or int(cdf[-1]) != TOTAL_FREQ:
            raise ValueError(
                f"CDF endpoints must be 0 and {TOTAL_FREQ}, got {int(cdf[0])} and {int(cdf[-1])}."
            )

        rng = self._rng
        code = self._code
        r = rng >> PROB_BITS
        value = code // r
        if value >= TOTAL_FREQ:
            value = TOTAL_FREQ - 1

        sym = int(np.searchsorted(cdf, value, side="right")) - 1
        if sym < 0 or sym >= cdf.shape[0] - 1:
            raise ValueError(f"Decoded symbol index {sym} out of bounds for value {value}.")

        cdf_lo = int(cdf[sym])
        cdf_hi = int(cdf[sym + 1])
        if cdf_lo >= cdf_hi:
            raise ValueError(f"Degenerate CDF interval [{cdf_lo}, {cdf_hi}) at symbol {sym}.")

        code -= r * cdf_lo
        if cdf_hi < TOTAL_FREQ:
            rng = r * (cdf_hi - cdf_lo)
        else:
            rng -= r * cdf_lo

        payload = self._payload
        payload_len = self._payload_len
        pos = self._pos
        while rng < _TOP:
            if pos < payload_len:
                b = payload[pos]
                pos += 1
            else:
                b = 0
            code = (code << 8) | b
            rng <<= 8

        self._pos = pos
        self._rng = rng
        self._code = code
        return sym

    def decode_symbols(self, cdfs: np.ndarray) -> np.ndarray:
        """Decode a batch of symbols given a 2D array of 14-bit integer CDFs.

        Args:
            cdfs: Integer array of shape (N, V + 1).

        Returns:
            1D int64 numpy array of decoded symbols of shape (N,).
        """
        cdfs_arr = np.asarray(cdfs)
        if cdfs_arr.ndim != 2 or cdfs_arr.shape[1] < 2:
            raise ValueError(f"Expected 2D CDFs with shape (N, >=2), got {cdfs_arr.shape}.")

        n = int(cdfs_arr.shape[0])
        if n == 0:
            return np.empty(0, dtype=np.int64)

        if bool(np.any(cdfs_arr[:, 0] != 0)) or bool(np.any(cdfs_arr[:, -1] != TOTAL_FREQ)):
            raise ValueError(f"All CDFs must have endpoints 0 and {TOTAL_FREQ}.")

        cdfs_list = cdfs_arr.tolist()
        out_syms: list[int] = []
        out_append = out_syms.append

        payload = self._payload
        payload_len = self._payload_len
        pos = self._pos
        rng = self._rng
        code = self._code
        prob_bits = PROB_BITS
        total_freq = TOTAL_FREQ
        top = _TOP
        search = bisect_right

        for cdf_row in cdfs_list:
            r = rng >> prob_bits
            value = code // r
            if value >= total_freq:
                value = total_freq - 1

            sym = search(cdf_row, value) - 1
            cdf_lo = cdf_row[sym]
            cdf_hi = cdf_row[sym + 1]
            if cdf_lo >= cdf_hi:
                raise ValueError(f"Degenerate CDF interval [{cdf_lo}, {cdf_hi}) at symbol {sym}.")

            code -= r * cdf_lo
            if cdf_hi < total_freq:
                rng = r * (cdf_hi - cdf_lo)
            else:
                rng -= r * cdf_lo

            while rng < top:
                if pos < payload_len:
                    b = payload[pos]
                    pos += 1
                else:
                    b = 0
                code = (code << 8) | b
                rng <<= 8

            out_append(sym)

        self._pos = pos
        self._rng = rng
        self._code = code
        return np.array(out_syms, dtype=np.int64)


def pack_bitstream(
    original_len: int,
    model_config: Any,
    steps: list[Any],
    payload: bytes,
    unigram_prior: np.ndarray | None = None,
) -> bytes:
    """Serialize header, optional 256-byte unigram prior, accepted ES steps, and payload."""
    if original_len < 0:
        raise ValueError(f"original_len must be non-negative, got {original_len}.")
    if len(steps) > 0xFFFF:
        raise ValueError(f"Too many steps ({len(steps)}); maximum is 65535.")

    prior_bytes: bytes | None = None
    if unigram_prior is not None:
        prior_arr = np.asarray(unigram_prior)
        if prior_arr.shape != (_UNIGRAM_PRIOR_LEN,) or prior_arr.dtype != np.uint8:
            raise ValueError(
                f"unigram_prior must be a uint8 array of shape ({_UNIGRAM_PRIOR_LEN},), "
                f"got shape {prior_arr.shape} and dtype {prior_arr.dtype}."
            )
        prior_bytes = prior_arr.tobytes()

    payload_bytes = bytes(payload)
    out = bytearray()
    out.extend(
        _HEADER_STRUCT.pack(
            MAGIC,
            VERSION,
            int(original_len),
            _get_field(model_config, "vocab_size"),
            _get_field(model_config, "d_model"),
            _get_field(model_config, "n_heads"),
            _get_field(model_config, "d_ff"),
            _get_field(model_config, "n_layers"),
            _get_field(model_config, "context_len"),
            _get_field(model_config, "init_seed"),
            len(steps),
        )
    )

    weight_bits = _get_int_field(model_config, "weight_bits", 8)
    act_q_bits = _get_int_field(model_config, "act_q_bits", 8)
    has_ext_prec = (weight_bits != 8) or (act_q_bits != 8)

    flags = 0
    if prior_bytes is not None:
        flags |= _FLAG_HAS_PRIOR
    if _get_bool_field(model_config, "use_wv_wo"):
        flags |= _FLAG_USE_WV_WO
    if _get_bool_field(model_config, "use_biases"):
        flags |= _FLAG_USE_BIASES
    if has_ext_prec:
        flags |= _FLAG_EXT_PREC

    out.append(flags)
    if has_ext_prec:
        out.append(weight_bits & 0xFF)
        out.append(act_q_bits & 0xFF)
    if prior_bytes is not None:
        out.extend(prior_bytes)

    for step in steps:
        group = _get_field(step, "group")
        mode = _get_field(step, "mode")
        if group < 0 or group > 15 or mode < 0 or mode > 15:
            raise ValueError(
                f"group and mode must each fit in 4 bits [0, 15], got group={group}, mode={mode}."
            )
        group_and_mode = (group << 4) | mode
        out.extend(
            _STEP_STRUCT.pack(
                _get_field(step, "master_seed"),
                _get_field(step, "sign_mask"),
                _get_field(step, "scale"),
                group_and_mode,
            )
        )

    out.extend(_PAYLOAD_LEN_STRUCT.pack(len(payload_bytes)))
    out.extend(payload_bytes)
    return bytes(out)


def unpack_bitstream(
    blob: bytes,
) -> tuple[int, dict[str, int], list[dict[str, int]], bytes, np.ndarray | None]:
    """Deserialize a bitstream created by pack_bitstream.

    Returns:
        (original_len, config_dict, step_dicts, payload, unigram_prior)
    """
    buf = bytes(blob)
    if len(buf) < _HEADER_STRUCT.size + 1 + _PAYLOAD_LEN_STRUCT.size:
        raise ValueError("Bitstream is too short to contain a valid header.")

    (
        magic,
        version,
        original_len,
        vocab_size,
        d_model,
        n_heads,
        d_ff,
        n_layers,
        context_len,
        init_seed,
        num_steps,
    ) = _HEADER_STRUCT.unpack_from(buf, 0)

    if magic != MAGIC:
        raise ValueError(f"Invalid bitstream magic: expected {MAGIC!r}, got {magic!r}.")
    if version != VERSION:
        raise ValueError(f"Unsupported bitstream version: expected {VERSION}, got {version}.")

    offset = _HEADER_STRUCT.size
    flags = buf[offset]
    offset += 1

    if (flags & ~_VALID_FLAGS_MASK) != 0:
        raise ValueError(f"Invalid unigram prior flag: {flags}.")

    has_prior = (flags & _FLAG_HAS_PRIOR) != 0
    use_wv_wo = (flags & _FLAG_USE_WV_WO) != 0
    use_biases = (flags & _FLAG_USE_BIASES) != 0
    has_ext_prec = (flags & _FLAG_EXT_PREC) != 0

    weight_bits = 8
    act_q_bits = 8
    if has_ext_prec:
        if len(buf) < offset + 2 + _PAYLOAD_LEN_STRUCT.size:
            raise ValueError("Bitstream is truncated in precision metadata.")
        weight_bits = buf[offset]
        act_q_bits = buf[offset + 1]
        offset += 2

    unigram_prior: np.ndarray | None
    if not has_prior:
        unigram_prior = None
    else:
        if len(buf) < offset + _UNIGRAM_PRIOR_LEN + _PAYLOAD_LEN_STRUCT.size:
            raise ValueError("Bitstream is truncated in unigram prior.")
        unigram_prior = np.frombuffer(
            buf, dtype=np.uint8, count=_UNIGRAM_PRIOR_LEN, offset=offset
        ).copy()
        offset += _UNIGRAM_PRIOR_LEN

    steps_bytes = num_steps * _STEP_STRUCT.size
    if len(buf) < offset + steps_bytes + _PAYLOAD_LEN_STRUCT.size:
        raise ValueError("Bitstream is truncated in step records or payload length.")

    step_dicts: list[dict[str, int]] = []
    for _ in range(num_steps):
        master_seed, sign_mask, scale, group_and_mode = _STEP_STRUCT.unpack_from(buf, offset)
        offset += _STEP_STRUCT.size
        step_dicts.append(
            {
                "master_seed": master_seed,
                "sign_mask": sign_mask,
                "scale": scale,
                "group": (group_and_mode >> 4) & 0x0F,
                "mode": group_and_mode & 0x0F,
            }
        )

    (payload_len,) = _PAYLOAD_LEN_STRUCT.unpack_from(buf, offset)
    offset += _PAYLOAD_LEN_STRUCT.size

    if len(buf) != offset + payload_len:
        raise ValueError(
            f"Bitstream payload length mismatch: expected {payload_len} bytes, "
            f"found {len(buf) - offset} bytes."
        )

    payload = buf[offset : offset + payload_len]
    config_dict: dict[str, Any] = {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_heads": n_heads,
        "d_ff": d_ff,
        "n_layers": n_layers,
        "context_len": context_len,
        "init_seed": init_seed,
    }
    if use_wv_wo:
        config_dict["use_wv_wo"] = True
    if use_biases:
        config_dict["use_biases"] = True
    if has_ext_prec:
        config_dict["weight_bits"] = weight_bits
        config_dict["act_q_bits"] = act_q_bits
    return original_len, config_dict, step_dicts, payload, unigram_prior
