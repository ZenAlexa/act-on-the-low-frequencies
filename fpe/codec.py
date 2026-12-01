"""Frequency-prefix execution: a message of the lowest cosine rows of an action chunk.

The sender applies the orthonormal type-II DCT along time, as FAST does, rounds the coefficients at
scale s and writes whole frequency rows in geometric bands of one, two, four, ... rows. The message
of the first k rows, k a band end, decodes to a chunk of all L steps: the receiver sets the missing
rows to zero before the inverse DCT (Eq. 1 of the paper). The GPU runners import this module on
Python 3.10 with NumPy 1.26.
"""

from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass
from functools import cache
from typing import Sequence

import numpy as np

# Wire format of the recorded messages: header, then per band one segment record and its rows.
MAGIC = b"CBSP"
VERSION = 1
_HEADER = struct.Struct(">4sBBHHd32s")
_SEGMENT = struct.Struct(">BHd")
_FREQUENCY = struct.Struct(">H")
_MAX_SIGNED = (1 << 62) - 1


def _require_positive_finite(value: float, *, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _binding_bytes(binding: str) -> bytes:
    if (
        not isinstance(binding, str)
        or len(binding) != 64
        or any(character not in "0123456789abcdef" for character in binding)
    ):
        raise ValueError("the binding must be a lowercase SHA-256")
    return bytes.fromhex(binding)


@cache
def orthonormal_dct_matrix(horizon: int) -> np.ndarray:
    """Return the orthonormal DCT-II matrix C used by FAST along physical time."""

    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 0 < horizon <= 65535:
        raise ValueError("horizon must be an integer in [1, 65535]")
    sample = np.arange(horizon, dtype=np.float64) + 0.5
    frequency = np.arange(horizon, dtype=np.float64)[:, None]
    matrix = np.cos(math.pi * frequency * sample[None, :] / horizon)
    matrix[0] *= math.sqrt(1.0 / horizon)
    if horizon > 1:
        matrix[1:] *= math.sqrt(2.0 / horizon)
    matrix.setflags(write=False)
    return matrix


def temporal_dct(action_chunk: np.ndarray) -> np.ndarray:
    """Z = C X: row r of the result holds frequency r of every action dimension."""

    action = np.asarray(action_chunk, dtype=np.float64)
    if action.ndim != 2 or not action.shape[0] or not action.shape[1]:
        raise ValueError("action_chunk must have shape [horizon, action_dim]")
    if action.shape[0] > 65535 or action.shape[1] > 65535:
        raise ValueError("action_chunk dimensions exceed the message format")
    if not np.isfinite(action).all():
        raise ValueError("action_chunk must be finite")
    return orthonormal_dct_matrix(action.shape[0]) @ action


def temporal_idct(coefficients: np.ndarray) -> np.ndarray:
    """X = C^T Z, the inverse of temporal_dct."""

    coeff = np.asarray(coefficients, dtype=np.float64)
    if coeff.ndim != 2 or not coeff.shape[0] or not coeff.shape[1]:
        raise ValueError("coefficients must have shape [horizon, action_dim]")
    if not np.isfinite(coeff).all():
        raise ValueError("coefficients must be finite")
    return orthonormal_dct_matrix(coeff.shape[0]).T @ coeff


def _zigzag_encode(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("a coefficient must be an integer")
    integer = int(value)
    if abs(integer) > _MAX_SIGNED:
        raise ValueError("a coefficient exceeds the signed message range")
    return 2 * integer if integer >= 0 else -2 * integer - 1


def _signed_varint(value: int) -> bytes:
    unsigned = _zigzag_encode(value)
    payload = bytearray()
    while True:
        current = unsigned & 0x7F
        unsigned >>= 7
        payload.append(current | (0x80 if unsigned else 0))
        if not unsigned:
            return bytes(payload)


def _read_signed_varint(payload: bytes, offset: int) -> tuple[int, int]:
    unsigned = 0
    shift = 0
    for _ in range(10):
        if offset >= len(payload):
            raise ValueError("truncated coefficient varint")
        current = payload[offset]
        offset += 1
        unsigned |= (current & 0x7F) << shift
        if not current & 0x80:
            value = unsigned // 2 if unsigned % 2 == 0 else -(unsigned // 2) - 1
            if abs(value) > _MAX_SIGNED:
                raise ValueError("decoded coefficient exceeds the signed message range")
            return value, offset
        shift += 7
    raise ValueError("coefficient varint is too long")


def geometric_band_ends(horizon: int) -> tuple[int, ...]:
    """Bands of one, two, four, ... rows, ending exactly at ``horizon``: (1, 2, 4, 8) for L = 8."""

    orthonormal_dct_matrix(horizon)  # validates the shared horizon contract
    ends: list[int] = []
    endpoint = 1
    while endpoint < horizon:
        ends.append(endpoint)
        endpoint *= 2
    ends.append(horizon)
    return tuple(ends)


def _validate_layout(
    horizon: int,
    band_ends: Sequence[int] | None,
    frequency_order: Sequence[int] | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    ends = tuple(geometric_band_ends(horizon) if band_ends is None else band_ends)
    if not ends or len(ends) > 255:
        raise ValueError("the message format requires between one and 255 bands")
    if any(isinstance(end, bool) or not isinstance(end, int) for end in ends):
        raise ValueError("band endpoints must be integers")
    if any(left >= right for left, right in zip((0, *ends[:-1]), ends, strict=True)) or ends[-1] != horizon:
        raise ValueError("band endpoints must increase strictly and end at the horizon")
    order = tuple(range(horizon) if frequency_order is None else frequency_order)
    if len(order) != horizon or set(order) != set(range(horizon)):
        raise ValueError("frequency_order must be a permutation of every temporal frequency")
    if any(isinstance(index, bool) or not isinstance(index, int) for index in order):
        raise ValueError("frequency_order entries must be integers")
    return ends, order


def _nonincreasing_upper_certificates(true_tails: Sequence[float]) -> tuple[float, ...]:
    """Round upward, then remove floating-reduction inversions between nested tails."""

    declared = []
    for tail in true_tails:
        value = float(tail)
        if not math.isfinite(value) or value < 0:
            raise ValueError("a residual must be finite and nonnegative")
        declared.append(0.0 if value == 0.0 else math.nextafter(value, math.inf))
    for index in range(len(declared) - 2, -1, -1):
        declared[index] = max(declared[index], declared[index + 1])
    return tuple(declared)


@dataclass(frozen=True)
class DecodedPrefix:
    """What a receiver executes from a message: the chunk of all L steps, rows past the message set to zero."""

    chunk: np.ndarray
    quantized_coefficients: np.ndarray
    rows: tuple[int, ...]  # the frequencies received, in message order
    scale: float
    binding: str
    residual_upper: float  # declared upper bound on the norm of the rows left out, Eq. (3)


@dataclass(frozen=True)
class FrequencyRowCode:
    """The quantized cosine rows of one chunk, written as one packet per band of rows."""

    packets: tuple[bytes, ...]
    quantized_coefficients: np.ndarray
    scale: float
    band_ends: tuple[int, ...]
    frequency_order: tuple[int, ...]
    binding: str

    @property
    def horizon(self) -> int:
        return int(self.quantized_coefficients.shape[0])

    @property
    def action_dim(self) -> int:
        return int(self.quantized_coefficients.shape[1])

    def _bands(self, k: int) -> int:
        if k not in self.band_ends:
            raise ValueError(f"k must end a band of rows, one of {self.band_ends}")
        return self.band_ends.index(k) + 1

    def message(self, k: int) -> bytes:
        """The bytes that carry the first k rows; k = horizon gives the quantized full code."""

        return b"".join(self.packets[: self._bands(k)])

    def bits(self, k: int) -> int:
        """Size of ``message(k)`` in bits, the price l(k) of Eq. (4)."""

        return 8 * len(self.message(k))

    def residual(self, k: int) -> float:
        """Norm of the rows left out by ``message(k)``, which equals the decoding error against the
        quantized full code, Eq. (3)."""

        visible = set(self.frequency_order[: self.band_ends[self._bands(k) - 1]])
        hidden = [index for index in range(self.horizon) if index not in visible]
        if not hidden:
            return 0.0
        return float(np.linalg.norm(self.quantized_coefficients[hidden].astype(np.float64) / self.scale))

    @property
    def quantized_full_chunk(self) -> np.ndarray:
        """The chunk that the quantized full code decodes to."""

        return temporal_idct(self.quantized_coefficients.astype(np.float64) / self.scale)


def encode(
    chunk: np.ndarray,
    *,
    binding: str,
    scale: float = 10.0,
    band_ends: Sequence[int] | None = None,
    frequency_order: Sequence[int] | None = None,
) -> FrequencyRowCode:
    """Round the cosine rows of a chunk at ``scale`` and write them in bands, low frequencies first.

    ``binding`` is a lowercase SHA-256 that the header carries and the decoder can check, so that a
    message cannot be executed as another chunk's. ``frequency_order`` permutes the rows as an
    ablation; each row carries its frequency index.
    """

    action = np.asarray(chunk, dtype=np.float64)
    coefficients = temporal_dct(action)
    checked_scale = _require_positive_finite(scale, name="scale")
    quantized_float = np.rint(coefficients * checked_scale)
    if np.max(np.abs(quantized_float), initial=0.0) > _MAX_SIGNED:
        raise ValueError("quantized coefficients exceed the signed message range")
    quantized = quantized_float.astype(np.int64)
    return encode_quantized(
        quantized,
        binding=binding,
        scale=checked_scale,
        band_ends=band_ends,
        frequency_order=frequency_order,
    )


def encode_quantized(
    quantized_coefficients: np.ndarray,
    *,
    binding: str,
    scale: float = 10.0,
    band_ends: Sequence[int] | None = None,
    frequency_order: Sequence[int] | None = None,
) -> FrequencyRowCode:
    """Write already rounded coefficients round(s Z) in bands, as ``encode`` does."""

    raw = np.asarray(quantized_coefficients)
    if raw.ndim != 2 or not raw.shape[0] or not raw.shape[1]:
        raise ValueError("quantized_coefficients must have shape [horizon, action_dim]")
    if raw.shape[0] > 65535 or raw.shape[1] > 65535:
        raise ValueError("quantized coefficient dimensions exceed the message format")
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("quantized_coefficients must contain integers")
    if np.max(np.abs(raw.astype(np.float64)), initial=0.0) > _MAX_SIGNED:
        raise ValueError("quantized coefficients exceed the signed message range")
    quantized = raw.astype(np.int64, copy=True)
    checked_scale = _require_positive_finite(scale, name="scale")
    horizon, action_dim = quantized.shape
    ends, order = _validate_layout(horizon, band_ends, frequency_order)
    header = _HEADER.pack(MAGIC, VERSION, len(ends), horizon, action_dim, checked_scale, _binding_bytes(binding))
    true_tails = []
    for end in ends:
        visible = set(order[:end])
        hidden = [index for index in range(horizon) if index not in visible]
        true_tails.append(
            float(np.linalg.norm(quantized[hidden].astype(np.float64) / checked_scale))
            if hidden
            else 0.0
        )
    declared_tails = _nonincreasing_upper_certificates(true_tails)
    packets: list[bytes] = []
    start = 0
    for layer, (end, declared_tail) in enumerate(zip(ends, declared_tails, strict=True)):
        segment = bytearray(_SEGMENT.pack(layer, end - start, declared_tail))
        for frequency in order[start:end]:
            segment.extend(_FREQUENCY.pack(frequency))
            for coefficient in quantized[frequency]:
                segment.extend(_signed_varint(int(coefficient)))
        packets.append((header if layer == 0 else b"") + bytes(segment))
        start = end
    quantized.setflags(write=False)
    return FrequencyRowCode(tuple(packets), quantized, checked_scale, ends, order, binding)


def decode(message: bytes, *, binding: str | None = None) -> DecodedPrefix:
    """Rebuild the chunk of all L steps from the rows a message carries; a truncated or reordered
    message, or one bound to another chunk, raises ValueError."""

    if not isinstance(message, bytes) or len(message) < _HEADER.size + _SEGMENT.size:
        raise ValueError("message is too short")
    magic, version, total_bands, horizon, action_dim, scale, observed = _HEADER.unpack_from(message)
    if magic != MAGIC or version != VERSION:
        raise ValueError("message header differs")
    _require_positive_finite(scale, name="encoded scale")
    if not total_bands or not horizon or not action_dim:
        raise ValueError("message declares an empty layout")
    observed_binding = observed.hex()
    if binding is not None and observed_binding != _binding_bytes(binding).hex():
        raise ValueError("the message is bound to another chunk")
    quantized = np.zeros((horizon, action_dim), dtype=np.int64)
    received: list[int] = []
    offset = _HEADER.size
    bands = 0
    residual_upper = math.inf
    while offset < len(message):
        if bands >= total_bands or offset + _SEGMENT.size > len(message):
            raise ValueError("truncated or excessive band")
        observed_band, row_count, declared_tail = _SEGMENT.unpack_from(message, offset)
        offset += _SEGMENT.size
        if observed_band != bands or row_count == 0:
            raise ValueError("bands must be complete and ordered")
        if not math.isfinite(declared_tail) or declared_tail < 0 or declared_tail > residual_upper:
            raise ValueError("the declared residual must be finite, nonnegative and nonincreasing")
        residual_upper = declared_tail
        for _ in range(row_count):
            if offset + _FREQUENCY.size > len(message):
                raise ValueError("truncated frequency index")
            (frequency,) = _FREQUENCY.unpack_from(message, offset)
            offset += _FREQUENCY.size
            if frequency >= horizon or frequency in received:
                raise ValueError("a frequency is invalid or repeated")
            received.append(frequency)
            for dimension in range(action_dim):
                coefficient, offset = _read_signed_varint(message, offset)
                quantized[frequency, dimension] = coefficient
        bands += 1
    if not bands:
        raise ValueError("message contains no band")
    if bands == total_bands and len(received) != horizon:
        raise ValueError("full message omits frequencies")
    if bands == total_bands and residual_upper != 0.0:
        raise ValueError("full message declares a nonzero residual")
    quantized.setflags(write=False)
    action = temporal_idct(quantized.astype(np.float64) / scale)
    action.setflags(write=False)
    return DecodedPrefix(action, quantized, tuple(received), scale, observed_binding, residual_upper)


def encode_discrete_gripper(code: FrequencyRowCode) -> bytes:
    """Two cosine rows of the six arm axes followed by the gripper sign of each of the eight steps
    in two bits (Appendix C.5)."""

    if code.quantized_coefficients.shape != (8, 7):
        raise ValueError("Discrete gripper messages require eight steps and seven action axes")
    continuous = encode_quantized(
        code.quantized_coefficients[:, :6],
        binding=code.binding,
        scale=code.scale,
    )
    gripper = code.quantized_full_chunk[:, 6]
    symbols = (np.sign(2 * gripper - 1) + 1).astype(int)
    packed = sum(int(symbol) << (2 * step) for step, symbol in enumerate(symbols))
    return continuous.message(2) + packed.to_bytes(2, "big")


def decode_discrete_gripper(message: bytes, *, binding: str) -> tuple[np.ndarray, float]:
    """The executed chunk and the declared residual of the arm axes of an ``encode_discrete_gripper`` message."""

    if len(message) < 3:
        raise ValueError("Incomplete discrete gripper message")
    decoded = decode(message[:-2], binding=binding)
    if decoded.chunk.shape != (8, 6) or decoded.rows != (0, 1):
        raise ValueError("Discrete gripper messages require two continuous frequency rows")
    packed = int.from_bytes(message[-2:], "big")
    symbols = np.array([(packed >> (2 * step)) & 3 for step in range(8)])
    if np.any(symbols == 3):
        raise ValueError("Reserved discrete gripper symbol")
    return np.column_stack((decoded.chunk, symbols / 2)), decoded.residual_upper


@dataclass(frozen=True)
class Transmission:
    """One call of frequency-prefix execution, as the closed-loop runners record it."""

    code: FrequencyRowCode
    message: bytes
    chunk: np.ndarray  # the chunk the robot executes
    residual_upper: float
    encode_seconds: float
    decode_seconds: float


def transmit(
    chunk: np.ndarray,
    k: int,
    *,
    binding: str,
    scale: float = 10.0,
    discrete_gripper: bool = False,
) -> Transmission:
    """Encode a chunk, send its first k rows and decode them as the robot does, timing each side.

    With ``discrete_gripper`` the message carries two rows of the arm axes and the gripper sign of
    every step (``encode_discrete_gripper``).
    """

    started = time.perf_counter()
    code = encode(chunk, binding=binding, scale=scale)
    if discrete_gripper:
        if k != 2:
            raise ValueError("Discrete gripper mode requires two continuous frequency rows")
        message = encode_discrete_gripper(code)
    else:
        message = code.message(k)
    encode_seconds = time.perf_counter() - started
    started = time.perf_counter()
    if discrete_gripper:
        executed, residual_upper = decode_discrete_gripper(message, binding=binding)
    else:
        decoded = decode(message, binding=binding)
        executed, residual_upper = decoded.chunk, decoded.residual_upper
    decode_seconds = time.perf_counter() - started
    return Transmission(code, message, executed, residual_upper, encode_seconds, decode_seconds)
