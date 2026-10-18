"""Big-endian bitstring histogram canonicalizer and post-selection engine."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import ItemsView, Iterator, KeysView, Mapping, ValuesView
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, eq=False)
class ExecutionResult:
    """Canonicalized quantum execution result with big-endian bitstrings."""

    chip: str = "ibm_fez"
    mode: str = "local"
    shots: int = 1000
    surviving_shots: int = 1000
    counts: dict[str, int] = field(default_factory=dict)
    probabilities: dict[str, float] = field(default_factory=dict)
    cost_usd: float = 0.0
    job_id: str = "local-sim-0001"
    estimated_fidelity: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def histogram(self) -> ExecutionResult:
        return self

    @property
    def exact_probabilities(self) -> dict[str, float]:
        return dict(self.probabilities)

    @property
    def fidelity_estimate(self) -> float:
        return self.estimated_fidelity

    def __eq__(self, other: object) -> bool:
        if isinstance(other, dict):
            return self.counts == other
        if isinstance(other, ExecutionResult):
            return (
                self.chip == other.chip
                and self.mode == other.mode
                and self.shots == other.shots
                and self.surviving_shots == other.surviving_shots
                and self.counts == other.counts
                and self.probabilities == other.probabilities
            )
        return False

    def __getitem__(self, key: str) -> int:
        return self.counts[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.counts)

    def __len__(self) -> int:
        return len(self.counts)

    def keys(self) -> KeysView[str]:
        return self.counts.keys()

    def values(self) -> ValuesView[int]:
        return self.counts.values()

    def items(self) -> ItemsView[str, int]:
        return self.counts.items()

    def to_dict(self) -> dict[str, Any]:
        return {
            "chip": self.chip,
            "mode": self.mode,
            "shots": self.shots,
            "surviving_shots": self.surviving_shots,
            "counts": dict(self.counts),
            "probabilities": dict(self.probabilities),
            "cost_usd": self.cost_usd,
            "job_id": self.job_id,
            "estimated_fidelity": self.estimated_fidelity,
        }

    def marginalize(self, bit_positions: list[int] | tuple[int, ...]) -> dict[str, float]:
        """Marginalize probabilities onto a subset of 0-based bit positions (big-endian)."""
        marg: dict[str, float] = defaultdict(float)
        for bitstr, prob in self.probabilities.items():
            sub = "".join(bitstr[pos] for pos in bit_positions if 0 <= pos < len(bitstr))
            marg[sub] += prob
        total = sum(marg.values())
        if total > 0:
            return {
                k: round(v / total, 10) for k, v in sorted(marg.items(), key=lambda kv: -kv[1])
            }
        return dict(marg)


CanonicalHistogram = ExecutionResult
SimulationResult = ExecutionResult


def canonicalize_histogram(
    raw_dist: Mapping[str, int | float],
    manifest: dict[str, Any] | None = None,
    shots: int = 1000,
    little_endian_input: bool = False,
    chip: str = "",
    mode: str = "local",
    cost_usd: float = 0.0,
    job_id: str = "local-sim-0001",
    estimated_fidelity: float | None = None,
) -> ExecutionResult:
    """Filter post-selection bits and normalize into big-endian `c[0]c[1]...c[B-1]` probabilities."""
    man = manifest or {}
    eff_fid = (
        estimated_fidelity
        if estimated_fidelity is not None
        else float((man.get("metrics") or {}).get("estimated_fidelity", 1.0))
    )
    raw_ps = man.get("post_select") or {}
    if isinstance(raw_ps, list):
        post_select: dict[int, int] = {int(k): int(v) for k, v in raw_ps}
    else:
        post_select = {int(k): int(v) for k, v in raw_ps.items()}

    filtered_weights: dict[str, float] = defaultdict(float)
    for raw_bits, weight in raw_dist.items():
        clean_bits = str(raw_bits).replace(" ", "")
        if little_endian_input:
            clean_bits = clean_bits[::-1]

        keep = True
        for b_idx, target_val in post_select.items():
            if 0 <= b_idx < len(clean_bits):
                if int(clean_bits[b_idx]) != target_val:
                    keep = False
                    break
        if keep and float(weight) > 0.0:
            filtered_weights[clean_bits] += float(weight)

    total_weight = sum(filtered_weights.values())
    if total_weight <= 0.0:
        return ExecutionResult(
            chip=chip or str(man.get("chip", "")),
            mode=mode,
            shots=shots,
            surviving_shots=0,
            counts={},
            probabilities={},
            cost_usd=cost_usd,
            job_id=job_id,
            estimated_fidelity=eff_fid,
        )

    probs: dict[str, float] = {}
    counts: dict[str, int] = {}
    is_prob_input = total_weight <= 1.000001 and all(
        isinstance(v, float) for v in raw_dist.values()
    )

    surviving_shots = shots if is_prob_input else int(round(total_weight))
    for bitstr, w in sorted(filtered_weights.items(), key=lambda kv: (-kv[1], kv[0])):
        p = w / total_weight
        probs[bitstr] = round(p, 10)
        counts[bitstr] = int(round(p * surviving_shots))

    return ExecutionResult(
        chip=chip or str(man.get("chip", "")),
        mode=mode,
        shots=shots,
        surviving_shots=surviving_shots,
        counts=counts,
        probabilities=probs,
        cost_usd=cost_usd,
        job_id=job_id,
        estimated_fidelity=eff_fid,
    )


def canonicalize_counts(
    counts: Mapping[Any, int | float],
    num_bits: int | None = None,
    source_endianness: str = "big",
    target_shots: int | None = None,
    manifest: dict[str, Any] | None = None,
    *,
    source_endian: str | None = None,
) -> ExecutionResult:
    """Canonicalize raw shot counts into big-endian bitstrings."""
    eff_endian = source_endian if source_endian is not None else source_endianness
    little = eff_endian.lower().startswith("little")
    adjusted: dict[str, int | float] = {}
    for k, v in counts.items():
        if isinstance(k, int):
            b = bin(k)[2:]
        else:
            s = str(k).replace(" ", "")
            if s.lower().startswith("0x"):
                b = bin(int(s, 16))[2:]
            else:
                b = s
        if num_bits is not None and len(b) < num_bits:
            b = b.zfill(num_bits)
        adjusted[b] = adjusted.get(b, 0) + v
    shots = target_shots if target_shots is not None else max(1, int(round(sum(counts.values()))))
    return canonicalize_histogram(
        adjusted,
        manifest=manifest,
        shots=shots,
        little_endian_input=little,
    )


def canonicalize_probabilities(
    probabilities: dict[str, float],
    num_bits: int | None = None,
    shots: int = 1000,
    source_endianness: str = "big",
    manifest: dict[str, Any] | None = None,
    *,
    source_endian: str | None = None,
) -> ExecutionResult:
    """Canonicalize probability map into big-endian ExecutionResult."""
    eff_endian = source_endian if source_endian is not None else source_endianness
    little = eff_endian.lower().startswith("little")
    adjusted: dict[str, float] = {}
    for k, v in probabilities.items():
        b = str(k).replace(" ", "")
        if num_bits is not None and len(b) < num_bits:
            b = b.zfill(num_bits)
        adjusted[b] = float(v)
    return canonicalize_histogram(
        adjusted,
        manifest=manifest,
        shots=shots,
        little_endian_input=little,
    )
