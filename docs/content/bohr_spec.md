# Bohr (`.bhr`) Linear Quantum SSA IR Specification

**Bohr** is the hardware-agnostic intermediate representation of the `fbm` stack. It models quantum circuits as a **Linear Quantum Static Single Assignment (SSA)** directed acyclic graph backed by `rustworkx.PyDAG`.

## 1. Linear Quantum SSA Graph Invariants

Because the quantum no-cloning theorem forbids duplicating an unknown quantum state and forbids discarding an entangled wire without measurement or reset, every quantum wire version $q_i^{(k)}$ in a `BohrProgram` satisfies:

- **Single Definition (`in_degree <= 1`)**: Each SSA token `%q{wire}_{ver}` is produced by at most one operation node.
- **Single Consumption (`out_degree <= 1`)**: Each SSA token `%q{wire}_{ver}` is consumed by at most one downstream operation node.

Calling `prog.verify_linearity()` validates the `rustworkx.PyDAG` topology and raises `BohrLinearityError` if any node violates SSA linearity.

## 2. Text (`.bhr`) and JSON Schema (`.bhr.json`) Representations

Bohr supports lossless round-trip serialization between textual `.bhr` SSA assembly and JSON Schema–validated `.bhr.json` (`schemas/bohr_ssa.schema.json`):

```text
module bell_2q (qubits=2, clbits=2, global_phase=0.0) {
  %q0_0 = alloc_qubit(0)
  %q1_0 = alloc_qubit(1)
  %q0_1 = h %q0_0
  %q0_2, %q1_1 = cx %q0_1, %q1_0
  %q0_3, c[0] = measure %q0_2
  %q1_2, c[1] = measure %q1_1
}
```

## 3. 16-Round Fixed-Point Optimizer (`-O0` to `-O3`)

`bohr.passes.optimize_bohr(prog, opt_level=3)` executes up to 16 rounds of eight algebraic and matrix rewrite passes, terminating early as soon as a fixed point (zero DAG mutations) is reached:

1. **Constant Propagation (`constant_prop`)**: Eliminates zero-angle rotations (`rz(0)`, `rx(0)`, `ry(0)`, `rzz(0)`) and normalizes angles into $(-\pi, \pi]$.
2. **Adjoint Cancellation (`cancel_inverses`)**: Cancels adjacent self-inverse and mutually inverse gate pairs (`H·H`, `X·X`, `CX·CX`, `CZ·CZ`, `S·Sdg`, `T·Tdg`, `SWAP·SWAP`).
3. **Coaxial Rotation Merging (`merge_rotations`)**: Combines consecutive rotations along the same Bloch or two-qubit Pauli axis ($R_\alpha(\theta_1) R_\alpha(\theta_2) \to R_\alpha(\theta_1 + \theta_2)$).
4. **Pauli & Diagonal Commutation Push (`commute_push`)**: Commutes $Z$-diagonal gates ($Z, S, T, R_z$) across `CX` controls and `CZ` operands, and $X$-diagonal gates ($X, R_x$) across `CX` targets to expose hidden cancellations.
5. **ZX Phase-Polynomial Synthesis (`phase_poly`)**: Extracts CNOT + $R_z(\theta)$ phase-polynomial regions, merges phase gadgets with identical $\mathbb{F}_2$ parity signatures $\bigoplus_i p_i x_i$, and resynthesizes minimal CNOT trees.
6. **Maximal 1Q $\mathbf{SU}(2)$ Run Fusion (`su2_fusion`)**: Multiplies contiguous 1Q gates on each wire into a single $2 \times 2$ unitary and extracts canonical $ZYZ$ (`rz`, `ry`, `rz` / `u3`) angles.
7. **Pre-Routing 2Q $\mathbf{SU}(4)$ KAK Consolidation (`su4_consolidate`)**: Fuses contiguous 2Q and 1Q operations on the same two-qubit pair $(q_a, q_b)$ into a $4 \times 4$ matrix and resynthesizes it using the minimal number ($0, 1, 2, \text{or } 3$) of `CX` gates via Cartan's KAK decomposition.
8. **Dead-Gate Elimination Before Measurement (`dead_gate_elim`)**: Strips pure $Z$-diagonal phase gates immediately preceding a terminal computational-basis `measure` operation.
