# Benchmark Circuits & Cross-Modality Metrics

The `examples/` directory provides seven canonical `.fyn` quantum benchmark circuits exercising state preparation, reversible Bennett uncomputation, multi-controlled synthesis, Quantum Fourier Transform inversion, Trotterized Ising evolution, and teleported Grover search.

## 1. Canonical Benchmark Suite (`examples/*.fyn`)

| Benchmark File | Qubits | Key Language & Compiler Features | Ideal Analytical Distribution (Big-Endian) |
| :--- | :---: | :--- | :--- |
| `examples/bell_2q.fyn` | 2Q | `h` + `cx`, 1Q Euler + 1-entangler KAK | $P(\texttt{"00"}) = 0.500,\; P(\texttt{"11"}) = 0.500$ |
| `examples/ghz_8q.fyn` | 8Q | `for` loop unrolling, tree/chain routing across sparse vs all-to-all topologies | $P(\texttt{"00000000"}) = 0.500,\; P(\texttt{"11111111"}) = 0.500$ |
| `examples/grover_3q_101.fyn` | 3Q | 2-iteration Grover search for $\|101\rangle$, `compute`/`action` Bennett uncomputation, `ctrl(2) z` | $P(\texttt{"101"}) = \frac{121}{128} \approx 0.9453125$, $P(x \neq \texttt{"101"}) = \frac{1}{128}$ |
| `examples/bv_5q_s1011.fyn` | 5Q | Bernstein–Vazirani hidden bitstring $s = \texttt{"1011"}$, star routing, Hadamard cancellation | $P(\texttt{"1011"}) = 1.0000$ |
| `examples/qft_4q_roundtrip.fyn` | 4Q | Custom `gate qft4` declaration + `inverse qft4` adjoint synthesis on $\|0101\rangle$ | $P(\texttt{"0101"}) = 1.0000$ |
| `examples/tfim_4q_trotter.fyn` | 4Q | 1D Transverse-Field Ising Trotter steps with fractional `rzz(0.8)` and `rx(0.6)` | Exact unitary statevector equivalence ($\ge 1 - 10^{-9}$) across all native bases |
| `examples/complex_teleported_grover_6q.fyn` | 6Q | Entangled Bell pair + 2-iteration Grover search on `q[2..4]` + workspace ancilla `q[5]` uncomputation | Marginalized $P(c_{2..4} = \texttt{"101"}) = \frac{121}{128} \approx 0.9453$, ancilla $P(c_5 = \texttt{"0"}) = 1.0000$ |

## 2. Running the Benchmark Suite

You can compile, verify unitary equivalence, and simulate all seven benchmarks across all eight hardware modalities using `pytest`:

```bash
pytest tests/test_benchmarks_e2e.py -v
```
