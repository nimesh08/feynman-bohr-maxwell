# Feynman (`.fyn`) Language Specification

**Feynman** is a high-level, statically checked quantum programming language designed around physical state vectors, unitary operators, reversible Bennett uncomputation, and hybrid gate/analog Hamiltonian blocks.

## 1. Grammar Summary (`grammar.lark`)

Every `.fyn` program declares a top-level `module` containing register declarations, state/operator definitions, custom gates, and quantum statements:

```feynman
module example_circuit {
    qreg q[4];
    creg c[4];

    ket plus_state[2] = [1 / sqrt(2), 1 / sqrt(2)];
    operator hadamard_op[2] = [
        [1 / sqrt(2),  1 / sqrt(2)],
        [1 / sqrt(2), -1 / sqrt(2)]
    ];

    prepare q[0] = plus_state;
    hadamard_op q[1];

    compute {
        cx q[0], q[2];
    } action {
        cz q[2], q[3];
    }

    measure q[0..3] -> c[0..3];
}
```

## 2. Static Semantic & Unitarity Verifier (`F1–F6`)

Before lowering to Bohr IR, `feynman.checker.check_feynman` enforces six static verification rules with exact source-line and column diagnostics:

| Rule | Invariant Checked | Error Condition |
| :--- | :--- | :--- |
| **`F1`** | **Unitarity of `operator` literals** | Rejects any matrix $U$ where $\lVert U^\dagger U - I \rVert_F \ge 10^{-10}$ or non-square/non-$2^n$ dimensions. |
| **`F2`** | **Valid `ket` state-vector dimension & norm** | Rejects ket vectors whose length is not $2^n$ ($n \ge 1$) or whose norm satisfies $\lvert \lVert\psi\rVert_2 - 1 \rvert \ge 10^{-9}$. |
| **`F3`** | **Register declaration & bounds check** | Rejects undeclared quantum/classical registers or static index/slice out-of-bounds accesses. |
| **`F4`** | **No-cloning / disjoint wire operands** | Rejects any multi-qubit gate or `prepare` statement whose resolved target wires overlap (e.g., `cx q[0], q[0];`). |
| **`F5`** | **Pure unitary `compute` & modifier bodies** | Rejects `measure` or `reset` statements inside `compute { ... }` blocks or `inverse`/`ctrl`/`pow` modified blocks. |
| **`F6`** | **Gate & operator arity match** | Rejects gate calls whose parameter count or target qubit count after accounting for `ctrl(k)` modifiers mismatches the declaration. |

## 3. Modifiers & Automatic Bennett Uncomputation

- **`compute { C } action { A }`**: Lowers to $C \cdot A \cdot C^\dagger$, automatically synthesizing the exact reverse-order adjoint $C^\dagger$ so ancilla qubits are uncomputed back to $|0\rangle$.
- **`inverse`**: Reverses statement order and maps every unitary operation to its exact Hermitian adjoint.
- **`ctrl(k)`**: Synthesizes $k$-controlled unitaries via Cartan $\mathbf{SU}(4)$ decomposition ($k=1$), Toffoli decomposition ($k=2$), or recursive Sleator–Weinfurter synthesis ($k \ge 3$).
- **`pow(p)`**: Scales rotation angles $\theta \mapsto p\theta$, repeats integer powers, or computes exact fractional matrix powers $U^p$ via eigendecomposition.
- **`ising_minimize` & `rydberg_evolve`**: Lowers problem Hamiltonians and neutral-atom global/local Rabi drives ($\Omega, \Delta, \phi$) into parameterized `rzz`/`rx`/`rz` Trotter layers while preserving exact analog metadata in `BohrProgram.metadata` for direct native emission to D-Wave BQM, QuEra AHS, and Pasqal Pulser targets.
