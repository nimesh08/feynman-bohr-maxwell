# 60-QPU Hardware Matrix (8 Modalities, 19 Vendors)

Maxwell includes **60 verified `schema_version: 2` QPU hardware profiles** in `src/maxwell/registry/chips/` spanning all 8 quantum computing modalities and 19 hardware vendors, plus automatic resolution for `*sc` (syntax-checker), `*e` (emulator), and family aliases (`ibm_heron_r2`, `ibm_heron_r3`).

## 1. Superconducting Qubits (IBM, Google, Rigetti, IQM, OQC, Fujitsu)

| Chip ID | Vendor | Qubits | Topology | Native 1Q Basis | Native 2Q Entangler | Virtual-$Z$ | Default Dialect |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `ibm_fez`, `ibm_marrakesh`, `ibm_torino` | IBM Quantum | 156 / 133 | `heavy_hex` | `zsx` (`rz, sx, x`) | `cz`, fractional `rzz` | `explicit` | `qasm3-ibm` |
| `ibm_kingston`, `ibm_pittsburgh`, `ibm_boston` | IBM Quantum | 156 | `heavy_hex` (Heron r3) | `zsx` | `cz`, `rzz` | `explicit` | `qasm3-ibm` |
| `ibm_miami` | IBM Quantum | 120 | `square_grid` (Nighthawk) | `zsx` | `cz`, `rzz` | `explicit` | `qasm3-ibm` |
| `ibm_brisbane`, `ibm_kyiv`, `ibm_sherbrooke`, `ibm_rensselaer`, `ibm_strasbourg`, `ibm_brussels`, `ibm_kawasaki`, `ibm_quebec`, `ibm_yonsei` | IBM Quantum | 127 | `heavy_hex` (Eagle r3) | `zsx` | `ecr` (directed) | `explicit` | `qasm3-ibm` |
| `google_willow_105` | Google Quantum AI | 105 | `grid` | `phased_xz` | `syc`, `cz`, `sqrt_iswap` | `absorbed` | `cirq-json` |
| `google_sycamore_53`, `google_sycamore_70`, `google_weber_53`, `google_rainbow_23` | Google Quantum AI | 23–70 | `grid` | `phased_xz` | `syc`, `sqrt_iswap` | `absorbed` | `cirq-json` |
| `rigetti_ankaa_3`, `rigetti_ankaa_2`, `rigetti_cepheus_1_36q`, `rigetti_novera_9q` | Rigetti | 9–84 | `grid` | `rx_pi2_rz` | `iswap`, `cz` | `explicit` | `quil` / `qasm3-braket` |
| `iqm_emerald`, `iqm_garnet`, `iqm_sirius`, `iqm_deneb`, `iqm_spark` | IQM | 5–54 | `crystal` / `star` | `prx` | `cz` | `absorbed` | `qasm3-braket` / `iqm-json` |
| `oqc_toshiko`, `oqc_lucy` | OQC | 8–32 | `kagome` / `ring` | `zsx` | `ecr` (directed) | `explicit` | `qasm3-braket` |
| `fujitsu_riken_64q`, `fujitsu_256q` | Fujitsu / RIKEN | 64–256 | `grid` | `zsx` | `cz` | `explicit` | `qasm3` |

## 2. Trapped-Ion Qubits (IonQ, Quantinuum, AQT)

| Chip ID | Vendor | Qubits | Topology | Native 1Q Basis | Native 2Q Entangler | Virtual-$Z$ | Default Dialect |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| `ionq_forte_1`, `ionq_forte_enterprise_1`, `ionq_aria_1`, `ionq_aria_2`, `ionq_harmony`, `ionq_tempo` | IonQ | 11–64 | `all_to_all` | `gpi` (`gpi, gpi2`) | `zz` / `ms` | `absorbed` | `qasm3-braket` / `ionq-json` |
| `quantinuum_h2_1`, `quantinuum_h2_2`, `quantinuum_h1_1`, `quantinuum_helios_1` | Quantinuum | 20–98 | `all_to_all` | `u1q_rz` | `zz`, `rzz` | `explicit` | `qasm2-hqs` / `qir-adaptive` |
| `aqt_ibex_q1`, `aqt_pine_24q`, `aqt_marmot` | AQT | 12–24 | `all_to_all` | `prx` (`r, rz`) | `ms` (`rxx`) | `explicit` | `aqt-json` |

## 3. Neutral-Atom, Photonic, Silicon-Spin, Cat-Qubit, Topological & Annealing Targets

| Chip ID | Vendor | Modality | Qubits | Native Basis / Paradigm | Default Dialect |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `quera_aquila` | QuEra | Neutral Atom (Analog Rydberg) | 256 | Global/local Rydberg $\Omega(t), \Delta(t), \phi(t)$ | `ahs-json` |
| `pasqal_fresnel_100q`, `pasqal_orion_alpha` | Pasqal | Neutral Atom (Array) | 100 | `prx` + `cz` / Rydberg Pulser | `pasqal-pulser` |
| `atom_computing_phoenix_100q`, `atom_computing_1180q` | Atom Computing | Neutral Atom (Nuclear Spin) | 100–1180 | `prx` + `cz` (`W7: full`) | `qir-adaptive` |
| `xanadu_borealis`, `xanadu_x8` | Xanadu | Photonic (Continuous-Variable) | 8–216 | Squeezing, Interferometer, PNR | `blackbird` |
| `quandela_ascella`, `quandela_belenos` | Quandela | Photonic (Dual-Rail Discrete) | 6–12 | Linear optical / post-selected `cz` | `perceval` / `qasm2` |
| `intel_tunnel_falls_12q`, `diraq_silicon_spin_4q` | Intel / Diraq | Silicon Spin (Quantum Dot) | 4–12 | `rx_pi2_rz` + `sqrt_swap` / `cz` | `qasm3` |
| `alice_bob_boson_4`, `alice_bob_graphene` | Alice & Bob | Cat Qubit (Bosonic) | 1–16 | Biased-noise `x, z, cx` | `qasm2` |
| `microsoft_majorana_1` | Microsoft | Topological (Tetron) | 8 | Discrete Clifford+T braiding (`W8`) | `qir-adaptive` |
| `dwave_advantage_4_1`, `dwave_advantage2_prototype` | D-Wave | Quantum Annealer | 1200–5627 | Pegasus / Zephyr Ising BQM | `bqm-json` |
