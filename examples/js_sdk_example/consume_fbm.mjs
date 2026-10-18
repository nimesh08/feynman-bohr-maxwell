/**
 * Zero-dependency Node.js client demonstrating language-agnostic consumption
 * of the Feynman-Bohr-Maxwell (FBM) compiler pipeline via JSON-RPC / REST (`fbm serve`)
 * or direct CLI JSON IR pipes (`--json`).
 */

const FBM_ENDPOINT = process.env.FBM_ENDPOINT || "http://127.0.0.1:8080";

const GROVER_SOURCE = `
module grover_3q_101 {
    qreg q[3];
    creg c[3];
    h q[0..3];
    for iter in 0..2 {
        compute { x q[1]; } action { ctrl(2) z q[0], q[1], q[2]; }
        compute { h q[0..3]; x q[0..3]; } action { ctrl(2) z q[0], q[1], q[2]; }
    }
    measure q -> c;
}
`;

export async function compileViaRest(source, chip = "ibm_fez", optLevel = 3, dialect = "qasm3-ibm") {
  const response = await fetch(`${FBM_ENDPOINT}/v1/compile`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      source,
      chip,
      opt_level: optLevel,
      dialect,
      shots: 1000,
    }),
  });
  if (!response.ok) {
    throw new Error(`FBM compile failed with HTTP ${response.status}`);
  }
  return await response.json();
}

export async function simulateViaJsonRpc(source, chip = "ionq_forte_1", shots = 1000) {
  const response = await fetch(`${FBM_ENDPOINT}/jsonrpc`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      jsonrpc: "2.0",
      id: 1,
      method: "fbm.simulate",
      params: { source, chip, opt_level: 3, shots, mode: "local" },
    }),
  });
  if (!response.ok) {
    throw new Error(`FBM JSON-RPC failed with HTTP ${response.status}`);
  }
  const payload = await response.json();
  if (payload.error) {
    throw new Error(`JSON-RPC error: ${payload.error.message}`);
  }
  return payload.result;
}

if (import.meta.url === `file://${process.argv[1]?.replace(/\\/g, "/")}`) {
  console.log("Querying FBM compiler server at", FBM_ENDPOINT);
  compileViaRest(GROVER_SOURCE)
    .then((res) => {
      console.log("Compiled chip:", res.manifest.chip);
      console.log("Estimated fidelity:", res.manifest.estimated_fidelity);
      console.log("Artifact SHA-256:", res.manifest.artifact_sha256);
    })
    .catch((err) => {
      console.error("Ensure `fbm serve --port 8080` is running:", err.message);
      process.exitCode = 1;
    });
}
