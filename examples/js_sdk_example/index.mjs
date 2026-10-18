/**
 * Feynman-Bohr-Maxwell (fbm) JSON-RPC 2.0 Client Example for Node.js 18+
 *
 * Usage:
 *   1. Start the compiler server: `fbm serve --port 8080`
 *   2. Run this script: `node examples/js_sdk_example/index.mjs`
 */

const FBM_RPC_URL = process.env.FBM_RPC_URL ?? "http://127.0.0.1:8080/rpc";

async function callRpc(method, params) {
  const response = await fetch(FBM_RPC_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      jsonrpc: "2.0",
      id: Date.now(),
      method,
      params,
    }),
  });
  const payload = await response.json();
  if (payload.error) {
    throw new Error(`RPC Error (${payload.error.code}): ${payload.error.message}`);
  }
  return payload.result;
}

async function main() {
  const source = `
    module bell_2q {
      qreg q[2];
      creg c[2];
      h q[0];
      cx q[0], q[1];
      measure q[0..2] -> c[0..2];
    }
  `;

  console.log("1. Querying registered QPU targets via maxwell.list_chips...");
  const chips = await callRpc("maxwell.list_chips", {});
  console.log(`   Loaded ${chips.length} hardware profiles.`);

  console.log("2. Compiling Feynman source to IBM Heron r2 (ibm_fez) at -O3...");
  const compiled = await callRpc("fbm.compile", {
    source,
    chip: "ibm_fez",
    opt_level: 3,
    emit: "qasm3-ibm",
  });
  console.log("   Artifact SHA-256:", compiled.manifest.artifact_sha256);
  console.log("   Estimated Fidelity:", compiled.manifest.estimated_fidelity);

  console.log("3. Simulating compiled program via maxwell.simulate...");
  const sim = await callRpc("maxwell.simulate", {
    source,
    chip: "ibm_fez",
    shots: 1024,
    seed: 42,
  });
  console.log("   Big-Endian Counts:", sim.counts);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
