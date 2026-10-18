/**
 * Language-agnostic JavaScript / Node.js SDK consumer for FBM (`fbm serve --mode stdio`).
 *
 * Demonstrates how non-Python quantum SDKs (TypeScript, Rust, Go, Julia) can emit
 * `.bhr.json` Linear Quantum SSA IR or `.fyn` source and drive the Bohr optimizer,
 * Maxwell hardware compiler, and simulator over JSON-RPC 2.0 stdio pipes.
 */

import { spawn } from "node:child_process";
import readline from "node:readline";
import { pathToFileURL } from "node:url";

export class FbmRpcClient {
  constructor(pythonCmd = "python") {
    this.proc = spawn(pythonCmd, ["-m", "fbm.cli", "serve", "--mode", "stdio"], {
      stdio: ["pipe", "pipe", "inherit"],
    });
    this.rl = readline.createInterface({ input: this.proc.stdout });
    this.nextId = 1;
    this.pending = new Map();

    this.rl.on("line", (line) => {
      if (!line.trim()) return;
      const msg = JSON.parse(line);
      const entry = this.pending.get(msg.id);
      if (entry) {
        this.pending.delete(msg.id);
        if (msg.error) {
          entry.reject(new Error(msg.error.message));
        } else {
          entry.resolve(msg.result);
        }
      }
    });
  }

  request(method, params = {}) {
    const id = this.nextId++;
    const payload = JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n";
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.proc.stdin.write(payload);
    });
  }

  close() {
    this.proc.stdin.end();
    this.proc.kill();
  }
}

async function runDemo() {
  const client = new FbmRpcClient();
  try {
    const chipsResp = await client.request("fbm.chips");
    console.log(`Registered QPU chips: ${chipsResp.count}`);

    // Emit Bohr Linear Quantum SSA IR (.bhr.json) directly from JS
    const bhrJson = {
      schema_version: "1.0",
      format: "bohr_ssa_ir",
      module_name: "js_ghz_3q",
      num_qubits: 3,
      num_clbits: 3,
      initial_tokens: { "0": "%q0_0", "1": "%q1_0", "2": "%q2_0" },
      final_tokens: { "0": "%q0_3", "1": "%q1_3", "2": "%q2_2" },
      ops: [
        {
          op: "h",
          qubits: [0],
          in_tokens: ["%q0_0"],
          out_tokens: ["%q0_1"],
          params: [],
          clbits: [],
          condition: null,
          metadata: {},
        },
        {
          op: "cx",
          qubits: [0, 1],
          in_tokens: ["%q0_1", "%q1_0"],
          out_tokens: ["%q0_2", "%q1_1"],
          params: [],
          clbits: [],
          condition: null,
          metadata: {},
        },
        {
          op: "cx",
          qubits: [1, 2],
          in_tokens: ["%q1_1", "%q2_0"],
          out_tokens: ["%q1_2", "%q2_1"],
          params: [],
          clbits: [],
          condition: null,
          metadata: {},
        },
        {
          op: "measure",
          qubits: [0],
          in_tokens: ["%q0_2"],
          out_tokens: ["%q0_3"],
          params: [],
          clbits: [0],
          condition: null,
          metadata: {},
        },
        {
          op: "measure",
          qubits: [1],
          in_tokens: ["%q1_2"],
          out_tokens: ["%q1_3"],
          params: [],
          clbits: [1],
          condition: null,
          metadata: {},
        },
        {
          op: "measure",
          qubits: [2],
          in_tokens: ["%q2_1"],
          out_tokens: ["%q2_2"],
          params: [],
          clbits: [2],
          condition: null,
          metadata: {},
        },
      ],
      post_select: {},
      metadata: {},
    };

    const bhrComp = await client.request("maxwell.compile", {
      bhr_json: bhrJson,
      chip: "quantinuum_h2_1",
      opt_level: 3,
      simulate: true,
      shots: 1000,
    });
    console.log("Compiled 3Q GHZ from .bhr.json to quantinuum_h2_1:", bhrComp.histogram.counts);

    const fynSource = `
      module js_demo {
        qreg q[2];
        creg c[2];
        h q[0];
        cx q[0], q[1];
        measure q[0..1] -> c[0..1];
      }
    `;

    const compileResp = await client.request("maxwell.compile", {
      source: fynSource,
      chip: "ibm_fez",
      opt_level: 3,
    });
    console.log("Compiled dialect:", compileResp.dialect);
    console.log("Artifact SHA-256:", compileResp.manifest.artifact_sha256);

    const simResp = await client.request("maxwell.simulate", {
      source: fynSource,
      chip: "ibm_fez",
      shots: 1000,
    });
    console.log("Canonical big-endian histogram:", simResp.histogram.counts);
  } finally {
    client.close();
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  runDemo().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
