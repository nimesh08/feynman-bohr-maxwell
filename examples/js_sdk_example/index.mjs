#!/usr/bin/env node
/**
 * FBM Language-Agnostic JS/TS SDK Example
 *
 * Spawns `fbm serve --mode stdio` as a child process and communicates over
 * newline-delimited JSON-RPC 2.0 to:
 *   1. Query the 60-QPU hardware registry (`fbm.chips`)
 *   2. Construct a `.bhr.json` Linear Quantum SSA IR payload directly in JS and compile to `ibm_fez`
 *   3. Compile a Feynman `.fyn` program to IBM Heron (`ibm_fez`) OpenQASM 3.0
 *   4. Run the built-in statevector simulator on Quantinuum H2-1 (`quantinuum_h2_1`)
 */

import { spawn } from "node:child_process";
import readline from "node:readline";

class FBMClient {
  constructor(command = "python", args = ["-m", "fbm.cli", "serve", "--mode", "stdio"]) {
    this.proc = spawn(command, args, { stdio: ["pipe", "pipe", "inherit"] });
    this.rl = readline.createInterface({ input: this.proc.stdout });
    this.pending = new Map();
    this.nextId = 1;

    this.rl.on("line", (line) => {
      if (!line.trim()) return;
      const msg = JSON.parse(line);
      const handler = this.pending.get(msg.id);
      if (handler) {
        this.pending.delete(msg.id);
        if (msg.error) {
          handler.reject(new Error(msg.error.message));
        } else {
          handler.resolve(msg.result);
        }
      }
    });
  }

  call(method, params = {}) {
    const id = this.nextId++;
    const payload = JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n";
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.proc.stdin.write(payload, "utf8");
    });
  }

  close() {
    this.proc.stdin.end();
    this.proc.kill();
  }
}

async function main() {
  const client = new FBMClient();
  try {
    // 1. List available hardware profiles
    const registry = await client.call("fbm.chips");
    console.log(`[JS SDK] Loaded ${registry.count} QPU hardware profiles.`);

    // 2. Construct a .bhr.json Linear Quantum SSA IR circuit directly in JavaScript
    const bhrJsonPayload = {
      schema_version: "1.0",
      format: "bohr_ssa_ir",
      module_name: "js_bell_ssa",
      num_qubits: 2,
      num_clbits: 2,
      initial_tokens: { "0": "%q0_0", "1": "%q1_0" },
      final_tokens: { "0": "%q0_3", "1": "%q1_2" },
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
          in_tokens: ["%q1_1"],
          out_tokens: ["%q1_2"],
          params: [],
          clbits: [1],
          condition: null,
          metadata: {},
        },
      ],
      post_select: {},
      metadata: {},
    };

    const bhrCompiled = await client.call("fbm.compile_to_maxwell", {
      bhr_json: bhrJsonPayload,
      target_chip: "ibm_fez",
      opt_level: 3,
      shots: 1024,
      simulate: true,
    });
    console.log(
      `[JS SDK] Compiled .bhr.json SSA IR to ${bhrCompiled.target_chip} (${bhrCompiled.dialect}):`,
      bhrCompiled.histogram.counts
    );

    // 3. Compile a Feynman (.fyn) program to IBM Heron (ibm_fez)
    const bellSource = `
      module js_sdk_bell {
        qreg q[2];
        creg c[2];
        h q[0];
        cx q[0], q[1];
        measure q[0..1] -> c[0..1];
      }
    `;

    const compiled = await client.call("fbm.compile_to_maxwell", {
      source: bellSource,
      target_chip: "ibm_fez",
      opt_level: 3,
      shots: 1024,
      simulate: true,
    });

    console.log(`[JS SDK] Compiled .fyn to ${compiled.target_chip} (${compiled.dialect}):`);
    console.log(compiled.artifact_text.trim());
    console.log(`[JS SDK] Manifest SHA-256: ${compiled.manifest.artifact_sha256}`);
    console.log(`[JS SDK] Big-endian counts:`, compiled.histogram.counts);

    // 4. Simulate on Quantinuum H2-1
    const simResult = await client.call("fbm.simulate", {
      source: bellSource,
      target_chip: "quantinuum_h2_1",
      shots: 1000,
    });
    console.log(`[JS SDK] Quantinuum H2-1 exact probabilities:`, simResult.exact_probabilities);
  } finally {
    client.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
