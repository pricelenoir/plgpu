// Replays the token loop that export.cpp recorded, on WebGPU.

const UNIFORM_STRIDE = 256; // WebGPU's default minUniformBufferOffsetAlignment
const CHUNK = 8; // tokens submitted between reads

export class Model {
  // `dir` holds web_export's files. progress(bytes loaded, bytes in all) is called as the weights arrive.
  static async load(dir, progress = () => {}) {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("This browser has no WebGPU. Try a current Chrome or Edge.");
    const info = await (await get(`${dir}/model.json`)).json();
    const largest = Math.max(...info.buffers.map(([bytes]) => bytes));
    const { maxStorageBufferBindingSize, maxBufferSize, maxComputeWorkgroupStorageSize } = adapter.limits;
    if (largest > Math.min(maxStorageBufferBindingSize, maxBufferSize)) {
      throw new Error(`This GPU's buffers are too small: the model needs ${largest} bytes in one.`);
    }
    const wanted = adapter.features.has("subgroups") ? ["subgroups"] : [];
    const device = await adapter.requestDevice({
      requiredFeatures: wanted,
      requiredLimits: { maxStorageBufferBindingSize, maxBufferSize, maxComputeWorkgroupStorageSize },
    });
    const model = new Model(device, info);
    device.addEventListener("uncapturederror", (e) => (model.error ??= e.error.message));
    device.lost.then((e) => (model.error ??= `The GPU device was lost: ${e.message}`));
    model.subgroups = wanted.length > 0 && (await subgroupsFit(device));
    await Promise.all([model.#compile(), model.#loadWeights(`${dir}/model.bin`, progress)]);
    model.#check();
    return model;
  }

  constructor(device, info) {
    this.device = device;
    this.info = info;
    this.position = 0; // tokens in the KV caches
    const { STORAGE, COPY_SRC, COPY_DST, UNIFORM, MAP_READ } = GPUBufferUsage;
    this.buffers = info.buffers.map(
      ([size]) => size && device.createBuffer({ size, usage: STORAGE | COPY_SRC | COPY_DST }),
    );
    this.readbacks = [0, 1].map(() => device.createBuffer({ size: 4 * CHUNK, usage: MAP_READ | COPY_DST }));
    // Each program's uniforms. Its dispatches that follow one sequence of variants have the same ones, so they share
    // that sequence's slots.
    this.programs = {};
    for (const [name, { plain, dispatches }] of Object.entries(info.programs)) {
      const firstSlot = new Map();
      let slots = 0;
      for (const [, sequence] of dispatches) {
        if (firstSlot.has(sequence)) continue;
        firstSlot.set(sequence, slots);
        slots += info.variants[info.sequences[sequence][0]][4].length;
      }
      const uniforms = device.createBuffer({ size: slots * UNIFORM_STRIDE, usage: UNIFORM | COPY_DST });
      const data = new Uint32Array((slots * UNIFORM_STRIDE) / 4);
      this.programs[name] = { plain, dispatches, firstSlot, uniforms, data, bindGroups: new Map() };
    }
  }

  async #compile() {
    this.pipelines = [];
    this.kernelIds = new Map(Object.keys(this.info.kernels).map((name, i) => [name, i]));
    const jobs = Object.entries(this.info.kernels).flatMap(([name, sources]) =>
      sources[this.subgroups ? "subgroups" : "plain"].map(async (code, aligned) => {
        if (!code) return;
        const entryPoint = name.split("#")[0] + (aligned ? "_aligned" : "");
        const module = this.device.createShaderModule({ code: this.subgroups ? `enable subgroups;\n${code}` : code });
        this.pipelines[2 * this.kernelIds.get(name) + aligned] = await this.device.createComputePipelineAsync({
          layout: "auto",
          compute: { module, entryPoint },
        });
      }),
    );
    await Promise.all(jobs);
  }

  async #loadWeights(url, progress) {
    // The parts of the file in order, each with the buffers it fills.
    const parts = new Map();
    this.info.buffers.forEach(([bytes, offset], i) => {
      if (offset < 0) return;
      if (!parts.has(offset)) parts.set(offset, { bytes, buffers: [] });
      parts.get(offset).buffers.push(this.buffers[i]);
    });
    const total = [...parts.values()].reduce((sum, p) => sum + p.bytes, 0);
    const reader = (await get(url)).body.getReader();
    let chunk = new Uint8Array(0);
    let loaded = 0;
    for (const [, { bytes, buffers }] of [...parts].sort(([a], [b]) => a - b)) {
      const data = new Uint8Array(bytes);
      for (let filled = 0; filled < bytes; ) {
        if (chunk.length === 0) {
          const { done, value } = await reader.read();
          if (done) throw new Error("The weights file is shorter than expected.");
          chunk = value;
        }
        const n = Math.min(chunk.length, bytes - filled);
        data.set(chunk.subarray(0, n), filled);
        chunk = chunk.subarray(n);
        filled += n;
        loaded += n;
        progress(loaded, total);
      }
      for (const buffer of buffers) this.device.queue.writeBuffer(buffer, 0, data);
    }
  }

  #check() {
    if (this.error) throw new Error(this.error);
  }

  #bindGroup(program, i, pipeline, aligned, uniforms) {
    const key = 2 * i + aligned;
    if (!program.bindGroups.has(key)) {
      const [, sequence, buffers] = program.dispatches[i];
      const entries = buffers.map(([binding, id]) => ({ binding, resource: { buffer: this.buffers[id] } }));
      uniforms.forEach(([binding], j) => {
        const offset = (program.firstSlot.get(sequence) + j) * UNIFORM_STRIDE;
        entries.push({ binding, resource: { buffer: program.uniforms, offset, size: 16 } });
      });
      const layout = pipeline.getBindGroupLayout(0);
      program.bindGroups.set(key, this.device.createBindGroup({ layout, entries }));
    }
    return program.bindGroups.get(key);
  }

  // Run a program as recorded at `index`; with `sample`, also pick the next token.
  #run(name, index, sample) {
    const program = this.programs[name];
    const { sequences, variants } = this.info;
    for (const [sequence, slot] of program.firstSlot) {
      variants[sequences[sequence][index]][4].forEach(([, value], j) => {
        program.data[((slot + j) * UNIFORM_STRIDE) / 4] = value;
      });
    }
    // Queue writes and submissions run in order, so each step sees its own uniforms.
    this.device.queue.writeBuffer(program.uniforms, 0, program.data);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    for (let i = 0; i < (sample ? program.dispatches.length : program.plain); i++) {
      const [kernel, sequence] = program.dispatches[i];
      const [aligned, x, y, z, uniforms] = variants[sequences[sequence][index]];
      const pipeline = this.pipelines[2 * this.kernelIds.get(kernel) + aligned];
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.#bindGroup(program, i, pipeline, aligned, uniforms));
      pass.dispatchWorkgroups(x, y, z);
    }
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  async #read(first, count, readback) {
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.buffers[this.info.tokens], 4 * first, readback, 0, 4 * count);
    this.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ, 0, 4 * count);
    const ids = [...new Int32Array(readback.getMappedRange(0, 4 * count))];
    readback.unmap();
    this.#check();
    return ids;
  }

  // Add `prompt` (token ids) to the context and generate up to an end token, `maxTokens` or a full context. Yields
  // arrays of token ids. Returning early from the loop over them stops the generation.
  async *generate(prompt, maxTokens = Infinity) {
    const { positions, end } = this.info;
    let t = this.position;
    if (prompt.length === 0) throw new Error("The prompt is empty.");
    if (t + prompt.length >= positions) throw new Error(`The context is full (${positions} tokens).`);
    this.device.queue.writeBuffer(this.buffers[this.info.tokens], 4 * t, new Int32Array(prompt));
    const last = t + prompt.length - 1;
    const stop = Math.min(positions - 1, last + maxTokens);
    // The prompt: whole chunks at once, from a chunk's start on; before that, token by token.
    const { chunk } = this.info;
    while (t < last && t % chunk !== 0) this.#run("token", t++, false);
    // The step for the tokens up to c, from their chunk's start on.
    const read = (c, sample) => (c < chunk ? this.#run("first", c, sample) : this.#run("later", c - chunk, sample));
    for (; last - t >= chunk; t += chunk) read(t + chunk - 1, false);
    let first = t < last; // the last chunk also picks the first new token
    // Two chunks are under way at a time, so that the GPU has work while this page reads.
    const chunks = [];
    const send = (readback) => {
      if (t >= stop) return;
      if (first) read(last, true), (t = last + 1);
      const from = first ? last : t;
      while (!first && t < Math.min(from + CHUNK, stop)) this.#run("token", t++, true);
      first = false;
      const ids = this.#read(from + 1, t - from, readback);
      ids.catch(() => {}); // reported when its turn comes, unless the caller stopped before
      chunks.push({ from, ids, readback });
    };
    try {
      this.readbacks.forEach(send);
      while (chunks.length > 0) {
        const { from, ids: reading, readback } = chunks.shift();
        let ids = await reading;
        const at = ids.findIndex((id) => end.includes(id));
        if (at >= 0) ids = ids.slice(0, at);
        else send(readback);
        this.position = from + 1 + ids.length; // what a next prompt overwrites from
        if (ids.length > 0) yield ids;
        if (at >= 0) return;
      }
    } finally {
      await Promise.allSettled(chunks.map((c) => c.ids)); // the readbacks are free again
    }
  }

  reset() {
    this.position = 0;
  }
}

async function get(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status} ${response.statusText}`);
  return response;
}

// The subgroup shaders need subgroups of at least 32 threads, numbered in order within a workgroup. WebGPU promises
// neither, so ask the GPU.
async function subgroupsFit(device) {
  const code = `enable subgroups;
@group(0) @binding(0) var<storage, read_write> ok: array<u32>;
@compute @workgroup_size(256)
fn probe(@builtin(local_invocation_index) lid: u32, @builtin(subgroup_invocation_id) lane: u32,
         @builtin(subgroup_size) size: u32) {
  ok[lid] = select(0u, 1u, size >= 32u && lane == lid % size);
}`;
  const { STORAGE, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
  const flags = device.createBuffer({ size: 1024, usage: STORAGE | COPY_SRC });
  const readback = device.createBuffer({ size: 1024, usage: MAP_READ | COPY_DST });
  const pipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module: device.createShaderModule({ code }), entryPoint: "probe" },
  });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  const entries = [{ binding: 0, resource: { buffer: flags } }];
  pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
  pass.dispatchWorkgroups(1);
  pass.end();
  encoder.copyBufferToBuffer(flags, 0, readback, 0, 1024);
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  return new Uint32Array(readback.getMappedRange()).every((flag) => flag === 1);
}
