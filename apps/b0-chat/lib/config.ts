export const B0 = {
  embeddingModel: "qwen/qwen3-embedding-8b", answerModel: "qwen/qwen3-30b-a3b-instruct-2507",
  queryInstruction: "Given a question about Thai research methodology textbooks, retrieve passages that provide evidence to answer the question.",
  dimensions: 4096, candidates: 50, contextTokens: 4096, historyTokens: 2048, memoryTokens: 512,
};
export function modelMode(): "fixture" | "live" { return process.env.B0_MODEL_MODE === "fixture" ? "fixture" : "live"; }
// Match the Python B0 routing: role-specific settings override the common list.
export function providerRouting(role: "answer" | "embedding" | "vision") {
  const specific = process.env[`OPENROUTER_${role.toUpperCase()}_PROVIDERS`];
  const order = (specific?.trim() || process.env.OPENROUTER_PROVIDERS || "")
    .split(",").map(s => s.trim()).filter(Boolean);
  return { require_parameters: true, ...(order.length ? { order, allow_fallbacks: false } : {}) };
}
export function corpusHash(): string {
  const hash = process.env.B0_CORPUS_HASH;
  if (!hash || !/^[a-f0-9]{64}$/.test(hash)) throw new Error("Missing B0_CORPUS_HASH");
  return hash;
}
export function timeoutMs() { return Math.max(10,Math.min(240,Number(process.env.B0_REQUEST_TIMEOUT_SECONDS)||180))*1000; }
