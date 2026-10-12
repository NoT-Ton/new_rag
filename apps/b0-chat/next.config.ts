import type { NextConfig } from "next";
import path from "node:path";
const config: NextConfig = {
  outputFileTracingRoot: path.resolve(process.cwd()),
  outputFileTracingIncludes: { "/api/chat": ["./assets/*.json"] },
  serverExternalPackages: ["pg"],
};
export default config;
