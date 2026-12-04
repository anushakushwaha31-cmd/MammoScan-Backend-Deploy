import fs from "node:fs";
import path from "node:path";

const rootDir = process.cwd();
const publicDir = path.join(rootDir, "public");
const distDir = path.join(rootDir, "dist");

const apiBaseUrl = (
  process.env.VITE_API_BASE_URL ||
  process.env.NEXT_PUBLIC_API_BASE_URL ||
  process.env.API_BASE_URL ||
  ""
)
  .trim()
  .replace(/\/+$/, "");

fs.rmSync(distDir, { recursive: true, force: true });
fs.cpSync(publicDir, distDir, { recursive: true });

const configPayload = `window.__MAMMOSCAN_CONFIG__ = ${JSON.stringify(
  { API_BASE_URL: apiBaseUrl },
  null,
  2
)};\n`;

fs.writeFileSync(path.join(distDir, "config.js"), configPayload, "utf-8");
console.log(
  `[mammoscan-frontend] Built dist/ with API_BASE_URL=${apiBaseUrl || "(runtime default: http://localhost:5000)"}`
);
