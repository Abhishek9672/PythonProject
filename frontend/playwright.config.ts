import { defineConfig } from "@playwright/test";

const port = process.env.E2E_PORT || "8059";
const baseURL = `http://127.0.0.1:${port}`;
const isCI = Boolean(process.env.CI);
const pyBin = process.env.E2E_PYTHON || (isCI ? "python" : "../.venv/bin/python");

export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  fullyParallel: false,
  workers: 1,
  retries: isCI ? 1 : 0,
  use: {
    baseURL,
    ...(isCI ? {} : { channel: "chrome" }),
    headless: true,
    viewport: { width: 1440, height: 900 },
  },
  webServer: {
    command: `E2E_PORT=${port} ${pyBin} ../tests/e2e_server.py`,
    url: `${baseURL}/api/_e2e/ready`,
    reuseExistingServer: false,
    timeout: 20_000,
  },
});
