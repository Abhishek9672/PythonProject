import { defineConfig } from "@playwright/test";

const port = process.env.E2E_PORT || "8059";
const baseURL = `http://127.0.0.1:${port}`;

export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  fullyParallel: false,
  workers: 1,
  use: {
    baseURL,
    channel: "chrome",
    headless: true,
    viewport: { width: 1440, height: 900 },
  },
  webServer: {
    command: `E2E_PORT=${port} ../.venv/bin/python ../tests/e2e_server.py`,
    url: `${baseURL}/api/_e2e/ready`,
    reuseExistingServer: false,
    timeout: 20_000,
  },
});
